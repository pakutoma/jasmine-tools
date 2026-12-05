package main

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
)

const (
	kindBigram  = 0
	kindTrigram = 1
	kindPair    = 2
	kindChar    = 3
	kindCword   = 4
	numKinds    = 5
)

var kindNames = [numKinds]string{"bigram", "trigram", "pair", "char", "cword"}

type rec64 struct {
	k uint64
	c int64
}

// radixSortRec64Only: 64-bit LSD radix sort of []rec64 by k ascending. tmp must have len >= len(recs).
func radixSortRec64Only(recs []rec64, tmp []rec64) {
	n := len(recs)
	if n < 2 {
		return
	}
	if n < 256 {
		slices.SortFunc(recs, func(a, b rec64) int {
			if a.k < b.k {
				return -1
			}
			if a.k > b.k {
				return 1
			}
			return 0
		})
		return
	}
	var count [8][256]int
	for i := range recs {
		k := recs[i].k
		count[0][byte(k)]++
		count[1][byte(k>>8)]++
		count[2][byte(k>>16)]++
		count[3][byte(k>>24)]++
		count[4][byte(k>>32)]++
		count[5][byte(k>>40)]++
		count[6][byte(k>>48)]++
		count[7][byte(k>>56)]++
	}
	src := recs
	dst := tmp[:n]
	for d := 0; d < 8; d++ {
		c := &count[d]
		sh := uint(8 * d)
		if c[byte(src[0].k>>sh)] == n {
			continue
		}
		sum := 0
		for i := 0; i < 256; i++ {
			c[i], sum = sum, sum+c[i]
		}
		for i := range src {
			r := src[i]
			b := byte(r.k >> sh)
			dst[c[b]] = r
			c[b]++
		}
		src, dst = dst, src
	}
	if &src[0] != &recs[0] {
		copy(recs, src)
	}
}

// radixSortMergeRec64: sorts recs by k and sums counts of identical keys in-place.
func radixSortMergeRec64(recs []rec64, tmp []rec64) []rec64 {
	if len(recs) == 0 {
		return recs[:0]
	}
	radixSortRec64Only(recs, tmp)
	w := 0
	cur := recs[0]
	for i := 1; i < len(recs); i++ {
		if recs[i].k == cur.k {
			cur.c += recs[i].c
		} else {
			recs[w] = cur
			w++
			cur = recs[i]
		}
	}
	recs[w] = cur
	w++
	return recs[:w]
}

// ---------------------------------------------------------------- 可逆文字 ID マッパー

type charIDMapper struct {
	idByBMP [65536]atomic.Uint32
	mu      sync.RWMutex
	idBySMP map[rune]uint32
	runes   []rune // 1-indexed; runes[0] = 0
}

func newCharIDMapper(seedCharsBin string) *charIDMapper {
	m := &charIDMapper{
		idBySMP: make(map[rune]uint32, 4096),
		runes:   []rune{0}, // 0 は未使用パディング値
	}
	m.getOrAssign(rune(bosChar)) // id=1
	m.getOrAssign(rune(eosChar)) // id=2
	if seedCharsBin != "" {
		if data, err := os.ReadFile(seedCharsBin); err == nil {
			for i := 0; i+4 <= len(data); i += 4 {
				r := rune(binary.LittleEndian.Uint32(data[i:]))
				m.getOrAssign(r)
			}
		} else {
			fmt.Fprintf(os.Stderr, "warning: could not read seed chars.bin (%s): %v; assigning char IDs without seed\n", seedCharsBin, err)
		}
	}
	return m
}

func (m *charIDMapper) lookupFast(r rune) uint32 {
	if r >= 0 && r <= 0xFFFF {
		if id := m.idByBMP[r].Load(); id != 0 {
			return id
		}
		return m.getOrAssign(r)
	}
	m.mu.RLock()
	id := m.idBySMP[r]
	m.mu.RUnlock()
	if id != 0 {
		return id
	}
	return m.getOrAssign(r)
}

func (m *charIDMapper) getOrAssign(r rune) uint32 {
	m.mu.Lock()
	defer m.mu.Unlock()
	if r >= 0 && r <= 0xFFFF {
		if id := m.idByBMP[r].Load(); id != 0 {
			return id
		}
		id := uint32(len(m.runes))
		m.runes = append(m.runes, r)
		m.idByBMP[r].Store(id)
		return id
	}
	if id, ok := m.idBySMP[r]; ok {
		return id
	}
	id := uint32(len(m.runes))
	m.runes = append(m.runes, r)
	m.idBySMP[r] = id
	return id
}

func (m *charIDMapper) snapshotRunes() []rune {
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make([]rune, len(m.runes))
	copy(out, m.runes)
	return out
}

func saveCharRunes(path string, rs []rune) {
	buf := make([]byte, 8+4+len(rs)*4)
	copy(buf[:8], "KKCCM01\x00")
	binary.LittleEndian.PutUint32(buf[8:12], uint32(len(rs)))
	for i, r := range rs {
		binary.LittleEndian.PutUint32(buf[12+i*4:], uint32(r))
	}
	tmp := path + ".tmp"
	check(os.WriteFile(tmp, buf, 0o644))
	check(os.Rename(tmp, path))
}

func (m *charIDMapper) save(path string) {
	saveCharRunes(path, m.snapshotRunes())
}

func loadCharIDMapper(path string) *charIDMapper {
	data, err := os.ReadFile(path)
	check(err)
	if len(data) < 12 || string(data[:8]) != "KKCCM01\x00" {
		panic("bad chars_map.bin header")
	}
	n := int(binary.LittleEndian.Uint32(data[8:12]))
	if len(data) != 12+n*4 {
		panic("bad chars_map.bin length")
	}
	m := &charIDMapper{
		idBySMP: make(map[rune]uint32, 4096),
		runes:   make([]rune, n),
	}
	for i := 0; i < n; i++ {
		r := rune(binary.LittleEndian.Uint32(data[12+i*4:]))
		m.runes[i] = r
		if i > 0 {
			if r >= 0 && r <= 0xFFFF {
				m.idByBMP[r].Store(uint32(i))
			} else {
				m.idBySMP[r] = uint32(i)
			}
		}
	}
	return m
}

func packCharRevKey(ids []uint32) (uint64, bool) {
	var k uint64
	for idx, id := range ids {
		if id == 0 || id > 65535 {
			return 0, false
		}
		k |= uint64(id) << uint(48-16*idx)
	}
	return k, true
}

func unpackCharRevCodes(k uint64, runes []rune) []uint64 {
	var codes [4]uint64
	n := 0
	for idx := 0; idx < 4; idx++ {
		id := uint32((k >> uint(48-16*idx)) & 0xFFFF)
		if id == 0 {
			break
		}
		codes[n] = uint64(runes[id])
		n++
	}
	out := make([]uint64, n)
	copy(out, codes[:n])
	return out
}

// ---------------------------------------------------------------- バケット境界

type spillBoundsSet struct {
	bounds   [numKinds][spillBuckets - 1]uint64
	loBucket [numKinds][65536]uint8
	hiBucket [numKinds][65536]uint8
}

func (bs *spillBoundsSet) bucketSlow(kindIdx int, k uint64) int {
	bnds := &bs.bounds[kindIdx]
	lo, hi := 0, spillBuckets-1
	for lo < hi {
		m := int(uint(lo+hi) >> 1)
		if k < bnds[m] {
			hi = m
		} else {
			lo = m + 1
		}
	}
	return lo
}

func (bs *spillBoundsSet) initFastIndex() {
	for k := 0; k < numKinds; k++ {
		for hi16 := 0; hi16 < 65536; hi16++ {
			minK := uint64(hi16) << 48
			maxK := minK | 0x0000FFFFFFFFFFFF
			bs.loBucket[k][hi16] = uint8(bs.bucketSlow(k, minK))
			bs.hiBucket[k][hi16] = uint8(bs.bucketSlow(k, maxK))
		}
	}
}

func (bs *spillBoundsSet) bucketOf(kindIdx int, k uint64) int {
	if kindIdx == kindCword {
		return int(k >> 58)
	}
	h := k >> 48
	lo := int(bs.loBucket[kindIdx][h])
	hi := int(bs.hiBucket[kindIdx][h])
	if lo == hi {
		return lo
	}
	bnds := &bs.bounds[kindIdx]
	for lo < hi {
		m := int(uint(lo+hi) >> 1)
		if k < bnds[m] {
			hi = m
		} else {
			lo = m + 1
		}
	}
	return lo
}

func saveSpillBounds(path string, bs *spillBoundsSet) {
	var buf [8 + numKinds*(spillBuckets-1)*8]byte
	copy(buf[:8], "KKCB001\x00")
	off := 8
	for k := 0; k < numKinds; k++ {
		for b := 0; b < spillBuckets-1; b++ {
			binary.LittleEndian.PutUint64(buf[off:], bs.bounds[k][b])
			off += 8
		}
	}
	check(os.WriteFile(path, buf[:], 0o644))
}

func loadSpillBounds(path string) *spillBoundsSet {
	data, err := os.ReadFile(path)
	check(err)
	exp := 8 + numKinds*(spillBuckets-1)*8
	if len(data) != exp || string(data[:8]) != "KKCB001\x00" {
		panic("bad spill_bounds.bin")
	}
	bs := &spillBoundsSet{}
	off := 8
	for k := 0; k < numKinds; k++ {
		for b := 0; b < spillBuckets-1; b++ {
			bs.bounds[k][b] = binary.LittleEndian.Uint64(data[off:])
			off += 8
		}
	}
	bs.initFastIndex()
	return bs
}

func equalBounds63() [spillBuckets - 1]uint64 {
	eq := equalBounds(spillBuckets)
	var out [spillBuckets - 1]uint64
	copy(out[:], eq)
	return out
}

func quantileBounds63(keys []uint64) [spillBuckets - 1]uint64 {
	var out [spillBuckets - 1]uint64
	if len(keys) < spillBuckets {
		return equalBounds63()
	}
	k := slices.Clone(keys)
	radixSort(k, nil)
	for i := 1; i < spillBuckets; i++ {
		out[i-1] = k[i*len(k)/spillBuckets]
	}
	return out
}

// ---------------------------------------------------------------- 64 バケット Spill Writer

type multiSpillFile struct {
	f *os.File
	w *bufio.Writer
}

type multiSpill64 struct {
	dir          string
	bounds       *spillBoundsSet
	mu           [numKinds][spillBuckets]sync.Mutex
	files        [numKinds][spillBuckets]*multiSpillFile
	bytesWritten atomic.Int64

	extMu   sync.Mutex
	extFile *multiSpillFile
}

func newMultiSpill64(dir string, bounds *spillBoundsSet) *multiSpill64 {
	check(os.MkdirAll(dir, 0o755))
	return &multiSpill64{dir: dir, bounds: bounds}
}

func (s *multiSpill64) spillPath(kindIdx, b int) string {
	return filepath.Join(s.dir, fmt.Sprintf("%s_%03d.bin", kindNames[kindIdx], b))
}

func (s *multiSpill64) openFileLocked(kindIdx, b int) *multiSpillFile {
	sf := s.files[kindIdx][b]
	if sf == nil {
		f, err := os.OpenFile(s.spillPath(kindIdx, b), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
		check(err)
		sf = &multiSpillFile{f: f, w: bufio.NewWriterSize(f, 1<<20)}
		s.files[kindIdx][b] = sf
	}
	return sf
}

// writeRawBucket writes pre-formatted 12B records directly to a bucket spill file.
func (s *multiSpill64) writeRawBucket(kindIdx, b int, data []byte) {
	if len(data) == 0 {
		return
	}
	s.mu[kindIdx][b].Lock()
	sf := s.openFileLocked(kindIdx, b)
	_, err := sf.w.Write(data)
	check(err)
	s.mu[kindIdx][b].Unlock()
	s.bytesWritten.Add(int64(len(data)))
}

// flushBatch sorts & merges raw in-place (using tmp), splits across 64 buckets, and appends 12B records (u64 k + u32 c).
func (s *multiSpill64) flushBatch(kindIdx int, raw []rec64, tmp []rec64) []rec64 {
	if len(raw) == 0 {
		return raw
	}
	if cap(tmp) < len(raw) {
		tmp = make([]rec64, len(raw))
	} else {
		tmp = tmp[:len(raw)]
	}
	recs := radixSortMergeRec64(raw, tmp)
	bnds := &s.bounds.bounds[kindIdx]

	start := 0
	var recBuf [256 * 12]byte
	const maxU32 = int64(0xFFFFFFFF)
	for b := 0; b < spillBuckets; b++ {
		end := len(recs)
		if b < spillBuckets-1 {
			bound := bnds[b]
			lo, hi := start, len(recs)
			for lo < hi {
				m := int(uint(lo+hi) >> 1)
				if recs[m].k < bound {
					lo = m + 1
				} else {
					hi = m
				}
			}
			end = lo
		}
		if end > start {
			sub := recs[start:end]
			s.mu[kindIdx][b].Lock()
			sf := s.openFileLocked(kindIdx, b)
			nWritten := 0
			bufCnt := 0
			flushBuf := func() {
				if bufCnt > 0 {
					_, err := sf.w.Write(recBuf[:bufCnt*12])
					check(err)
					nWritten += bufCnt
					bufCnt = 0
				}
			}
			for _, r := range sub {
				rem := r.c
				for rem > 0 {
					take := rem
					if take > maxU32 {
						take = maxU32
					}
					off := bufCnt * 12
					binary.LittleEndian.PutUint64(recBuf[off:], r.k)
					binary.LittleEndian.PutUint32(recBuf[off+8:], uint32(take))
					bufCnt++
					if bufCnt == 256 {
						flushBuf()
					}
					rem -= take
				}
			}
			flushBuf()
			s.mu[kindIdx][b].Unlock()
			s.bytesWritten.Add(int64(nWritten * 12))
		}
		start = end
	}
	return raw[:0]
}

// writeCharExt appends a 24-byte record ([4]uint32 runes + int64 count=1) when charID > 65535.
func (s *multiSpill64) writeCharExt(codes [4]uint32, cnt int64) {
	var buf [24]byte
	binary.LittleEndian.PutUint32(buf[0:4], codes[0])
	binary.LittleEndian.PutUint32(buf[4:8], codes[1])
	binary.LittleEndian.PutUint32(buf[8:12], codes[2])
	binary.LittleEndian.PutUint32(buf[12:16], codes[3])
	binary.LittleEndian.PutUint64(buf[16:24], uint64(cnt))
	s.extMu.Lock()
	if s.extFile == nil {
		f, err := os.OpenFile(filepath.Join(s.dir, "char_ext.bin"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
		check(err)
		s.extFile = &multiSpillFile{f: f, w: bufio.NewWriterSize(f, 256<<10)}
	}
	_, err := s.extFile.w.Write(buf[:])
	check(err)
	s.extMu.Unlock()
	s.bytesWritten.Add(24)
}

func (s *multiSpill64) closeAll() {
	for k := 0; k < numKinds; k++ {
		for b := 0; b < spillBuckets; b++ {
			s.mu[k][b].Lock()
			if sf := s.files[k][b]; sf != nil {
				check(sf.w.Flush())
				check(sf.f.Close())
				s.files[k][b] = nil
			}
			s.mu[k][b].Unlock()
		}
	}
	s.extMu.Lock()
	if s.extFile != nil {
		check(s.extFile.w.Flush())
		check(s.extFile.f.Close())
		s.extFile = nil
	}
	s.extMu.Unlock()
}

// compactSpillToBlockDir compacts all 12B spill files in spillDir into Delta+Uvarint sorted block files inside blockDir.tmp.
func compactSpillToBlockDir(spillDir, blockDir string, conc int) (uniqueSum int64, rawBytes int64) {
	tmpDir := blockDir + ".tmp"
	_ = os.RemoveAll(tmpDir)
	check(os.MkdirAll(tmpDir, 0o755))

	type job struct {
		kindIdx int
		b       int
	}
	jobs := make(chan job, numKinds*spillBuckets)
	for k := 0; k < numKinds; k++ {
		for b := 0; b < spillBuckets; b++ {
			jobs <- job{k, b}
		}
	}
	close(jobs)

	var totalUniq atomic.Int64
	var totalRaw atomic.Int64
	var wg sync.WaitGroup
	for w := 0; w < conc; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var recs, tmp []rec64
			readBuf := make([]byte, 12*262144) // 3 MiB ストリーミング読込バッファ
			var varBuf [20]byte
			for j := range jobs {
				fn := filepath.Join(spillDir, fmt.Sprintf("%s_%03d.bin", kindNames[j.kindIdx], j.b))
				st, err := os.Stat(fn)
				if err != nil {
					continue
				}
				sz := st.Size()
				totalRaw.Add(sz)
				if sz == 0 {
					check(os.Remove(fn))
					continue
				}
				n := int(sz / 12)
				if cap(recs) < n {
					recs = make([]rec64, n)
				} else {
					recs = recs[:n]
				}
				f, err := os.Open(fn)
				check(err)
				pos := 0
				for pos < n {
					want := min(n-pos, 262144)
					_, err = io.ReadFull(f, readBuf[:want*12])
					check(err)
					for i := 0; i < want; i++ {
						off := i * 12
						recs[pos+i] = rec64{
							k: binary.LittleEndian.Uint64(readBuf[off:]),
							c: int64(binary.LittleEndian.Uint32(readBuf[off+8:])),
						}
					}
					pos += want
				}
				check(f.Close())
				check(os.Remove(fn))

				if cap(tmp) < n {
					tmp = make([]rec64, n)
				} else {
					tmp = tmp[:n]
				}
				merged := radixSortMergeRec64(recs, tmp)

				outPath := filepath.Join(tmpDir, fmt.Sprintf("%s_%03d.bin", kindNames[j.kindIdx], j.b))
				of, err := os.Create(outPath)
				check(err)
				bw := bufio.NewWriterSize(of, 4<<20)
				prevK := uint64(0)
				for _, r := range merged {
					n1 := binary.PutUvarint(varBuf[:], r.k-prevK)
					n2 := binary.PutUvarint(varBuf[n1:], uint64(r.c))
					_, err = bw.Write(varBuf[:n1+n2])
					check(err)
					prevK = r.k
				}
				check(bw.Flush())
				check(of.Close())
				totalUniq.Add(int64(len(merged)))
			}
		}()
	}
	wg.Wait()

	// char_ext.bin があればマージしてコピー
	extIn := filepath.Join(spillDir, "char_ext.bin")
	if data, err := os.ReadFile(extIn); err == nil {
		if len(data) >= 24 {
			writeSortedCharExtData(data, filepath.Join(tmpDir, "char_ext.bin"))
		}
		_ = os.Remove(extIn)
	}

	return totalUniq.Load(), totalRaw.Load()
}

func writeSortedCharExtToWriter(data []byte, dst io.Writer) {
	if len(data) < 24 {
		return
	}
	type extRec struct {
		k [16]byte
		c int64
	}
	n := len(data) / 24
	ext := make([]extRec, n)
	for i := 0; i < n; i++ {
		copy(ext[i].k[:], data[i*24:i*24+16])
		ext[i].c = int64(binary.LittleEndian.Uint64(data[i*24+16:]))
	}
	slices.SortFunc(ext, func(a, b extRec) int { return bytes.Compare(a.k[:], b.k[:]) })
	bw := bufio.NewWriterSize(dst, 256<<10)
	var buf [24]byte
	i := 0
	for i < len(ext) {
		cur := ext[i]
		j := i + 1
		for j < len(ext) && ext[j].k == cur.k {
			cur.c += ext[j].c
			j++
		}
		copy(buf[:16], cur.k[:])
		binary.LittleEndian.PutUint64(buf[16:24], uint64(cur.c))
		_, err := bw.Write(buf[:])
		check(err)
		i = j
	}
	check(bw.Flush())
}

func writeSortedCharExtData(data []byte, outPath string) {
	if len(data) < 24 {
		return
	}
	outExt, err := os.Create(outPath)
	check(err)
	writeSortedCharExtToWriter(data, outExt)
	check(outExt.Close())
}

// ---------------------------------------------------------------- 単一連続アリーナインメモリプール (memSpill64) + パックファイル Run

const (
	memChunkBytes = 21845 * 12 // 262,140 B (12 の倍数)
	runIdxMagic   = "KKCRUN1\x00"
	runIdxBytes   = 8 + numKinds*spillBuckets*16 + 16 // 5,144 B
)

type spillExtraChunk struct {
	buf  []byte
	used int32
}

type memSpill64 struct {
	bounds    *spillBoundsSet
	maxChunks int
	arena     []byte // maxChunks * memChunkBytes (単一スライス・ポインタゼロ)
	chunkUsed []int32

	poolMu  sync.Mutex
	freeIDs []int32
	extra   []spillExtraChunk

	mu        [numKinds][spillBuckets]sync.Mutex
	bucketIDs [numKinds][spillBuckets][]int32

	totalBytes atomic.Int64

	extMu  sync.Mutex
	extBuf []byte

	// ワーカースレッド間で恒久再利用するソート・エンコードバッファ
	sortRecs [][]rec64
	sortTmp  [][]rec64
	encBufs  [][]byte
}

func newMemSpill64(bounds *spillBoundsSet, maxChunks int) *memSpill64 {
	arena := make([]byte, maxChunks*memChunkBytes)
	chunkUsed := make([]int32, maxChunks)
	freeIDs := make([]int32, maxChunks)
	for i := 0; i < maxChunks; i++ {
		freeIDs[i] = int32(maxChunks - 1 - i) // 低アドレスから先に使われるように逆順積載
	}
	return &memSpill64{
		bounds:    bounds,
		maxChunks: maxChunks,
		arena:     arena,
		chunkUsed: chunkUsed,
		freeIDs:   freeIDs,
	}
}

func (ms *memSpill64) ensureSortBuffers(conc int) {
	for len(ms.sortRecs) < conc {
		ms.sortRecs = append(ms.sortRecs, nil)
		ms.sortTmp = append(ms.sortTmp, nil)
		ms.encBufs = append(ms.encBufs, nil)
	}
}

func (ms *memSpill64) allocChunkID() int32 {
	ms.poolMu.Lock()
	n := len(ms.freeIDs)
	if n > 0 {
		cid := ms.freeIDs[n-1]
		ms.freeIDs = ms.freeIDs[:n-1]
		ms.poolMu.Unlock()
		ms.chunkUsed[cid] = 0
		return cid
	}
	ms.extra = append(ms.extra, spillExtraChunk{buf: make([]byte, memChunkBytes)})
	cid := -int32(len(ms.extra))
	ms.poolMu.Unlock()
	return cid
}

func (ms *memSpill64) recycleChunkID(cid int32) {
	if cid < 0 {
		return
	}
	ms.chunkUsed[cid] = 0
	ms.poolMu.Lock()
	ms.freeIDs = append(ms.freeIDs, cid)
	ms.poolMu.Unlock()
}

func (ms *memSpill64) writeRawBucket(kindIdx, b int, data []byte) {
	if len(data) == 0 {
		return
	}
	ms.mu[kindIdx][b].Lock()
	cids := ms.bucketIDs[kindIdx][b]
	off := 0
	for off < len(data) {
		var cid int32
		needNew := true
		if len(cids) > 0 {
			lastCID := cids[len(cids)-1]
			if lastCID >= 0 {
				if int(ms.chunkUsed[lastCID]) < memChunkBytes {
					cid = lastCID
					needNew = false
				}
			} else {
				ms.poolMu.Lock()
				used := int(ms.extra[int(-lastCID-1)].used)
				ms.poolMu.Unlock()
				if used < memChunkBytes {
					cid = lastCID
					needNew = false
				}
			}
		}
		if needNew {
			cid = ms.allocChunkID()
			cids = append(cids, cid)
		}

		if cid >= 0 {
			used := int(ms.chunkUsed[cid])
			avail := memChunkBytes - used
			take := min(len(data)-off, avail)
			dstOff := int(cid)*memChunkBytes + used
			copy(ms.arena[dstOff:dstOff+take], data[off:off+take])
			ms.chunkUsed[cid] = int32(used + take)
			off += take
		} else {
			ms.poolMu.Lock()
			ec := &ms.extra[int(-cid-1)]
			used := int(ec.used)
			avail := memChunkBytes - used
			take := min(len(data)-off, avail)
			copy(ec.buf[used:used+take], data[off:off+take])
			ec.used = int32(used + take)
			ms.poolMu.Unlock()
			off += take
		}
	}
	ms.bucketIDs[kindIdx][b] = cids
	ms.mu[kindIdx][b].Unlock()
	ms.totalBytes.Add(int64(len(data)))
}

func (ms *memSpill64) writeCharExt(codes [4]uint32, cnt int64) {
	var buf [24]byte
	binary.LittleEndian.PutUint32(buf[0:4], codes[0])
	binary.LittleEndian.PutUint32(buf[4:8], codes[1])
	binary.LittleEndian.PutUint32(buf[8:12], codes[2])
	binary.LittleEndian.PutUint32(buf[12:16], codes[3])
	binary.LittleEndian.PutUint64(buf[16:24], uint64(cnt))
	ms.extMu.Lock()
	ms.extBuf = append(ms.extBuf, buf[:]...)
	ms.extMu.Unlock()
	ms.totalBytes.Add(24)
}

// flushToRunPack sorts all in-memory chunks using persistent buffers across conc workers and writes <runPrefix>.pack + .idx.
func (ms *memSpill64) flushToRunPack(runPrefix string, conc int) (uniqSum int64, rawBytes int64) {
	ms.ensureSortBuffers(conc)
	check(os.MkdirAll(filepath.Dir(runPrefix), 0o755))

	packPath := runPrefix + ".pack"
	idxPath := runPrefix + ".idx"
	packFile, err := os.Create(packPath)
	check(err)

	type job struct {
		kindIdx int
		b       int
	}
	jobs := make(chan job, numKinds*spillBuckets)
	for k := 0; k < numKinds; k++ {
		for b := 0; b < spillBuckets; b++ {
			jobs <- job{k, b}
		}
	}
	close(jobs)

	var idx [numKinds][spillBuckets][2]int64
	var packMu sync.Mutex
	var curOff int64
	var totalUniq, totalRaw atomic.Int64
	var wg sync.WaitGroup

	for w := 0; w < conc; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			recs := ms.sortRecs[w]
			tmp := ms.sortTmp[w]
			encBuf := ms.encBufs[w]
			var varBuf [20]byte

			for j := range jobs {
				ms.mu[j.kindIdx][j.b].Lock()
				cids := ms.bucketIDs[j.kindIdx][j.b]
				ms.bucketIDs[j.kindIdx][j.b] = nil
				ms.mu[j.kindIdx][j.b].Unlock()

				if len(cids) == 0 {
					continue
				}
				sz := 0
				for _, cid := range cids {
					if cid >= 0 {
						sz += int(ms.chunkUsed[cid])
					} else {
						ms.poolMu.Lock()
						sz += int(ms.extra[int(-cid-1)].used)
						ms.poolMu.Unlock()
					}
				}
				if sz == 0 {
					for _, cid := range cids {
						ms.recycleChunkID(cid)
					}
					continue
				}
				totalRaw.Add(int64(sz))
				n := sz / 12
				if cap(recs) < n {
					recs = make([]rec64, n)
				} else {
					recs = recs[:n]
				}
				pos := 0
				for _, cid := range cids {
					var chunk []byte
					if cid >= 0 {
						off := int(cid) * memChunkBytes
						chunk = ms.arena[off : off+int(ms.chunkUsed[cid])]
					} else {
						ms.poolMu.Lock()
						ec := ms.extra[int(-cid-1)]
						chunk = ec.buf[:ec.used]
						ms.poolMu.Unlock()
					}
					m := len(chunk) / 12
					for i := 0; i < m; i++ {
						o := i * 12
						recs[pos+i] = rec64{
							k: binary.LittleEndian.Uint64(chunk[o:]),
							c: int64(binary.LittleEndian.Uint32(chunk[o+8:])),
						}
					}
					pos += m
					ms.recycleChunkID(cid)
				}

				if cap(tmp) < n {
					tmp = make([]rec64, n)
				} else {
					tmp = tmp[:n]
				}
				merged := radixSortMergeRec64(recs, tmp)

				encBuf = encBuf[:0]
				prevK := uint64(0)
				for _, r := range merged {
					n1 := binary.PutUvarint(varBuf[:], r.k-prevK)
					n2 := binary.PutUvarint(varBuf[n1:], uint64(r.c))
					encBuf = append(encBuf, varBuf[:n1+n2]...)
					prevK = r.k
				}
				if len(encBuf) > 0 {
					packMu.Lock()
					_, err := packFile.Write(encBuf)
					check(err)
					idx[j.kindIdx][j.b] = [2]int64{curOff, int64(len(encBuf))}
					curOff += int64(len(encBuf))
					packMu.Unlock()
					totalUniq.Add(int64(len(merged)))
				}
			}

			ms.sortRecs[w] = recs
			ms.sortTmp[w] = tmp
			ms.encBufs[w] = encBuf
		}(w)
	}
	wg.Wait()

	var extOff, extLen int64
	ms.extMu.Lock()
	extData := ms.extBuf
	ms.extBuf = nil
	ms.extMu.Unlock()
	if len(extData) >= 24 {
		totalRaw.Add(int64(len(extData)))
		var eb bytes.Buffer
		writeSortedCharExtToWriter(extData, &eb)
		if eb.Len() > 0 {
			_, err := packFile.Write(eb.Bytes())
			check(err)
			extOff = curOff
			extLen = int64(eb.Len())
			curOff += extLen
		}
	}
	check(packFile.Close())

	var idxBuf [runIdxBytes]byte
	copy(idxBuf[:8], runIdxMagic)
	p := 8
	for k := 0; k < numKinds; k++ {
		for b := 0; b < spillBuckets; b++ {
			binary.LittleEndian.PutUint64(idxBuf[p:], uint64(idx[k][b][0]))
			binary.LittleEndian.PutUint64(idxBuf[p+8:], uint64(idx[k][b][1]))
			p += 16
		}
	}
	binary.LittleEndian.PutUint64(idxBuf[p:], uint64(extOff))
	binary.LittleEndian.PutUint64(idxBuf[p+8:], uint64(extLen))
	check(os.WriteFile(idxPath, idxBuf[:], 0o644))

	ms.poolMu.Lock()
	ms.extra = nil
	ms.poolMu.Unlock()
	ms.totalBytes.Store(0)
	return totalUniq.Load(), totalRaw.Load()
}

type runPackIndex struct {
	buckets [numKinds][spillBuckets][2]int64
	ext     [2]int64
}

func readRunPackIndex(path string) *runPackIndex {
	data, err := os.ReadFile(path)
	check(err)
	if len(data) != runIdxBytes || string(data[:8]) != runIdxMagic {
		panic("bad run idx: " + path)
	}
	out := &runPackIndex{}
	p := 8
	for k := 0; k < numKinds; k++ {
		for b := 0; b < spillBuckets; b++ {
			out.buckets[k][b][0] = int64(binary.LittleEndian.Uint64(data[p:]))
			out.buckets[k][b][1] = int64(binary.LittleEndian.Uint64(data[p+8:]))
			p += 16
		}
	}
	out.ext[0] = int64(binary.LittleEndian.Uint64(data[p:]))
	out.ext[1] = int64(binary.LittleEndian.Uint64(data[p+8:]))
	return out
}

// mergeRunsToBlockDir performs a sort-less K-way heap merge of packed run_*.pack/.idx files into blockDir.tmp.
func mergeRunsToBlockDir(runsRoot, blockDir string, conc int) (uniqSum int64, runBytes int64) {
	idxPaths, err := filepath.Glob(filepath.Join(runsRoot, "run_*.idx"))
	check(err)
	sort.Strings(idxPaths)

	tmpDir := blockDir + ".tmp"
	_ = os.RemoveAll(tmpDir)
	check(os.MkdirAll(tmpDir, 0o755))
	if len(idxPaths) == 0 {
		return 0, 0
	}

	runIdxs := make([]*runPackIndex, len(idxPaths))
	packPaths := make([]string, len(idxPaths))
	for i, ip := range idxPaths {
		runIdxs[i] = readRunPackIndex(ip)
		packPaths[i] = strings.TrimSuffix(ip, ".idx") + ".pack"
		if st, err := os.Stat(ip); err == nil {
			runBytes += st.Size()
		}
		if st, err := os.Stat(packPaths[i]); err == nil {
			runBytes += st.Size()
		}
	}

	type job struct {
		kindIdx int
		b       int
	}
	jobs := make(chan job, numKinds*spillBuckets)
	for k := 0; k < numKinds; k++ {
		for b := 0; b < spillBuckets; b++ {
			jobs <- job{k, b}
		}
	}
	close(jobs)

	var totalUniq atomic.Int64
	var wg sync.WaitGroup
	for w := 0; w < conc; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			// Windows 上の file pos/lock 競合を防ぐため各ワーカーが専用ハンドルを保持
			pfiles := make([]*os.File, len(packPaths))
			for i, pp := range packPaths {
				f, err := os.Open(pp)
				check(err)
				pfiles[i] = f
			}
			for j := range jobs {
				var h readerHeap
				for r, pf := range pfiles {
					loc := runIdxs[r].buckets[j.kindIdx][j.b]
					if loc[1] > 0 {
						sr := io.NewSectionReader(pf, loc[0], loc[1])
						if br := openSectionBlockReader(sr, 512<<10); br != nil {
							h = append(h, br)
						}
					}
				}
				if len(h) == 0 {
					continue
				}
				outPath := filepath.Join(tmpDir, fmt.Sprintf("%s_%03d.bin", kindNames[j.kindIdx], j.b))
				of, err := os.Create(outPath)
				check(err)
				bw := bufio.NewWriterSize(of, 4<<20)
				uniqCnt := mergeHeapToWriter(h, bw)
				check(bw.Flush())
				check(of.Close())
				totalUniq.Add(uniqCnt)
			}
			for _, pf := range pfiles {
				_ = pf.Close()
			}
		}()
	}
	wg.Wait()

	var combinedExt []byte
	for r, ri := range runIdxs {
		if ri.ext[1] > 0 {
			pf, err := os.Open(packPaths[r])
			check(err)
			buf := make([]byte, ri.ext[1])
			_, err = pf.ReadAt(buf, ri.ext[0])
			check(err)
			_ = pf.Close()
			combinedExt = append(combinedExt, buf...)
		}
	}
	if len(combinedExt) >= 24 {
		writeSortedCharExtData(combinedExt, filepath.Join(tmpDir, "char_ext.bin"))
	}

	for _, pp := range packPaths {
		_ = os.Remove(pp)
	}
	for _, ip := range idxPaths {
		_ = os.Remove(ip)
	}
	return totalUniq.Load(), runBytes
}

func saveUniDfBin(path string, uni, df []int64) {
	n := len(uni)
	buf := make([]byte, 8+n*16)
	binary.LittleEndian.PutUint64(buf[0:8], uint64(n))
	for i := 0; i < n; i++ {
		binary.LittleEndian.PutUint64(buf[8+i*8:], uint64(uni[i]))
		binary.LittleEndian.PutUint64(buf[8+n*8+i*8:], uint64(df[i]))
	}
	tmp := path + ".tmp"
	check(os.WriteFile(tmp, buf, 0o644))
	check(os.Rename(tmp, path))
}

func loadUniDfBin(path string) (uni, df []int64) {
	data, err := os.ReadFile(path)
	check(err)
	n := int(binary.LittleEndian.Uint64(data[0:8]))
	if len(data) != 8+n*16 {
		panic("bad uni_df.bin length")
	}
	uni = make([]int64, n)
	df = make([]int64, n)
	for i := 0; i < n; i++ {
		uni[i] = int64(binary.LittleEndian.Uint64(data[8+i*8:]))
		df[i] = int64(binary.LittleEndian.Uint64(data[8+n*8+i*8:]))
	}
	return uni, df
}

func ioCopyZeroSafe(dst io.Writer, src io.Reader) {
	_, err := io.Copy(dst, src)
	check(err)
}
