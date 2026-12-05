package main

import (
	"bufio"
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
	"unsafe"
)

const (
	bloomBitsLog2 = 36                       // 2^36 bits = 8 GiB
	bloomWords    = 1 << (bloomBitsLog2 - 6) // 2^30 uint64s
	bloomBitMask  = (uint64(1) << bloomBitsLog2) - 1
)

var (
	parquetPythonExe = defaultPythonExe()
	parquetStreamPy  = defaultStreamPy()
)

// ---------------------------------------------------------------- 8 GiB ロックフリー Bloom Filter

type bloomFilter struct {
	bits []atomic.Uint64
}

func newBloomFilter() *bloomFilter {
	return &bloomFilter{bits: make([]atomic.Uint64, bloomWords)}
}

func bloomHashesRunes(rs []rune) (uint64, uint64) {
	var h1 uint64 = 0xCBF29CE484222325 ^ uint64(len(rs))
	var h2 uint64 = 0x9E3779B97F4A7C15 ^ uint64(len(rs))*0xBF58476D1CE4E5B9
	for _, r := range rs {
		u := uint64(uint32(r))
		h1 = (h1 ^ u) * 0x100000001B3
		h2 = mix64(h2 ^ u*0x94D049BB133111EB)
	}
	return mix64(h1), mix64(h2)
}

func (bf *bloomFilter) setBit(wordIdx, mask uint64) bool {
	for {
		old := bf.bits[wordIdx].Load()
		if (old & mask) == mask {
			return true
		}
		if bf.bits[wordIdx].CompareAndSwap(old, old|mask) {
			return false
		}
	}
}

// checkAndAddHashes returns true if already present in filter.
func (bf *bloomFilter) checkAndAddHashes(h1, h2 uint64) bool {
	p1 := h1 & bloomBitMask
	p2 := h2 & bloomBitMask
	w1, m1 := p1>>6, uint64(1)<<(p1&63)
	w2, m2 := p2>>6, uint64(1)<<(p2&63)

	if (bf.bits[w1].Load()&m1) != 0 && (bf.bits[w2].Load()&m2) != 0 {
		return true
	}
	if w1 == w2 {
		return bf.setBit(w1, m1|m2)
	}
	s1 := bf.setBit(w1, m1)
	s2 := bf.setBit(w2, m2)
	return s1 && s2
}

// checkAndAdd returns true if already present in filter.
func (bf *bloomFilter) checkAndAdd(rs []rune) bool {
	h1, h2 := bloomHashesRunes(rs)
	return bf.checkAndAddHashes(h1, h2)
}

func (bf *bloomFilter) rawBytes() []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(&bf.bits[0])), len(bf.bits)*8)
}

func (bf *bloomFilter) save(path string) {
	t0 := time.Now()
	tmp := path + ".tmp"
	f, err := os.Create(tmp)
	check(err)
	raw := bf.rawBytes()
	const chunk = 64 << 20
	for off := 0; off < len(raw); off += chunk {
		end := min(len(raw), off+chunk)
		_, err = f.Write(raw[off:end])
		check(err)
	}
	check(f.Close())
	check(os.Rename(tmp, path))
	fmt.Printf("saved bloom.bin (8 GiB) in %.1fs\n", time.Since(t0).Seconds())
}

func (bf *bloomFilter) load(path string) {
	t0 := time.Now()
	f, err := os.Open(path)
	check(err)
	defer f.Close()
	raw := bf.rawBytes()
	const chunk = 64 << 20
	for off := 0; off < len(raw); off += chunk {
		end := min(len(raw), off+chunk)
		_, err = io.ReadFull(f, raw[off:end])
		check(err)
	}
	fmt.Printf("loaded bloom.bin (8 GiB) in %.1fs\n", time.Since(t0).Seconds())
}

// ---------------------------------------------------------------- リーク除外セット

const (
	normBloomMask  = (uint64(1) << 24) - 1
	normBloomWords = 1 << (24 - 6) // 2 MiB
)

type excludeSet struct {
	norms       map[[2]uint64]struct{}
	normBloom   []uint64
	keysByShard map[string]map[[2]int64]struct{}
	totalKeys   int
}

func loadExcludeSet(normPath, keysPath string) *excludeSet {
	ex := &excludeSet{
		norms:       make(map[[2]uint64]struct{}, 120_000),
		normBloom:   make([]uint64, normBloomWords),
		keysByShard: make(map[string]map[[2]int64]struct{}, 16),
	}
	if normPath != "" {
		f, err := os.Open(normPath)
		check(err)
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<24)
		var rbuf []rune
		for sc.Scan() {
			t := sc.Text()
			if t != "" {
				rbuf = rbuf[:0]
				for _, r := range t {
					rbuf = append(rbuf, r)
				}
				h1, h2 := bloomHashesRunes(rbuf)
				ex.norms[[2]uint64{h1, h2}] = struct{}{}
				p1 := h1 & normBloomMask
				p2 := h2 & normBloomMask
				ex.normBloom[p1>>6] |= uint64(1) << (p1 & 63)
				ex.normBloom[p2>>6] |= uint64(1) << (p2 & 63)
			}
		}
		check(sc.Err())
		check(f.Close())
	}
	if keysPath != "" {
		f, err := os.Open(keysPath)
		check(err)
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<24)
		for sc.Scan() {
			t := sc.Text()
			if t == "" {
				continue
			}
			parts := strings.Split(t, ":")
			if len(parts) != 3 {
				panic("bad exclude key: " + t)
			}
			docID, err := strconv.ParseInt(parts[1], 10, 64)
			check(err)
			sentIdx, err := strconv.ParseInt(parts[2], 10, 64)
			check(err)
			m := ex.keysByShard[parts[0]]
			if m == nil {
				m = make(map[[2]int64]struct{}, 8192)
				ex.keysByShard[parts[0]] = m
			}
			m[[2]int64{docID, sentIdx}] = struct{}{}
			ex.totalKeys++
		}
		check(sc.Err())
		check(f.Close())
	}
	fmt.Printf("loaded excludes: norms=%d keys=%d (shards=%d)\n", len(ex.norms), ex.totalKeys, len(ex.keysByShard))
	return ex
}

func (ex *excludeSet) maybeNorm(h1, h2 uint64) bool {
	p1 := h1 & normBloomMask
	p2 := h2 & normBloomMask
	return (ex.normBloom[p1>>6]&(uint64(1)<<(p1&63))) != 0 &&
		(ex.normBloom[p2>>6]&(uint64(1)<<(p2&63))) != 0
}

// ---------------------------------------------------------------- スタック上で cword 正規化 + 判定 + ハッシュ

func normWordRunesEval(rs []rune, buf []byte) ([]byte, bool, uint64) {
	out := buf[:0]
	nRunes := len(rs)
	hasKanji := false
	kataOrLatin := false
	var tmp [4]byte
	for _, r := range rs {
		switch {
		case r >= '0' && r <= '9':
			out = append(out, '0')
		case r >= '０' && r <= '９':
			out = append(out, '0')
		case r >= 'Ａ' && r <= 'Ｚ':
			c := byte('A' + (r - 'Ａ'))
			out = append(out, c)
			kataOrLatin = true
		case r >= 'ａ' && r <= 'ｚ':
			c := byte('a' + (r - 'ａ'))
			out = append(out, c)
			kataOrLatin = true
		default:
			if r >= 'A' && r <= 'Z' || r >= 'a' && r <= 'z' {
				kataOrLatin = true
			} else if r >= '一' && r <= '鿿' {
				hasKanji = true
			} else if r >= '゠' && r <= 'ヿ' && r != '・' && r != 'ー' {
				kataOrLatin = true
			}
			w := utf8.EncodeRune(tmp[:], r)
			out = append(out, tmp[:w]...)
		}
	}
	if len(out) == 0 || string(out) == "<X>" {
		return out, false, 0
	}
	isCW := hasKanji || (kataOrLatin && nRunes >= 2)
	if !isCW {
		return out, false, 0
	}
	h := fnvOffset ^ uint64(len(out))
	for _, b := range out {
		h = (h ^ uint64(b)) * fnvPrime
	}
	return out, true, mix64(h)
}

func numClassRunesToBuf(rs []rune, buf []byte) []byte {
	out := buf[:0]
	var tmp [4]byte
	for _, r := range rs {
		if isDigit(r) {
			out = append(out, '0')
		} else {
			w := utf8.EncodeRune(tmp[:], r)
			out = append(out, tmp[:w]...)
		}
	}
	return out
}

// ---------------------------------------------------------------- ワーカー単位の1パス集計コンテキスト (配列直加算 + 2-way Protected LFU 64MiB + 単一連続アリーナ)

type cacheSlot2 struct {
	k0 uint64
	k1 uint64
	c0 uint32
	c1 uint32
	_  uint64
}

type workerCacheConfig struct {
	biSlots    uint64
	pairSlots  uint64
	charSlots  uint64
	triSlots   uint64
	cwordSlots uint64
}

var (
	// 本番 build-fw2 用: 1ワーカーあたり 64 MiB (12ワーカー計 768 MiB)
	prodCacheConfig = workerCacheConfig{
		biSlots:    1 << 18, // 8 MiB
		pairSlots:  1 << 18, // 8 MiB
		charSlots:  1 << 19, // 16 MiB
		triSlots:   1 << 19, // 16 MiB
		cwordSlots: 1 << 19, // 16 MiB
	}
	// table-parity テスト用 (追出し経路も確実に通る小サイズ)
	parityCacheConfig = workerCacheConfig{
		biSlots:    1 << 12,
		pairSlots:  1 << 12,
		charSlots:  1 << 13,
		triSlots:   1 << 13,
		cwordSlots: 1 << 13,
	}
)

const outBucketBufBytes = 16380 // 1365 recs * 12B

type shardWorkerState struct {
	rw       *revWorker
	eng      *revEngine
	charMap  *charIDMapper
	spill    *memSpill64
	bounds   *spillBoundsSet
	content  []bool
	bos, eos uint64

	uni []int64
	df  []int64

	char1 [65536]int64
	char2 [1024 * 1024]uint32

	biMask     uint64
	triMask    uint64
	pairMask   uint64
	charMask   uint64
	cwordMask  uint64
	biCache    []cacheSlot2
	triCache   []cacheSlot2
	pairCache  []cacheSlot2
	charCache  []cacheSlot2
	cwordCache []cacheSlot2

	outBacking []byte
	outBufs    [numKinds][spillBuckets][]byte

	wids      []uint64
	uniqBuf   []uint64
	cwIds     []uint64
	charIDs   []uint32
	charCodes []uint32
	cwHashes  []uint64
	cwKeys    []uint64
	strBuf    [2048]byte
	sampleBuf []byte

	sampleCounter    int64
	sents            int64
	tokens           int64
	chars            int64
	cwordContentToks int64
}

func newShardWorkerState(eng *revEngine, charMap *charIDMapper, spill *memSpill64, bounds *spillBoundsSet, content []bool, V int, cfg workerCacheConfig) *shardWorkerState {
	backing := make([]byte, numKinds*spillBuckets*outBucketBufBytes)
	st := &shardWorkerState{
		rw:         newRevWorker(eng),
		eng:        eng,
		charMap:    charMap,
		spill:      spill,
		bounds:     bounds,
		content:    content,
		bos:        uint64(V),
		eos:        uint64(V + 1),
		uni:        make([]int64, V+2),
		df:         make([]int64, V+2),
		biMask:     cfg.biSlots - 1,
		triMask:    cfg.triSlots - 1,
		pairMask:   cfg.pairSlots - 1,
		charMask:   cfg.charSlots - 1,
		cwordMask:  cfg.cwordSlots - 1,
		biCache:    make([]cacheSlot2, cfg.biSlots),
		triCache:   make([]cacheSlot2, cfg.triSlots),
		pairCache:  make([]cacheSlot2, cfg.pairSlots),
		charCache:  make([]cacheSlot2, cfg.charSlots),
		cwordCache: make([]cacheSlot2, cfg.cwordSlots),
		outBacking: backing,
		wids:       make([]uint64, 0, 256),
		uniqBuf:    make([]uint64, 0, 256),
		cwIds:      make([]uint64, 0, 128),
		charIDs:    make([]uint32, 0, 520),
		charCodes:  make([]uint32, 0, 520),
		cwHashes:   make([]uint64, 0, 128),
		cwKeys:     make([]uint64, 0, 400),
		sampleBuf:  make([]byte, 0, 64<<10),
	}
	for k := 0; k < numKinds; k++ {
		for b := 0; b < spillBuckets; b++ {
			off := (k*spillBuckets + b) * outBucketBufBytes
			st.outBufs[k][b] = backing[off : off : off+outBucketBufBytes]
		}
	}
	return st
}

func (st *shardWorkerState) emitEvicted(kindIdx int, k uint64, c uint32) {
	b := st.bounds.bucketOf(kindIdx, k)
	buf := st.outBufs[kindIdx][b]
	if len(buf)+12 > cap(buf) {
		st.spill.writeRawBucket(kindIdx, b, buf)
		buf = buf[:0]
	}
	off := len(buf)
	buf = buf[:off+12]
	binary.LittleEndian.PutUint64(buf[off:], k)
	binary.LittleEndian.PutUint32(buf[off+8:], c)
	st.outBufs[kindIdx][b] = buf
}

func (st *shardWorkerState) pushCache2(kindIdx int, cache []cacheSlot2, mask uint64, k uint64) {
	h := (k ^ (k >> 33)) * 0xFF51AFD7ED558CCD
	s := &cache[(h^(h>>33))&mask]
	if s.c0 > 0 && s.k0 == k {
		if s.c0 < 0xFFFFFFFF {
			s.c0++
			return
		}
		st.emitEvicted(kindIdx, k, 0xFFFFFFFF)
		s.c0 = 1
		return
	}
	if s.c1 > 0 && s.k1 == k {
		if s.c1 < 0xFFFFFFFF {
			s.c1++
			return
		}
		st.emitEvicted(kindIdx, k, 0xFFFFFFFF)
		s.c1 = 1
		return
	}
	if s.c0 <= s.c1 {
		if s.c0 > 0 {
			st.emitEvicted(kindIdx, s.k0, s.c0)
		}
		s.k0 = k
		s.c0 = 1
	} else {
		if s.c1 > 0 {
			st.emitEvicted(kindIdx, s.k1, s.c1)
		}
		s.k1 = k
		s.c1 = 1
	}
}

func (st *shardWorkerState) pushCword2(k uint64) {
	s := &st.cwordCache[k&st.cwordMask]
	if s.c0 > 0 && s.k0 == k {
		if s.c0 < 0xFFFFFFFF {
			s.c0++
			return
		}
		st.emitEvicted(kindCword, k, 0xFFFFFFFF)
		s.c0 = 1
		return
	}
	if s.c1 > 0 && s.k1 == k {
		if s.c1 < 0xFFFFFFFF {
			s.c1++
			return
		}
		st.emitEvicted(kindCword, k, 0xFFFFFFFF)
		s.c1 = 1
		return
	}
	if s.c0 <= s.c1 {
		if s.c0 > 0 {
			st.emitEvicted(kindCword, s.k0, s.c0)
		}
		s.k0 = k
		s.c0 = 1
	} else {
		if s.c1 > 0 {
			st.emitEvicted(kindCword, s.k1, s.c1)
		}
		s.k1 = k
		s.c1 = 1
	}
}

func (st *shardWorkerState) drainCache2(kindIdx int, cache []cacheSlot2) {
	for i := range cache {
		s := &cache[i]
		if s.c0 > 0 {
			st.emitEvicted(kindIdx, s.k0, s.c0)
			s.c0 = 0
		}
		if s.c1 > 0 {
			st.emitEvicted(kindIdx, s.k1, s.c1)
			s.c1 = 0
		}
	}
}

func (st *shardWorkerState) flushOutBufsOnly() {
	for k := 0; k < numKinds; k++ {
		for b := 0; b < spillBuckets; b++ {
			if len(st.outBufs[k][b]) > 0 {
				st.spill.writeRawBucket(k, b, st.outBufs[k][b])
				st.outBufs[k][b] = st.outBufs[k][b][:0]
			}
		}
	}
}

func (st *shardWorkerState) flushAll() {
	const maxU32 = int64(0xFFFFFFFF)
	for cid := 1; cid < 65536; cid++ {
		c := st.char1[cid]
		if c > 0 {
			k := uint64(cid) << 48
			for c > 0 {
				take := c
				if take > maxU32 {
					take = maxU32
				}
				st.emitEvicted(kindChar, k, uint32(take))
				c -= take
			}
			st.char1[cid] = 0
		}
	}
	for c0 := 1; c0 < 1024; c0++ {
		base := c0 * 1024
		prefix := uint64(c0) << 48
		for c1 := 1; c1 < 1024; c1++ {
			if c := st.char2[base+c1]; c > 0 {
				st.emitEvicted(kindChar, prefix|(uint64(c1)<<32), c)
				st.char2[base+c1] = 0
			}
		}
	}
	st.drainCache2(kindBigram, st.biCache)
	st.drainCache2(kindTrigram, st.triCache)
	st.drainCache2(kindPair, st.pairCache)
	st.drainCache2(kindChar, st.charCache)
	st.drainCache2(kindCword, st.cwordCache)
	st.flushOutBufsOnly()
}

func (st *shardWorkerState) processSentence(runes []rune, wantSample bool) {
	toks := st.rw.segment(runes)
	if len(toks) == 0 {
		return
	}
	eng := st.eng
	st.sents++
	st.chars += int64(len(runes)) + 2

	// 1. 語彙 ID 列 & cword ハッシュ列
	st.wids = st.wids[:0]
	st.cwHashes = st.cwHashes[:0]
	for _, tk := range toks {
		var vid int32
		switch {
		case tk.kind == 2:
			vid = eng.xVocabID
			_, isCW, ch := normWordRunesEval(runes[tk.start:tk.end], st.strBuf[:0])
			if isCW {
				st.cwHashes = append(st.cwHashes, ch)
			}
			if wantSample {
				st.sampleBuf = append(st.sampleBuf, "<X> "...)
			}
		case tk.entIdx >= 0 && tk.kind == 0:
			em := &eng.entries[tk.entIdx]
			vid = em.vocabID
			if em.isCword {
				st.cwHashes = append(st.cwHashes, em.cwordHash)
			}
			if wantSample {
				st.sampleBuf = append(st.sampleBuf, numClassRunesToBuf(runes[tk.start:tk.end], st.strBuf[:0])...)
				st.sampleBuf = append(st.sampleBuf, ' ')
			}
		case tk.kind == 1 && tk.entIdx < 0:
			L := int(tk.end - tk.start)
			if L <= 512 {
				vid = eng.zeroVocabIDs[L]
			} else {
				vid = eng.unkVocabID
			}
			if wantSample {
				for z := 0; z < L; z++ {
					st.sampleBuf = append(st.sampleBuf, '0')
				}
				st.sampleBuf = append(st.sampleBuf, ' ')
			}
		case tk.kind == 0 && tk.entIdx < 0:
			r := runes[tk.start]
			if r >= 0 && r <= 0xFFFF {
				vid = eng.singleCharVocabID[r]
			} else {
				nb := numClassRunesToBuf(runes[tk.start:tk.end], st.strBuf[:0])
				if x, ok := eng.lookupVocabBytes(nb); ok {
					vid = x
				} else {
					vid = eng.unkVocabID
				}
			}
			_, isCW, ch := normWordRunesEval(runes[tk.start:tk.end], st.strBuf[:0])
			if isCW {
				st.cwHashes = append(st.cwHashes, ch)
			}
			if wantSample {
				st.sampleBuf = append(st.sampleBuf, numClassRunesToBuf(runes[tk.start:tk.end], st.strBuf[:0])...)
				st.sampleBuf = append(st.sampleBuf, ' ')
			}
		default: // tk.kind == 1 && tk.entIdx >= 0 (数字+漢数字マッチ)
			nb := numClassRunesToBuf(runes[tk.start:tk.end], st.strBuf[:0])
			if x, ok := eng.lookupVocabBytes(nb); ok {
				vid = x
			} else {
				vid = eng.unkVocabID
			}
			_, isCW, ch := normWordRunesEval(runes[tk.start:tk.end], st.strBuf[:0])
			if isCW {
				st.cwHashes = append(st.cwHashes, ch)
			}
			if wantSample {
				st.sampleBuf = append(st.sampleBuf, nb...)
				st.sampleBuf = append(st.sampleBuf, ' ')
			}
		}
		st.wids = append(st.wids, uint64(vid))
	}
	if wantSample {
		if len(st.sampleBuf) > 0 && st.sampleBuf[len(st.sampleBuf)-1] == ' ' {
			st.sampleBuf[len(st.sampleBuf)-1] = '\n'
		} else {
			st.sampleBuf = append(st.sampleBuf, '\n')
		}
	}

	// 2. uni / bigram / trigram (2-way Protected LFU Cache 経由)
	wids := st.wids
	st.tokens += int64(len(wids))
	prev := st.bos
	p2, p1 := st.bos, st.bos
	for _, id := range wids {
		st.uni[id]++
		st.pushCache2(kindBigram, st.biCache, st.biMask, prev<<shift|id)
		st.pushCache2(kindTrigram, st.triCache, st.triMask, p2<<(2*shift)|p1<<shift|id)
		prev = id
		p2, p1 = p1, id
	}
	st.pushCache2(kindBigram, st.biCache, st.biMask, prev<<shift|st.eos)
	st.pushCache2(kindTrigram, st.triCache, st.triMask, p2<<(2*shift)|p1<<shift|st.eos)

	// 3. df / pair
	st.uniqBuf = append(st.uniqBuf[:0], wids...)
	if len(st.uniqBuf) <= 32 {
		ub := st.uniqBuf
		for i := 1; i < len(ub); i++ {
			x := ub[i]
			j := i - 1
			for j >= 0 && ub[j] > x {
				ub[j+1] = ub[j]
				j--
			}
			ub[j+1] = x
		}
	} else {
		slices.Sort(st.uniqBuf)
	}
	st.cwIds = st.cwIds[:0]
	var last uint64 = ^uint64(0)
	for _, id := range st.uniqBuf {
		if id != last {
			last = id
			st.df[id]++
			if st.content[id] {
				st.cwIds = append(st.cwIds, id)
			}
		}
	}
	cws := st.cwIds
	for a := 0; a < len(cws); a++ {
		ca := cws[a] << shift
		for b := a + 1; b < len(cws); b++ {
			st.pushCache2(kindPair, st.pairCache, st.pairMask, ca|cws[b])
		}
	}

	// 4. char 1..4-gram (可逆 ID キー)
	st.charIDs = st.charIDs[:0]
	st.charIDs = append(st.charIDs, 1) // bosChar
	var maxID uint32 = 2
	for _, r := range runes {
		if isDigit(r) {
			r = '0'
		}
		cid := st.charMap.lookupFast(r)
		if cid > maxID {
			maxID = cid
		}
		st.charIDs = append(st.charIDs, cid)
	}
	st.charIDs = append(st.charIDs, 2) // eosChar

	cIDs := st.charIDs
	L := len(cIDs)
	if maxID <= 65535 {
		for i := 0; i < L; i++ {
			c0 := cIDs[i]
			st.char1[c0]++
			if i+1 < L {
				c1 := cIDs[i+1]
				if c0 < 1024 && c1 < 1024 {
					idx2 := c0*1024 + c1
					if st.char2[idx2] < 0xFFFFFFFF {
						st.char2[idx2]++
					} else {
						st.emitEvicted(kindChar, (uint64(c0)<<48)|(uint64(c1)<<32), 0xFFFFFFFF)
						st.char2[idx2] = 1
					}
				} else {
					st.pushCache2(kindChar, st.charCache, st.charMask, (uint64(c0)<<48)|(uint64(c1)<<32))
				}
				if i+2 < L {
					k3 := (uint64(c0) << 48) | (uint64(c1) << 32) | (uint64(cIDs[i+2]) << 16)
					st.pushCache2(kindChar, st.charCache, st.charMask, k3)
					if i+3 < L {
						st.pushCache2(kindChar, st.charCache, st.charMask, k3|uint64(cIDs[i+3]))
					}
				}
			}
		}
	} else {
		st.charCodes = st.charCodes[:0]
		st.charCodes = append(st.charCodes, bosChar)
		for _, r := range runes {
			if isDigit(r) {
				r = '0'
			}
			st.charCodes = append(st.charCodes, uint32(r))
		}
		st.charCodes = append(st.charCodes, eosChar)
		cCodes := st.charCodes
		for n := 1; n <= 4; n++ {
			for i := 0; i+n <= L; i++ {
				if k, ok := packCharRevKey(cIDs[i : i+n]); ok {
					st.pushCache2(kindChar, st.charCache, st.charMask, k)
				} else {
					var ext [4]uint32
					for j := 0; j < n; j++ {
						ext[j] = cCodes[i+j]
					}
					st.spill.writeCharExt(ext, 1)
				}
			}
		}
	}

	// 5. cword 1..3-gram
	st.cwordContentToks += int64(len(st.cwHashes))
	st.cwKeys = appendCwordSentenceHashKeys(st.cwHashes, st.cwKeys[:0])
	for _, ck := range st.cwKeys {
		st.pushCword2(ck)
	}
}

// ---------------------------------------------------------------- ゼロコピー Parquet バッチストリーミング

type rawDocBatch struct {
	startDoc int64
	cnt      int
	elemSz   int
	offBuf   []byte
	dataBuf  []byte
}

type parquetPipeReader struct {
	cmd *exec.Cmd
	out io.ReadCloser
	hdr [13]byte
}

func openParquetPipeReader(parquetPath string) *parquetPipeReader {
	cmd := exec.Command(parquetPythonExe, parquetStreamPy, parquetPath)
	stdout, err := cmd.StdoutPipe()
	check(err)
	cmd.Stderr = os.Stderr
	check(cmd.Start())
	return &parquetPipeReader{cmd: cmd, out: stdout}
}

func (pr *parquetPipeReader) readNextBatch(b *rawDocBatch, docOffset int64) (bool, int64) {
	_, err := io.ReadFull(pr.out, pr.hdr[:])
	check(err)
	cnt := binary.LittleEndian.Uint32(pr.hdr[0:4])
	if cnt == 0xFFFFFFFF {
		return false, 0
	}
	elemSz := int(pr.hdr[4])
	dataLen := int(binary.LittleEndian.Uint64(pr.hdr[5:13]))
	offBytes := (int(cnt) + 1) * elemSz

	b.startDoc = docOffset
	b.cnt = int(cnt)
	b.elemSz = elemSz
	if cap(b.offBuf) < offBytes {
		b.offBuf = make([]byte, offBytes)
	} else {
		b.offBuf = b.offBuf[:offBytes]
	}
	_, err = io.ReadFull(pr.out, b.offBuf)
	check(err)

	if cap(b.dataBuf) < dataLen {
		b.dataBuf = make([]byte, dataLen)
	} else {
		b.dataBuf = b.dataBuf[:dataLen]
	}
	if dataLen > 0 {
		_, err = io.ReadFull(pr.out, b.dataBuf)
		check(err)
	}
	return true, int64(cnt)
}

func (pr *parquetPipeReader) closeAndWait() {
	check(pr.cmd.Wait())
}

func ensureSpillBounds(boundsPath string, eng *revEngine, charMap *charIDMapper, content []bool, V int, sampleParquet string) *spillBoundsSet {
	if _, err := os.Stat(boundsPath); err == nil {
		return loadSpillBounds(boundsPath)
	}
	fmt.Printf("building spill_bounds.bin from %s...\n", sampleParquet)
	t0 := time.Now()
	rw := newRevWorker(eng)
	bos, eos := uint64(V), uint64(V+1)
	var sBi, sTri, sPair, sChar []uint64
	var normBuf []rune

	cmd := exec.Command(parquetPythonExe, parquetStreamPy, sampleParquet)
	stdout, err := cmd.StdoutPipe()
	check(err)
	cmd.Stderr = os.Stderr
	check(cmd.Start())

	var hdr [13]byte
	var offBuf, dataBuf []byte
	sents := 0
	const targetSents = 100_000
	for sents < targetSents {
		_, err := io.ReadFull(stdout, hdr[:])
		check(err)
		cnt := binary.LittleEndian.Uint32(hdr[0:4])
		if cnt == 0xFFFFFFFF {
			break
		}
		elemSz := int(hdr[4])
		dataLen := int(binary.LittleEndian.Uint64(hdr[5:13]))
		offBytes := (int(cnt) + 1) * elemSz
		if cap(offBuf) < offBytes {
			offBuf = make([]byte, offBytes)
		}
		offSlice := offBuf[:offBytes]
		_, err = io.ReadFull(stdout, offSlice)
		check(err)
		if cap(dataBuf) < dataLen {
			dataBuf = make([]byte, dataLen)
		}
		dataSlice := dataBuf[:dataLen]
		if dataLen > 0 {
			_, err = io.ReadFull(stdout, dataSlice)
			check(err)
		}
		var baseOff uint64
		if elemSz == 4 {
			baseOff = uint64(binary.LittleEndian.Uint32(offSlice[0:4]))
		} else {
			baseOff = binary.LittleEndian.Uint64(offSlice[0:8])
		}
		for k := 0; k < int(cnt) && sents < targetSents; k++ {
			var sOff, eOff uint64
			if elemSz == 4 {
				sOff = uint64(binary.LittleEndian.Uint32(offSlice[k*4:])) - baseOff
				eOff = uint64(binary.LittleEndian.Uint32(offSlice[(k+1)*4:])) - baseOff
			} else {
				sOff = binary.LittleEndian.Uint64(offSlice[k*8:]) - baseOff
				eOff = binary.LittleEndian.Uint64(offSlice[(k+1)*8:]) - baseOff
			}
			doc := string(dataSlice[sOff:eOff])
			splitAndNormalizeDoc(doc, eng.charKeep, normBuf, func(_ int, rs []rune) {
				if sents >= targetSents {
					return
				}
				toks := rw.segment(rs)
				wids := make([]uint64, len(toks))
				for idx, tk := range toks {
					switch {
					case tk.kind == 2:
						wids[idx] = uint64(eng.xVocabID)
					case tk.entIdx >= 0 && tk.kind == 0:
						wids[idx] = uint64(eng.entries[tk.entIdx].vocabID)
					case tk.kind == 1 && tk.entIdx < 0:
						if L := int(tk.end - tk.start); L <= 512 {
							wids[idx] = uint64(eng.zeroVocabIDs[L])
						} else {
							wids[idx] = uint64(eng.unkVocabID)
						}
					case tk.kind == 0 && tk.entIdx < 0:
						if r := rs[tk.start]; r >= 0 && r <= 0xFFFF {
							wids[idx] = uint64(eng.singleCharVocabID[r])
						} else {
							wids[idx] = uint64(eng.unkVocabID)
						}
					default:
						var sb [256]byte
						if x, ok := eng.lookupVocabBytes(numClassRunesToBuf(rs[tk.start:tk.end], sb[:0])); ok {
							wids[idx] = uint64(x)
						} else {
							wids[idx] = uint64(eng.unkVocabID)
						}
					}
				}
				prev, p2, p1 := bos, bos, bos
				for _, id := range wids {
					sBi = append(sBi, prev<<shift|id)
					sTri = append(sTri, p2<<(2*shift)|p1<<shift|id)
					prev = id
					p2, p1 = p1, id
				}
				sBi = append(sBi, prev<<shift|eos)
				sTri = append(sTri, p2<<(2*shift)|p1<<shift|eos)
				u := slices.Clone(wids)
				slices.Sort(u)
				u = slices.Compact(u)
				var cws []uint64
				for _, id := range u {
					if content[id] {
						cws = append(cws, id)
					}
				}
				for a := 0; a < len(cws); a++ {
					for b := a + 1; b < len(cws); b++ {
						sPair = append(sPair, cws[a]<<shift|cws[b])
					}
				}
				cids := make([]uint32, 0, len(rs)+2)
				cids = append(cids, 1)
				for _, r := range rs {
					if isDigit(r) {
						r = '0'
					}
					cids = append(cids, charMap.lookupFast(r))
				}
				cids = append(cids, 2)
				for n := 1; n <= 4; n++ {
					for i := 0; i+n <= len(cids); i++ {
						if ck, ok := packCharRevKey(cids[i : i+n]); ok {
							sChar = append(sChar, ck)
						}
					}
				}
				sents++
			})
		}
	}
	_ = cmd.Process.Kill()
	_ = cmd.Wait()

	bs := &spillBoundsSet{}
	bs.bounds[kindBigram] = quantileBounds63(sBi)
	bs.bounds[kindTrigram] = quantileBounds63(sTri)
	bs.bounds[kindPair] = quantileBounds63(sPair)
	bs.bounds[kindChar] = quantileBounds63(sChar)
	bs.bounds[kindCword] = equalBounds63()
	bs.initFastIndex()
	saveSpillBounds(boundsPath, bs)
	fmt.Printf("saved spill_bounds.bin in %.1fs (bi=%d tri=%d pair=%d char=%d)\n",
		time.Since(t0).Seconds(), len(sBi), len(sTri), len(sPair), len(sChar))
	return bs
}

// ---------------------------------------------------------------- table-parity コマンド (Step 1-3)

func cmdTableParity(args []string) {
	fs := flag.NewFlagSet("table-parity", flag.ExitOnError)
	assets := defaultAssetsDir()
	dictPath := fs.String("dict", filepath.Join(assets, "rev_dict.bin"), "rev_dict.bin")
	connPath := fs.String("conn", filepath.Join(assets, "connection.bin"), "connection.bin")
	charKeepPath := fs.String("charkeep", filepath.Join(assets, "char_keep.bin"), "char_keep.bin")
	vocabPath := fs.String("vocab", filepath.Join(assets, "fixed_vocab.txt"), "fixed_vocab.txt")
	boundsPath := fs.String("bounds", filepath.Join(assets, "spill_bounds.bin"), "spill_bounds.bin")
	charsBin := fs.String("chars", filepath.Join(kkcDir(), "corpus_natfull", "packed", "chars.bin"), "seed chars.bin (optional)")
	sampleParquet := fs.String("sample-parquet", "", "sample parquet path used if boundsPath does not exist")
	inPath := fs.String("in", filepath.Join(assets, "parity_in.tsv"), "parity_in.tsv")
	ktPath := fs.String("kt", filepath.Join(assets, "parity_gold_kt.tsv"), "parity_gold_kt.tsv")
	tmpDir := fs.String("tmp", defaultScratchDir("parity_tmp"), "temp work dir")
	pythonExe := fs.String("python", defaultPythonExe(), "Python executable")
	streamPy := fs.String("stream-py", defaultStreamPy(), "stream_parquet.py path")
	threads := fs.Int("threads", 8, "worker threads")
	check(fs.Parse(args))
	parquetPythonExe = *pythonExe
	parquetStreamPy = *streamPy

	t0 := time.Now()
	_ = os.RemoveAll(*tmpDir)
	check(os.MkdirAll(*tmpDir, 0o755))

	eng := newRevEngine(*dictPath, *connPath, *charKeepPath, *vocabPath)
	words, vocab := loadFixedVocab(*vocabPath)
	V := len(words)
	content := make([]bool, V)
	for i, w := range words {
		content[i] = isContent(w)
	}
	charMap := newCharIDMapper(*charsBin)
	if _, err := os.Stat(*boundsPath); err != nil {
		requireFlag(fs, "sample-parquet", *sampleParquet)
	}
	bs := ensureSpillBounds(*boundsPath, eng, charMap, content, V, *sampleParquet)

	// --- Side B: 新 1-pass 集計 + block compaction + runMergeFw2(minCount=1) ---
	var inTexts []string
	{
		f, err := os.Open(*inPath)
		check(err)
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<24)
		for sc.Scan() {
			_, text, ok := strings.Cut(sc.Text(), "\t")
			if !ok {
				panic("bad parity_in")
			}
			inTexts = append(inTexts, text)
		}
		check(sc.Err())
		f.Close()
	}

	bRunsDir := filepath.Join(*tmpDir, "b_runs")
	bBlocksDir := filepath.Join(*tmpDir, "b_blocks")
	bOutDir := filepath.Join(*tmpDir, "b_out")
	check(os.MkdirAll(bRunsDir, 0o755))
	check(os.MkdirAll(bBlocksDir, 0o755))

	memSpill := newMemSpill64(bs, 512)
	wStates := make([]*shardWorkerState, *threads)
	for t := 0; t < *threads; t++ {
		wStates[t] = newShardWorkerState(eng, charMap, memSpill, bs, content, V, parityCacheConfig)
	}

	// 3フェーズに分割してキャッシュ温存途中フラッシュ(flushOutBufsOnly) + 複数Run K-wayマージ経路を検証
	splits := [4]int{0, len(inTexts) / 3, (len(inTexts) * 2) / 3, len(inTexts)}
	for ph := 0; ph < 3; ph++ {
		pStart, pEnd := splits[ph], splits[ph+1]
		var wg sync.WaitGroup
		per := (pEnd - pStart + *threads - 1) / *threads
		for t := 0; t < *threads; t++ {
			a := pStart + t*per
			b := min(pEnd, a+per)
			if a >= b {
				continue
			}
			wg.Add(1)
			go func(tid, a, b int) {
				defer wg.Done()
				st := wStates[tid]
				var rbuf []rune
				for i := a; i < b; i++ {
					rbuf = rbuf[:0]
					for _, r := range inTexts[i] {
						rbuf = append(rbuf, r)
					}
					st.processSentence(rbuf, false)
				}
				if ph < 2 {
					st.flushOutBufsOnly()
				} else {
					st.flushAll()
				}
			}(t, a, b)
		}
		wg.Wait()
		memSpill.flushToRunPack(filepath.Join(bRunsDir, fmt.Sprintf("run_%03d", ph)), 4)
	}

	uniB := make([]int64, V+2)
	dfB := make([]int64, V+2)
	var totSentsB, totToksB, totCharsB, totCwToksB int64
	for _, st := range wStates {
		for i := range uniB {
			uniB[i] += st.uni[i]
			dfB[i] += st.df[i]
		}
		totSentsB += st.sents
		totToksB += st.tokens
		totCharsB += st.chars
		totCwToksB += st.cwordContentToks
	}

	blk0 := filepath.Join(bBlocksDir, "block_000")
	mergeRunsToBlockDir(bRunsDir, blk0, 4)
	saveUniDfBin(filepath.Join(blk0+".tmp", "uni_df.bin"), uniB, dfB)
	charMap.save(filepath.Join(blk0+".tmp", "chars_map.bin"))
	bmBytes, _ := json.Marshal(blockMeta{
		BlockID:          0,
		Shards:           1,
		Sentences:        totSentsB,
		UniqueSentences:  totSentsB,
		Tokens:           totToksB,
		Chars:            totCharsB,
		CWordContentToks: totCwToksB,
	})
	check(os.WriteFile(filepath.Join(blk0+".tmp", "meta.json"), bmBytes, 0o644))
	check(os.Rename(blk0+".tmp", blk0))

	runMergeFw2(bBlocksDir, bOutDir, "", *vocabPath, "", *tmpDir, 1, 1, false)

	// --- Side A: 既存 gold.tsv ベース集計ロジック (tables.go / ngrams.go / cword_ngram build.go) ---
	aOutDir := filepath.Join(*tmpDir, "a_out")
	check(os.MkdirAll(filepath.Join(aOutDir, "tables"), 0o755))
	check(os.MkdirAll(filepath.Join(aOutDir, "tables_cword"), 0o755))

	uniA := make([]int64, V+2)
	dfA := make([]int64, V+2)
	biMap := map[uint64]int64{}
	triMap := map[uint64]int64{}
	wgMap := map[uint64]int64{}
	pairMap := map[uint64]int64{}
	chMap := map[uint64]int64{}
	cwMap := map[uint64]int64{}
	var charsA, cwTokensA, sentsA int64

	kf, err := os.Open(*ktPath)
	check(err)
	sc := bufio.NewScanner(kf)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	bos, eos := uint64(V), uint64(V+1)
	var recWs, cwStrs []string
	var cwHs, cwKs []uint64
	for sc.Scan() {
		line := sc.Text()
		cols := strings.Split(line, "\t")
		sentsA++

		// surfaces()
		ws := surfaces(cols[3])
		ids := make([]uint64, len(ws))
		for i, w := range ws {
			if id, ok := vocab[w]; ok {
				ids[i] = uint64(id)
				uniA[id]++
			} else {
				panic("OOV in fixed_vocab during table-parity: " + w)
			}
		}
		prev := bos
		for _, id := range ids {
			biMap[prev<<shift|id]++
			prev = id
		}
		biMap[prev<<shift|eos]++

		seq3 := append(append([]uint64{bos, bos}, ids...), eos)
		for i := 0; i+2 < len(seq3); i++ {
			triMap[seq3[i]<<(2*shift)|seq3[i+1]<<shift|seq3[i+2]]++
		}
		for _, k := range wordNgramKeys(ids, bos, eos, 3, nil) {
			wgMap[k]++
		}
		u := slices.Clone(ids)
		slices.Sort(u)
		u = slices.Compact(u)
		var cws []uint64
		for _, id := range u {
			dfA[id]++
			if content[id] {
				cws = append(cws, id)
			}
		}
		for a := 0; a < len(cws); a++ {
			for b := a + 1; b < len(cws); b++ {
				pairMap[cws[a]<<shift|cws[b]]++
			}
		}

		// char
		textNC := numClass(cols[2])
		charsA += int64(utf8.RuneCountInString(cols[2])) + 2
		for _, k := range charNgramKeys(textNC, 4, nil) {
			chMap[k]++
		}

		// cword (build.go recoverWordsInto + appendCwordSentenceHashKeys)
		var ok bool
		recWs, ok = parityRecoverWordsInto(cols[2], cols[3], recWs)
		if !ok {
			panic("align fallback in BMP parity_gold_kt at " + cols[0])
		}
		cwStrs = cwStrs[:0]
		cwHs = cwHs[:0]
		for _, w := range recWs {
			if isContentCword(w) {
				cwStrs = append(cwStrs, w)
				cwHs = append(cwHs, tokHash(w))
			}
		}
		cwTokensA += int64(len(cwHs))
		cwKs = appendCwordSentenceHashKeys(cwHs, cwKs[:0])
		for _, k := range cwKs {
			cwMap[k]++
		}
	}
	check(sc.Err())
	kf.Close()
	cwordTotalA := cwTokensA + sentsA

	writeMapPair := func(dir, kName, cName string, m map[uint64]int64) {
		recs := make([]rec64, 0, len(m))
		for k, c := range m {
			recs = append(recs, rec64{k, c})
		}
		slices.SortFunc(recs, func(a, b rec64) int {
			if a.k < b.k {
				return -1
			}
			if a.k > b.k {
				return 1
			}
			return 0
		})
		ks := make([]uint64, len(recs))
		cs := make([]int64, len(recs))
		for i, r := range recs {
			ks[i] = r.k
			cs[i] = r.c
		}
		writeNpy(filepath.Join(dir, kName), "<u8", ks)
		writeNpy(filepath.Join(dir, cName), "<i8", cs)
	}
	writeMapPair(filepath.Join(aOutDir, "tables"), "bigram_keys.npy", "bigram_counts.npy", biMap)
	writeMapPair(filepath.Join(aOutDir, "tables"), "trigram_keys.npy", "trigram_counts.npy", triMap)
	writeMapPair(filepath.Join(aOutDir, "tables"), "wordgram_keys.npy", "wordgram_counts.npy", wgMap)
	writeMapPair(filepath.Join(aOutDir, "tables"), "pair_keys.npy", "pair_counts.npy", pairMap)
	writeMapPair(filepath.Join(aOutDir, "tables"), "char_keys.npy", "char_counts.npy", chMap)
	writeMapPair(filepath.Join(aOutDir, "tables_cword"), "cwordgram_keys.npy", "cwordgram_counts.npy", cwMap)

	// --- 厳密比較 ---
	cmpI64 := func(name string, a, b []int64) {
		if len(a) != len(b) {
			panic(fmt.Sprintf("%s len mismatch: A=%d B=%d", name, len(a), len(b)))
		}
		for i := range a {
			if a[i] != b[i] {
				panic(fmt.Sprintf("%s diff at %d: A=%d B=%d", name, i, a[i], b[i]))
			}
		}
		fmt.Printf("  PARITY OK: %-24s (%d elems)\n", name, len(a))
	}
	cmpPair := func(relK, relC string) {
		ak := asSlice[uint64](readNpy(filepath.Join(aOutDir, relK)), "<u8")
		ac := asSlice[int64](readNpy(filepath.Join(aOutDir, relC)), "<i8")
		bk := asSlice[uint64](readNpy(filepath.Join(bOutDir, relK)), "<u8")
		bc := asSlice[int64](readNpy(filepath.Join(bOutDir, relC)), "<i8")
		if len(ak) != len(bk) {
			panic(fmt.Sprintf("%s len mismatch: A=%d B=%d", relK, len(ak), len(bk)))
		}
		for i := range ak {
			if ak[i] != bk[i] || ac[i] != bc[i] {
				panic(fmt.Sprintf("%s diff at %d: A=(%d,%d) B=(%d,%d)", relK, i, ak[i], ac[i], bk[i], bc[i]))
			}
		}
		fmt.Printf("  PARITY OK: %-24s (%d entries)\n", relK, len(ak))
	}

	cmpI64("tables/uni.npy", uniA, asSlice[int64](readNpy(filepath.Join(bOutDir, "tables", "uni.npy")), "<i8"))
	cmpI64("tables/df.npy", dfA, asSlice[int64](readNpy(filepath.Join(bOutDir, "tables", "df.npy")), "<i8"))
	cmpPair(filepath.Join("tables", "bigram_keys.npy"), filepath.Join("tables", "bigram_counts.npy"))
	cmpPair(filepath.Join("tables", "trigram_keys.npy"), filepath.Join("tables", "trigram_counts.npy"))
	cmpPair(filepath.Join("tables", "wordgram_keys.npy"), filepath.Join("tables", "wordgram_counts.npy"))
	cmpPair(filepath.Join("tables", "pair_keys.npy"), filepath.Join("tables", "pair_counts.npy"))
	cmpPair(filepath.Join("tables", "char_keys.npy"), filepath.Join("tables", "char_counts.npy"))
	cmpPair(filepath.Join("tables_cword", "cwordgram_keys.npy"), filepath.Join("tables_cword", "cwordgram_counts.npy"))

	ctB, err := strconv.ParseInt(strings.TrimSpace(string(mustReadFile(filepath.Join(bOutDir, "tables", "char_total.txt")))), 10, 64)
	check(err)
	if charsA != ctB {
		panic(fmt.Sprintf("char_total mismatch: A=%d B=%d", charsA, ctB))
	}
	cwTB, err := strconv.ParseInt(strings.TrimSpace(string(mustReadFile(filepath.Join(bOutDir, "tables_cword", "cword_total.txt")))), 10, 64)
	check(err)
	if cwordTotalA != cwTB {
		panic(fmt.Sprintf("cword_total mismatch: A=%d B=%d", cwordTotalA, cwTB))
	}
	fmt.Printf("  PARITY OK: char_total=%d cword_total=%d\n", charsA, cwordTotalA)
	fmt.Printf("ALL TABLE PARITY PASSED in %.1fs\n", time.Since(t0).Seconds())
	_ = os.RemoveAll(*tmpDir)
}

func mustReadFile(p string) []byte {
	b, err := os.ReadFile(p)
	check(err)
	return b
}

func parityIsDigitRune(r rune) bool {
	return (r >= '0' && r <= '9') || (r >= '０' && r <= '９')
}

func parityIsLatinRune(r rune) bool {
	return (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z') || (r >= 'Ａ' && r <= 'Ｚ') || (r >= 'ａ' && r <= 'ｚ')
}

func parityParseWordFields(elem string) (surf, kind string, ok bool) {
	fieldIdx := 0
	start := 0
	for i := 0; i <= len(elem); i++ {
		if i == len(elem) || elem[i] == '\x1f' {
			switch fieldIdx {
			case 5:
				surf = elem[start:i]
			case 6:
				kind = elem[start:i]
				return surf, kind, true
			}
			fieldIdx++
			start = i + 1
		}
	}
	return "", "", false
}

func parityRecoverWordsInto(raw, wordCol string, dst []string) (words []string, alignedOK bool) {
	words = dst[:0]
	alignedOK = true
	bpos := 0
	nRaw := len(raw)

	start := 0
	for idx := 0; idx <= len(wordCol); idx++ {
		if idx == len(wordCol) || wordCol[idx] == '\x1e' {
			elem := wordCol[start:idx]
			start = idx + 1
			if elem == "" {
				continue
			}
			surf, kind, ok := parityParseWordFields(elem)
			if !ok {
				alignedOK = false
				continue
			}
			if kind == "2" {
				if bpos < nRaw {
					r, w := utf8.DecodeRuneInString(raw[bpos:])
					if parityIsLatinRune(r) {
						j := bpos + w
						for j < nRaw {
							r2, w2 := utf8.DecodeRuneInString(raw[j:])
							if !parityIsLatinRune(r2) && !parityIsDigitRune(r2) {
								break
							}
							j += w2
						}
						words = append(words, normWord(raw[bpos:j]))
						bpos = j
						continue
					}
				}
				alignedOK = false
				words = append(words, "<X>")
			} else {
				if bpos+len(surf) <= nRaw && raw[bpos:bpos+len(surf)] == surf {
					bpos += len(surf)
					words = append(words, normWord(surf))
					continue
				}
				matched := true
				sPos := 0
				tmpB := bpos
				for sPos < len(surf) {
					rSurf, ws := utf8.DecodeRuneInString(surf[sPos:])
					if tmpB >= nRaw {
						matched = false
						break
					}
					rRaw, wr := utf8.DecodeRuneInString(raw[tmpB:])
					if rRaw == rSurf || (parityIsDigitRune(rRaw) && parityIsDigitRune(rSurf)) {
						tmpB += wr
						sPos += ws
					} else {
						matched = false
						break
					}
				}
				if matched {
					bpos = tmpB
				} else {
					alignedOK = false
				}
				words = append(words, normWord(surf))
			}
		}
	}
	if bpos != nRaw {
		alignedOK = false
	}
	return words, alignedOK
}

// ---------------------------------------------------------------- 出力先容量安全弁 (ブロック中間統合)

func dirTotalSize(dir string) int64 {
	var tot int64
	_ = filepath.WalkDir(dir, func(_ string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		if info, err := d.Info(); err == nil {
			tot += info.Size()
		}
		return nil
	})
	return tot
}

func finishStagedZMerge(blocksRoot, stageDir string, srcDirs []string, mergedID int, t0 time.Time) {
	// バケット単位でマージし、Flush+Rename直後に元ブロックの該当ファイルを順次削除 (出力先の容量増分ゼロ)
	for kindIdx := 0; kindIdx < numKinds; kindIdx++ {
		kName := kindNames[kindIdx]
		for b := 0; b < spillBuckets; b++ {
			finalPath := filepath.Join(stageDir, fmt.Sprintf("%s_%03d.bin", kName, b))
			if _, err := os.Stat(finalPath); err != nil {
				tmpPath := finalPath + ".tmp"
				_ = os.Remove(tmpPath)
				var h readerHeap
				for _, bd := range srcDirs {
					bp := filepath.Join(bd, fmt.Sprintf("%s_%03d.bin", kName, b))
					if r := openBlockReader(bp); r != nil {
						h = append(h, r)
					}
				}
				if len(h) > 0 {
					of, err := os.Create(tmpPath)
					check(err)
					bw := bufio.NewWriterSize(of, 2<<20)
					mergeHeapToWriter(h, bw)
					check(bw.Flush())
					check(of.Close())
					check(os.Rename(tmpPath, finalPath))
				}
			}
			for _, bd := range srcDirs {
				bp := filepath.Join(bd, fmt.Sprintf("%s_%03d.bin", kName, b))
				_ = os.Remove(bp)
			}
		}
	}

	for _, bd := range srcDirs {
		check(os.RemoveAll(bd))
	}
	_ = os.Remove(filepath.Join(stageDir, "sources.txt"))
	finalDir := filepath.Join(blocksRoot, fmt.Sprintf("block_merged_%03d", mergedID))
	check(os.Rename(stageDir, finalDir))
	fmt.Printf("[Z-merge] merged %d blocks into %s in %.1fs (size=%.2f GiB)\n",
		len(srcDirs), filepath.Base(finalDir), time.Since(t0).Seconds(), float64(dirTotalSize(finalDir))/(1<<30))
}

func mergeBlocksOnZ(blocksRoot string, mergedID int) {
	t0 := time.Now()
	entries, err := os.ReadDir(blocksRoot)
	check(err)
	var srcDirs []string
	for _, e := range entries {
		if e.IsDir() && strings.HasPrefix(e.Name(), "block_") && !strings.HasSuffix(e.Name(), ".tmp") {
			srcDirs = append(srcDirs, filepath.Join(blocksRoot, e.Name()))
		}
	}
	if len(srcDirs) <= 1 {
		return
	}
	sort.Strings(srcDirs)

	stageDir := filepath.Join(blocksRoot, "stage_merged")
	_ = os.RemoveAll(stageDir)
	check(os.MkdirAll(stageDir, 0o755))

	var totSents, totUniq, totDup, totExcl, totToks, totChars, totCwToks int64
	var totShards int
	var uni, df []int64
	var bestCmPath string
	var bestCmSize int64

	for _, bd := range srcDirs {
		bMetaBytes, err := os.ReadFile(filepath.Join(bd, "meta.json"))
		check(err)
		var bm blockMeta
		check(json.Unmarshal(bMetaBytes, &bm))
		totShards += bm.Shards
		totSents += bm.Sentences
		totUniq += bm.UniqueSentences
		totDup += bm.SkippedDup
		totExcl += bm.SkippedExcl
		totToks += bm.Tokens
		totChars += bm.Chars
		totCwToks += bm.CWordContentToks

		u, d := loadUniDfBin(filepath.Join(bd, "uni_df.bin"))
		if uni == nil {
			uni = make([]int64, len(u))
			df = make([]int64, len(d))
		}
		for i := range uni {
			uni[i] += u[i]
			df[i] += d[i]
		}
		cmPath := filepath.Join(bd, "chars_map.bin")
		if st, err := os.Stat(cmPath); err == nil && st.Size() >= bestCmSize {
			bestCmPath = cmPath
			bestCmSize = st.Size()
		}
	}

	saveUniDfBin(filepath.Join(stageDir, "uni_df.bin"), uni, df)
	if bestCmPath != "" {
		copyFileStream(bestCmPath, filepath.Join(stageDir, "chars_map.bin"))
	}

	// char_ext.bin をバケット削除前に先行マージ
	extMap := map[[4]uint32]int64{}
	for _, bd := range srcDirs {
		ep := filepath.Join(bd, "char_ext.bin")
		if data, err := os.ReadFile(ep); err == nil {
			for i := 0; i+24 <= len(data); i += 24 {
				var key [4]uint32
				for j := 0; j < 4; j++ {
					key[j] = binary.LittleEndian.Uint32(data[i+j*4:])
				}
				extMap[key] += int64(binary.LittleEndian.Uint64(data[i+16:]))
			}
		}
	}
	if len(extMap) > 0 {
		outExt, err := os.Create(filepath.Join(stageDir, "char_ext.bin"))
		check(err)
		var buf [24]byte
		for key, c := range extMap {
			for j := 0; j < 4; j++ {
				binary.LittleEndian.PutUint32(buf[j*4:], key[j])
			}
			binary.LittleEndian.PutUint64(buf[16:24], uint64(c))
			_, err = outExt.Write(buf[:])
			check(err)
		}
		check(outExt.Close())
	}

	mb, err := json.MarshalIndent(blockMeta{
		BlockID:          mergedID,
		Shards:           totShards,
		Sentences:        totSents,
		UniqueSentences:  totUniq,
		SkippedDup:       totDup,
		SkippedExcl:      totExcl,
		Tokens:           totToks,
		Chars:            totChars,
		CWordContentToks: totCwToks,
		ElapsedSec:       0,
	}, "", "  ")
	check(err)
	check(os.WriteFile(filepath.Join(stageDir, "meta.json"), append(mb, '\n'), 0o644))

	srcList := make([]string, len(srcDirs))
	for i, s := range srcDirs {
		srcList[i] = filepath.Base(s)
	}
	check(os.WriteFile(filepath.Join(stageDir, "sources.txt"), []byte(strings.Join(srcList, "\n")+"\n"), 0o644))

	finishStagedZMerge(blocksRoot, stageDir, srcDirs, mergedID, t0)
}

// ---------------------------------------------------------------- Phase 2 本番ランナー (build-fw2)

type fw2State struct {
	DoneShards   []string `json:"done_shards"`
	NextBlockID  int      `json:"next_block_id"`
	NextMergeID  int      `json:"next_merge_id"`
	TotalSents   int64    `json:"total_sents"`
	TotalUnique  int64    `json:"total_unique"`
	TotalDup     int64    `json:"total_dup"`
	TotalExcl    int64    `json:"total_excl"`
	TotalTokens  int64    `json:"total_tokens"`
	UpdatedAt    string   `json:"updated_at"`
}

func loadFw2State(path string) *fw2State {
	st := &fw2State{}
	b, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return st
		}
		panic(err)
	}
	check(json.Unmarshal(b, st))
	return st
}

func saveFw2State(path string, st *fw2State) {
	st.UpdatedAt = time.Now().Format(time.RFC3339)
	b, err := json.MarshalIndent(st, "", "  ")
	check(err)
	tmp := path + ".tmp"
	check(os.WriteFile(tmp, append(b, '\n'), 0o644))
	check(os.Rename(tmp, path))
}

func recoverStagedZMerge(blocksRoot string) int {
	stageDir := filepath.Join(blocksRoot, "stage_merged")
	if _, err := os.Stat(stageDir); err == nil {
		srcFile := filepath.Join(stageDir, "sources.txt")
		if b, err := os.ReadFile(srcFile); err == nil {
			var srcDirs []string
			for _, line := range strings.Split(string(b), "\n") {
				line = strings.TrimSpace(line)
				if line != "" {
					srcDirs = append(srcDirs, filepath.Join(blocksRoot, line))
				}
			}
			var bm blockMeta
			if mb, err := os.ReadFile(filepath.Join(stageDir, "meta.json")); err == nil {
				_ = json.Unmarshal(mb, &bm)
			}
			fmt.Printf("resuming interrupted Z-merge into block_merged_%03d (%d sources)...\n", bm.BlockID, len(srcDirs))
			finishStagedZMerge(blocksRoot, stageDir, srcDirs, bm.BlockID, time.Now())
			return bm.BlockID + 1
		}
		_ = os.RemoveAll(stageDir)
	}
	return 0
}

func copyFileAtomicWithLog(src, dst, label string) {
	t0 := time.Now()
	tmp := dst + ".tmp"
	copyFileStream(src, tmp)
	check(os.Rename(tmp, dst))
	fmt.Printf("[CKPT-Z] synced %s in %.1fs\n", label, time.Since(t0).Seconds())
}

func cmdBuildFw2(args []string) {
	if unsafe.Sizeof(cacheSlot2{}) != 32 {
		panic(fmt.Sprintf("cacheSlot2 size mismatch: %d", unsafe.Sizeof(cacheSlot2{})))
	}

	fs := flag.NewFlagSet("build-fw2", flag.ExitOnError)
	assets := defaultAssetsDir()
	trainDir := fs.String("train-dir", os.Getenv("FINEWEB2_TRAIN_DIR"), "FineWeb2 parquet dir (or FINEWEB2_TRAIN_DIR)")
	outZ := fs.String("out-z", "", "output root dir for blocks / ckpt / w2v_sample / parent_tables")
	scratch := fs.String("scratch", defaultScratchDir("fw2_scratch"), "local fast scratch dir")
	ckptLocal := fs.String("ckpt-local", defaultScratchDir("fw2_ckpt"), "local bloom checkpoint dir")
	prefetchDir := fs.String("prefetch-dir", defaultScratchDir("fw2_prefetch"), "local prefetch dir")
	dictPath := fs.String("dict", filepath.Join(assets, "rev_dict.bin"), "rev_dict.bin")
	connPath := fs.String("conn", filepath.Join(assets, "connection.bin"), "connection.bin")
	charKeepPath := fs.String("charkeep", filepath.Join(assets, "char_keep.bin"), "char_keep.bin")
	vocabPath := fs.String("vocab", filepath.Join(assets, "fixed_vocab.txt"), "fixed_vocab.txt")
	boundsPath := fs.String("bounds", filepath.Join(assets, "spill_bounds.bin"), "spill_bounds.bin")
	charsBin := fs.String("chars", filepath.Join(kkcDir(), "corpus_natfull", "packed", "chars.bin"), "optional seed chars.bin")
	exclNorm := fs.String("excl-norm", filepath.Join(assets, "exclude_norm.txt"), "exclude_norm.txt")
	exclKeys := fs.String("excl-keys", filepath.Join(assets, "exclude_keys.txt"), "exclude_keys.txt")
	pythonExe := fs.String("python", defaultPythonExe(), "Python executable")
	streamPy := fs.String("stream-py", defaultStreamPy(), "stream_parquet.py path")
	threads := fs.Int("threads", 12, "worker threads")
	memSpillGB := fs.Int("mem-spill-gb", 4, "in-memory spill flush threshold in GiB")
	compactShards := fs.Int("compact-shards", 3, "shards per block merge to output dir")
	compactGB := fs.Int("compact-gb", 30, "local runs disk GiB threshold for block merge")
	compactConc := fs.Int("compact-conc", 2, "background K-way merge concurrency")
	ckptBlocks := fs.Int("ckpt-blocks", 3, "commit bloom & state.json every N blocks")
	zBloomShards := fs.Int("z-bloom-shards", 27, "sync bloom.bin to output dir every N shards")
	zMergeGB := fs.Int("z-merge-gb", 1650, "auto merge output blocks if total exceeds this GiB")
	maxShards := fs.Int("max-shards", 0, "max shards to process in this run (0 = all)")
	skipBloomSave := fs.Bool("skip-bloom-save", false, "skip writing 8GiB bloom checkpoint")
	check(fs.Parse(args))
	requireFlag(fs, "train-dir", *trainDir)
	requireFlag(fs, "out-z", *outZ)
	parquetPythonExe = *pythonExe
	parquetStreamPy = *streamPy

	debug.SetGCPercent(200)
	debug.SetMemoryLimit(28 << 30)

	tRun := time.Now()
	blocksRoot := filepath.Join(*outZ, "blocks")
	ckptDir := filepath.Join(*outZ, "ckpt")
	w2vDir := filepath.Join(*outZ, "w2v_sample")
	parentDir := filepath.Join(*outZ, "parent_tables")
	for _, d := range []string{blocksRoot, ckptDir, w2vDir, parentDir} {
		check(os.MkdirAll(d, 0o755))
	}

	runsDirs := [2]string{
		filepath.Join(*scratch, "runs_0"),
		filepath.Join(*scratch, "runs_1"),
	}
	for _, rd := range runsDirs {
		_ = os.RemoveAll(rd)
		check(os.MkdirAll(rd, 0o755))
	}
	// 旧 spill_0 / spill_1 フォルダが残っていれば掃除
	for _, oldSp := range []string{filepath.Join(*scratch, "spill_0"), filepath.Join(*scratch, "spill_1")} {
		_ = os.RemoveAll(oldSp)
	}
	_ = os.RemoveAll(*prefetchDir)
	check(os.MkdirAll(*prefetchDir, 0o755))

	// ローカル SATA ckpt dir (絶対に起動時 RemoveAll しない)
	check(os.MkdirAll(*ckptLocal, 0o755))
	localBloomCommitted := filepath.Join(*ckptLocal, "bloom_committed.bin")
	localBloomPending := filepath.Join(*ckptLocal, "bloom_pending.bin")
	localBloomState := filepath.Join(*ckptLocal, "bloom_state.json")
	_ = os.Remove(localBloomPending)
	_ = os.Remove(localBloomPending + ".tmp")
	_ = os.Remove(localBloomCommitted + ".tmp")
	_ = os.Remove(filepath.Join(*scratch, "w2v_cur.txt.gz"))
	if oldW2v, err := filepath.Glob(filepath.Join(*scratch, "w2v_block_*.txt.gz")); err == nil {
		for _, p := range oldW2v {
			_ = os.Remove(p)
		}
	}

	// 未完の .tmp クリーンアップ & interrupted Z-merge リカバリ
	if ents, err := os.ReadDir(blocksRoot); err == nil {
		for _, e := range ents {
			if e.IsDir() && strings.HasSuffix(e.Name(), ".tmp") {
				_ = os.RemoveAll(filepath.Join(blocksRoot, e.Name()))
			}
		}
	}
	recoveredMergeID := recoverStagedZMerge(blocksRoot)

	statePath := filepath.Join(ckptDir, "state.json")
	st := loadFw2State(statePath)
	if recoveredMergeID > st.NextMergeID {
		st.NextMergeID = recoveredMergeID
	}
	// state.json 未コミットの block_NNN 残骸があれば除去 (冪等再開)
	if ents, err := os.ReadDir(blocksRoot); err == nil {
		for _, e := range ents {
			name := e.Name()
			if e.IsDir() && strings.HasPrefix(name, "block_") && !strings.HasPrefix(name, "block_merged_") && !strings.HasSuffix(name, ".tmp") {
				if bid, err := strconv.Atoi(strings.TrimPrefix(name, "block_")); err == nil && bid >= st.NextBlockID {
					fmt.Printf("removing uncommitted block dir %s (next_block_id=%d)\n", name, st.NextBlockID)
					_ = os.RemoveAll(filepath.Join(blocksRoot, name))
				}
			}
		}
	}

	doneMap := make(map[string]bool, len(st.DoneShards))
	for _, s := range st.DoneShards {
		doneMap[s] = true
	}

	// 全 Parquet ファイル一覧取得 (昇順)
	allParquets, err := filepath.Glob(filepath.Join(*trainDir, "*.parquet"))
	check(err)
	sort.Strings(allParquets)
	var todo []string
	for _, p := range allParquets {
		if !doneMap[filepath.Base(p)] {
			todo = append(todo, p)
		}
	}
	if *maxShards > 0 && len(todo) > *maxShards {
		todo = todo[:*maxShards]
	}
	memSpillPoolChunks := int((int64(*memSpillGB)<<30 + (280 << 20)) / memChunkBytes)
	memSpillLimit := int64(*memSpillGB) << 30
	fmt.Printf("build-fw2: total=%d already_done=%d todo=%d threads=%d memSpill=%dGiB(%d chunks) compact=(%d shards or %d GiB bgConc=%d) ckptBlocks=%d scratch=%s ckptLocal=%s prefetch=%s zMerge=%dGiB\n",
		len(allParquets), len(doneMap), len(todo), *threads, *memSpillGB, memSpillPoolChunks, *compactShards, *compactGB, *compactConc, *ckptBlocks, *scratch, *ckptLocal, *prefetchDir, *zMergeGB)
	if len(todo) == 0 {
		fmt.Println("all shards already completed!")
		return
	}

	eng := newRevEngine(*dictPath, *connPath, *charKeepPath, *vocabPath)
	words, _ := loadFixedVocab(*vocabPath)
	V := len(words)
	content := make([]bool, V)
	for i, w := range words {
		content[i] = isContent(w)
	}
	ex := loadExcludeSet(*exclNorm, *exclKeys)

	var charMap *charIDMapper
	ckptCharMap := filepath.Join(ckptDir, "chars_map.bin")
	if _, err := os.Stat(ckptCharMap); err == nil {
		charMap = loadCharIDMapper(ckptCharMap)
		fmt.Printf("resumed chars_map.bin (%d runes)\n", len(charMap.snapshotRunes())-1)
	} else {
		charMap = newCharIDMapper(*charsBin)
	}
	bs := ensureSpillBounds(*boundsPath, eng, charMap, content, V, allParquets[0])

	type localBloomMeta struct {
		NextBlockID int `json:"next_block_id"`
	}
	saveLocalBloomMeta := func(nextBlkID int) {
		b, err := json.Marshal(localBloomMeta{NextBlockID: nextBlkID})
		check(err)
		tmp := localBloomState + ".tmp"
		check(os.WriteFile(tmp, b, 0o644))
		check(os.Rename(tmp, localBloomState))
	}

	bf := newBloomFilter()
	bloomPath := filepath.Join(ckptDir, "bloom.bin")
	if len(doneMap) > 0 {
		loadedLocal := false
		if lbmBytes, err := os.ReadFile(localBloomState); err == nil {
			var lbm localBloomMeta
			if json.Unmarshal(lbmBytes, &lbm) == nil && lbm.NextBlockID == st.NextBlockID {
				if info, err := os.Stat(localBloomCommitted); err == nil && info.Size() == int64(bloomWords)*8 {
					fmt.Printf("resuming local SATA bloom checkpoint (next_block_id=%d)...\n", lbm.NextBlockID)
					bf.load(localBloomCommitted)
					loadedLocal = true
				}
			}
		}
		if !loadedLocal {
			if _, err := os.Stat(bloomPath); err == nil {
				bf.load(bloomPath)
				if !*skipBloomSave {
					bf.save(localBloomCommitted)
					saveLocalBloomMeta(st.NextBlockID)
				}
			}
		}
	}

	// バックグラウンドプリフェッチ (常に次の最大2本をローカル一時領域へコピー)
	type fetchedShard struct {
		srcPath   string
		localPath string
		name      string
		copySec   float64
	}
	fetchCh := make(chan fetchedShard, 2)
	go func() {
		for _, src := range todo {
			tf := time.Now()
			name := filepath.Base(src)
			dst := filepath.Join(*prefetchDir, name)
			tmp := dst + ".part"
			copyFileStream(src, tmp)
			check(os.Rename(tmp, dst))
			fetchCh <- fetchedShard{srcPath: src, localPath: dst, name: name, copySec: time.Since(tf).Seconds()}
		}
		close(fetchCh)
	}()

	// memSpill64 チャンクプール初期化 (約 8.53 GiB) ＋ ワーカー状態 (計 192 MiB キャッシュ)
	memSpill := newMemSpill64(bs, memSpillPoolChunks)
	wStates := make([]*shardWorkerState, *threads)
	for t := 0; t < *threads; t++ {
		wStates[t] = newShardWorkerState(eng, charMap, memSpill, bs, content, V, prodCacheConfig)
	}

	runsIdx := 0
	runSeq := 0
	curBlockID := st.NextBlockID
	blocksSinceCkpt := 0
	shardsSinceZBloom := 0
	blockShards := []string{}
	var blockTotalSents, blockDup, blockExcl int64
	w2vLocalPath := filepath.Join(*scratch, "w2v_cur.txt.gz")
	var w2vFile *os.File
	var w2vGz *gzip.Writer
	var w2vMu sync.Mutex
	openW2v := func() {
		f, err := os.Create(w2vLocalPath)
		check(err)
		w2vFile = f
		w2vGz = gzip.NewWriter(f)
	}
	openW2v()

	type mergeJob struct {
		blockID        int
		runsDir        string
		w2vLocalFile   string
		shards         []string
		totSents       int64
		uniqSents      int64
		dupSents       int64
		exclSents      int64
		tokens         int64
		chars          int64
		cwToks         int64
		uniBlock       []int64
		dfBlock        []int64
		charRunes      []rune
		conc           int
		saveCkpt       bool
		syncBloomToZ   bool
		flushStartTime time.Time
		flushDtSec     float64
	}

	// Compactor 専有の未コミット累計 (compRunning 待機中以外触れられない)
	var pendShards []string
	var pendSents, pendUniq, pendDup, pendExcl, pendTokens int64
	var compWg sync.WaitGroup
	compRunning := false
	lastSyncedZBloom := false

	runMergeJob := func(j *mergeJob) {
		tc0 := time.Now()
		blkDir := filepath.Join(blocksRoot, fmt.Sprintf("block_%03d", j.blockID))
		tmpBlk := blkDir + ".tmp"
		uniqSum, runsB := mergeRunsToBlockDir(j.runsDir, blkDir, j.conc)

		saveUniDfBin(filepath.Join(tmpBlk, "uni_df.bin"), j.uniBlock, j.dfBlock)
		saveCharRunes(filepath.Join(tmpBlk, "chars_map.bin"), j.charRunes)
		bm := blockMeta{
			BlockID:          j.blockID,
			Shards:           len(j.shards),
			Sentences:        j.totSents,
			UniqueSentences:  j.uniqSents,
			SkippedDup:       j.dupSents,
			SkippedExcl:      j.exclSents,
			Tokens:           j.tokens,
			Chars:            j.chars,
			CWordContentToks: j.cwToks,
			ElapsedSec:       j.flushDtSec + time.Since(tc0).Seconds(),
		}
		mb, err := json.MarshalIndent(bm, "", "  ")
		check(err)
		check(os.WriteFile(filepath.Join(tmpBlk, "meta.json"), append(mb, '\n'), 0o644))
		check(os.Rename(tmpBlk, blkDir))

		// w2v sample 転送
		if _, err := os.Stat(j.w2vLocalFile); err == nil {
			dstW2v := filepath.Join(w2vDir, fmt.Sprintf("sample_block_%03d.txt.gz", j.blockID))
			copyFileAtomicWithLog(j.w2vLocalFile, dstW2v, filepath.Base(dstW2v))
			_ = os.Remove(j.w2vLocalFile)
		}

		pendShards = append(pendShards, j.shards...)
		pendSents += j.totSents
		pendUniq += j.uniqSents
		pendDup += j.dupSents
		pendExcl += j.exclSents
		pendTokens += j.tokens

		if j.saveCkpt {
			saveCharRunes(ckptCharMap, j.charRunes)
			if !*skipBloomSave {
				check(os.Rename(localBloomPending, localBloomCommitted))
				saveLocalBloomMeta(j.blockID + 1)
			}
			st.DoneShards = append(st.DoneShards, pendShards...)
			st.NextBlockID = j.blockID + 1
			st.TotalSents += pendSents
			st.TotalUnique += pendUniq
			st.TotalDup += pendDup
			st.TotalExcl += pendExcl
			st.TotalTokens += pendTokens
			saveFw2State(statePath, st)
			pendShards = pendShards[:0]
			pendSents, pendUniq, pendDup, pendExcl, pendTokens = 0, 0, 0, 0, 0

			if j.syncBloomToZ && !*skipBloomSave {
				copyFileAtomicWithLog(localBloomCommitted, bloomPath, "bloom.bin (8 GiB)")
				lastSyncedZBloom = true
			} else {
				lastSyncedZBloom = false
			}
		} else {
			lastSyncedZBloom = false
		}

		fmt.Printf("[MERGE-BG] block_%03d (%d shards, ckpt=%v): runs=%.2f GiB uniqKeys=%d uniqSents=%d dup=%d excl=%d flush=%.1fs bg=%.1fs\n",
			j.blockID, len(j.shards), j.saveCkpt, float64(runsB)/(1<<30), uniqSum, j.uniqSents, j.dupSents, j.exclSents, j.flushDtSec, time.Since(tc0).Seconds())

		// 出力先容量安全弁チェック
		if zSz := dirTotalSize(blocksRoot); zSz > int64(*zMergeGB)<<30 {
			fmt.Printf("[Z-SAFETY] blocks size %.2f GiB > %d GiB, merging blocks on Z...\n", float64(zSz)/(1<<30), *zMergeGB)
			mergeBlocksOnZ(blocksRoot, st.NextMergeID)
			st.NextMergeID++
			saveFw2State(statePath, st)
		}
	}

	commitBlock := func(isFinal bool) {
		if len(blockShards) == 0 {
			return
		}
		// 1. 前回 Compactor が動作中なら待機
		if compRunning {
			tw := time.Now()
			compWg.Wait()
			compRunning = false
			if waitSec := time.Since(tw).Seconds(); waitSec > 0.5 {
				fmt.Printf("[SYNC] waited %.1fs for previous bg-merge\n", waitSec)
			}
		}

		tf0 := time.Now()
		// 2. 全12ワーカー並列で char1/char2/cacheLine5/outBufs を全フラッシュ
		var fwg sync.WaitGroup
		for t := 0; t < *threads; t++ {
			fwg.Add(1)
			go func(ws *shardWorkerState) {
				defer fwg.Done()
				ws.flushAll()
			}(wStates[t])
		}
		fwg.Wait()

		// 残存インメモリバッチを最終 Run として NVMe へソート出力 (12並列)
		if memSpill.totalBytes.Load() > 0 || runSeq == 0 {
			runPrefix := filepath.Join(runsDirs[runsIdx], fmt.Sprintf("run_%03d", runSeq))
			runSeq++
			memSpill.flushToRunPack(runPrefix, *threads)
		}

		// 3. w2v クローズ
		if w2vGz != nil {
			check(w2vGz.Close())
			check(w2vFile.Close())
			w2vGz, w2vFile = nil, nil
		}
		w2vBlockPath := filepath.Join(*scratch, fmt.Sprintf("w2v_block_%03d.txt.gz", curBlockID))
		_ = os.Remove(w2vBlockPath)
		check(os.Rename(w2vLocalPath, w2vBlockPath))

		// 4. ckptBlocks 周期または最終ブロック時は bloom_pending.bin をローカル作業先へ保存
		blocksSinceCkpt++
		saveCkpt := isFinal || (blocksSinceCkpt >= *ckptBlocks)
		shardsSnap := slices.Clone(blockShards)
		shardsSinceZBloom += len(shardsSnap)
		syncZ := false
		if saveCkpt {
			blocksSinceCkpt = 0
			if !*skipBloomSave {
				bf.save(localBloomPending)
			}
			if isFinal || shardsSinceZBloom >= *zBloomShards {
				syncZ = true
				shardsSinceZBloom = 0
			}
		}

		// 5. 集計スナップショット & リセット
		uniBlock := make([]int64, V+2)
		dfBlock := make([]int64, V+2)
		var blkUniq, blkToks, blkChars, blkCwToks int64
		for _, ws := range wStates {
			for i := range uniBlock {
				uniBlock[i] += ws.uni[i]
				dfBlock[i] += ws.df[i]
				ws.uni[i] = 0
				ws.df[i] = 0
			}
			blkUniq += ws.sents
			blkToks += ws.tokens
			blkChars += ws.chars
			blkCwToks += ws.cwordContentToks
			ws.sents, ws.tokens, ws.chars, ws.cwordContentToks = 0, 0, 0, 0
		}

		mConc := *compactConc
		if isFinal && mConc < 6 {
			mConc = 6
		}
		job := &mergeJob{
			blockID:        curBlockID,
			runsDir:        runsDirs[runsIdx],
			w2vLocalFile:   w2vBlockPath,
			shards:         shardsSnap,
			totSents:       blockTotalSents,
			uniqSents:      blkUniq,
			dupSents:       blockDup,
			exclSents:      blockExcl,
			tokens:         blkToks,
			chars:          blkChars,
			cwToks:         blkCwToks,
			uniBlock:       uniBlock,
			dfBlock:        dfBlock,
			charRunes:      charMap.snapshotRunes(),
			conc:           mConc,
			saveCkpt:       saveCkpt,
			syncBloomToZ:   syncZ,
			flushStartTime: tf0,
			flushDtSec:     time.Since(tf0).Seconds(),
		}

		// 6. 反対面の runsDir と新しい w2v を開く
		curBlockID++
		blockShards = blockShards[:0]
		blockTotalSents, blockDup, blockExcl = 0, 0, 0
		runsIdx ^= 1
		runSeq = 0
		_ = os.RemoveAll(runsDirs[runsIdx])
		check(os.MkdirAll(runsDirs[runsIdx], 0o755))
		openW2v()

		// 7. バックグラウンド K-way マージ起動 (メインワーカーは即次シャードへ)
		fmt.Printf("[FLUSH-FG] block_%03d (%d shards, ckpt=%v) flushed in %.1fs -> bg K-way merge (conc=%d) started\n",
			job.blockID, len(job.shards), job.saveCkpt, job.flushDtSec, job.conc)
		compRunning = true
		compWg.Add(1)
		go func(j *mergeJob) {
			defer compWg.Done()
			runMergeJob(j)
		}(job)
	}

	freeCh := make(chan *rawDocBatch, 8)
	for i := 0; i < 8; i++ {
		freeCh <- &rawDocBatch{}
	}

	shardIdx := 0
	for fsItem := range fetchCh {
		shardIdx++
		ts0 := time.Now()
		shardStem := strings.TrimSuffix(fsItem.name, ".parquet")
		shardKeys := ex.keysByShard[shardStem]

		pr := openParquetPipeReader(fsItem.localPath)
		var shardSents, shardUniq, shardDup, shardExcl atomic.Int64
		var docOffset int64
		var shardRunSortSec float64
		var shardRunsCount int
		eof := false

		for !eof {
			batchCh := make(chan *rawDocBatch, 6)
			var wg sync.WaitGroup
			for wid := 0; wid < *threads; wid++ {
				wg.Add(1)
				go func(wid int) {
					defer wg.Done()
					ws := wStates[wid]
					var normBuf []rune
					var lSents, lUniq, lDup, lExcl int64
					for b := range batchCh {
						offBuf := b.offBuf
						dataBuf := b.dataBuf
						var baseOff uint64
						if b.elemSz == 4 {
							baseOff = uint64(binary.LittleEndian.Uint32(offBuf[0:4]))
						} else {
							baseOff = binary.LittleEndian.Uint64(offBuf[0:8])
						}
						for k := 0; k < b.cnt; k++ {
							var sOff, eOff uint64
							if b.elemSz == 4 {
								sOff = uint64(binary.LittleEndian.Uint32(offBuf[k*4:])) - baseOff
								eOff = uint64(binary.LittleEndian.Uint32(offBuf[(k+1)*4:])) - baseOff
							} else {
								sOff = binary.LittleEndian.Uint64(offBuf[k*8:]) - baseOff
								eOff = binary.LittleEndian.Uint64(offBuf[(k+1)*8:]) - baseOff
							}
							docID := b.startDoc + int64(k)
							splitAndNormalizeDocBytes(dataBuf[sOff:eOff], eng.charKeep, normBuf, func(sentIdx int, rs []rune) {
								lSents++
								if shardKeys != nil {
									if _, hit := shardKeys[[2]int64{docID, int64(sentIdx)}]; hit {
										lExcl++
										return
									}
								}
								h1, h2 := bloomHashesRunes(rs)
								if ex.maybeNorm(h1, h2) {
									if _, hit := ex.norms[[2]uint64{h1, h2}]; hit {
										lExcl++
										return
									}
								}
								if bf.checkAndAddHashes(h1, h2) {
									lDup++
									return
								}
								lUniq++
								ws.sampleCounter++
								ws.processSentence(rs, (ws.sampleCounter%20) == 0)
								if len(ws.sampleBuf) >= 32<<10 {
									w2vMu.Lock()
									_, err := w2vGz.Write(ws.sampleBuf)
									check(err)
									w2vMu.Unlock()
									ws.sampleBuf = ws.sampleBuf[:0]
								}
							})
						}
						freeCh <- b
					}
					shardSents.Add(lSents)
					shardUniq.Add(lUniq)
					shardDup.Add(lDup)
					shardExcl.Add(lExcl)
					if len(ws.sampleBuf) > 0 {
						w2vMu.Lock()
						_, err := w2vGz.Write(ws.sampleBuf)
						check(err)
						w2vMu.Unlock()
						ws.sampleBuf = ws.sampleBuf[:0]
					}
				}(wid)
			}

			stoppedForFlush := false
			for {
				if memSpill.totalBytes.Load() >= memSpillLimit {
					stoppedForFlush = true
					break
				}
				b := <-freeCh
				ok, nDocs := pr.readNextBatch(b, docOffset)
				if !ok {
					freeCh <- b
					eof = true
					break
				}
				docOffset += nDocs
				batchCh <- b
			}
			close(batchCh)
			wg.Wait()

			if stoppedForFlush {
				tSort0 := time.Now()
				var fwg sync.WaitGroup
				for t := 0; t < *threads; t++ {
					fwg.Add(1)
					go func(ws *shardWorkerState) {
						defer fwg.Done()
						ws.flushOutBufsOnly()
					}(wStates[t])
				}
				fwg.Wait()
				runPrefix := filepath.Join(runsDirs[runsIdx], fmt.Sprintf("run_%03d", runSeq))
				runSeq++
				_, _ = memSpill.flushToRunPack(runPrefix, *threads)
				shardRunSortSec += time.Since(tSort0).Seconds()
				shardRunsCount++
			}
		}

		pr.closeAndWait()
		_ = os.Remove(fsItem.localPath)

		ss := shardSents.Load()
		su := shardUniq.Load()
		sd := shardDup.Load()
		se := shardExcl.Load()
		blockShards = append(blockShards, fsItem.name)
		blockTotalSents += ss
		blockDup += sd
		blockExcl += se

		runsDiskGiB := float64(dirTotalSize(runsDirs[runsIdx])) / (1 << 30)
		memSpillGiB := float64(memSpill.totalBytes.Load()) / (1 << 30)
		var memStats runtime.MemStats
		runtime.ReadMemStats(&memStats)
		fmt.Printf("[%d/%d] %s: docs=%d sents=%d uniq=%d dup=%d excl=%d shard=%.1fs (runSort=%.1fs/%d runs, prefetch=%.1fs) runsDisk=%.2fGiB memSpill=%.2fGiB heap=%.2fGiB\n",
			shardIdx, len(todo), fsItem.name, docOffset, ss, su, sd, se,
			time.Since(ts0).Seconds(), shardRunSortSec, shardRunsCount, fsItem.copySec, runsDiskGiB, memSpillGiB, float64(memStats.HeapAlloc)/(1<<30))

		if len(blockShards) >= *compactShards || dirTotalSize(runsDirs[runsIdx]) >= int64(*compactGB)<<30 {
			commitBlock(false)
		}
	}

	commitBlock(true)
	if compRunning {
		compWg.Wait()
		compRunning = false
	}
	if len(pendShards) > 0 {
		if !*skipBloomSave {
			bf.save(localBloomPending)
			check(os.Rename(localBloomPending, localBloomCommitted))
			saveLocalBloomMeta(curBlockID)
		}
		saveCharRunes(ckptCharMap, charMap.snapshotRunes())
		st.DoneShards = append(st.DoneShards, pendShards...)
		st.NextBlockID = curBlockID
		st.TotalSents += pendSents
		st.TotalUnique += pendUniq
		st.TotalDup += pendDup
		st.TotalExcl += pendExcl
		st.TotalTokens += pendTokens
		saveFw2State(statePath, st)
		pendShards = pendShards[:0]
		pendSents, pendUniq, pendDup, pendExcl, pendTokens = 0, 0, 0, 0, 0
		lastSyncedZBloom = false
	}
	if !*skipBloomSave && !lastSyncedZBloom {
		if _, err := os.Stat(localBloomCommitted); err == nil {
			copyFileAtomicWithLog(localBloomCommitted, bloomPath, "bloom.bin (final 8 GiB)")
		}
	}
	if w2vGz != nil {
		_ = w2vGz.Close()
		_ = w2vFile.Close()
	}
	_ = os.Remove(w2vLocalPath)
	for _, rd := range runsDirs {
		_ = os.RemoveAll(rd)
	}
	_ = os.RemoveAll(*prefetchDir)
	fmt.Printf("DONE build-fw2 in %.1fs: done_shards=%d total_sents=%d uniq=%d dup=%d excl=%d tokens=%d\n",
		time.Since(tRun).Seconds(), len(st.DoneShards), st.TotalSents, st.TotalUnique, st.TotalDup, st.TotalExcl, st.TotalTokens)
}
