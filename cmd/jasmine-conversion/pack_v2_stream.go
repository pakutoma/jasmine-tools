package main

// pack_v2_stream.go: 32GB 級環境でも 10GB 規模 (40億エントリ超) の Pack v2 構築を
// スラッシングゼロ (ピーク RAM ~7-8GB) かつ既存インメモリ実装と 100% ビット完全同一で
// 実行するためのストリーミング PEF / Canonical Huffman エンコーダおよび .npy ストリームリーダー。

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math/bits"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
)

func parsePackNpyHeader(hdr string) (string, []int) {
	m := npyDict.FindStringSubmatch(hdr)
	if m == nil {
		panic("bad npy header: " + hdr)
	}
	var shape []int
	for _, s := range strings.Split(m[2], ",") {
		if s = strings.TrimSpace(s); s != "" {
			n, err := strconv.Atoi(s)
			check(err)
			shape = append(shape, n)
		}
	}
	return m[1], shape
}

// ================================================================ 1. .npy ストリームリーダー (OS ページキャッシュ非圧迫)

type npyStream struct {
	f      *os.File
	r      *bufio.Reader
	descr  string
	n      int64
	rem    int64
	elemSz int
}

func openPackNpyStream(path string) *npyStream {
	f, err := os.Open(path)
	check(err)
	r := bufio.NewReaderSize(f, 4<<20)
	var pre [10]byte
	_, err = io.ReadFull(r, pre[:])
	check(err)
	if string(pre[:6]) != "\x93NUMPY" {
		panic("bad npy magic: " + path)
	}
	var hlen int
	if pre[6] == 1 {
		hlen = int(binary.LittleEndian.Uint16(pre[8:10]))
	} else {
		var h4 [4]byte
		copy(h4[:2], pre[8:10])
		_, err = io.ReadFull(r, h4[2:4])
		check(err)
		hlen = int(binary.LittleEndian.Uint32(h4[:]))
	}
	hdr := make([]byte, hlen)
	_, err = io.ReadFull(r, hdr)
	check(err)
	descr, shape := parsePackNpyHeader(string(hdr))
	n := int64(1)
	for _, s := range shape {
		n *= int64(s)
	}
	elemSz := 8
	switch descr {
	case "<u8", "<i8":
		elemSz = 8
	case "<i4", "<u4", "<f4":
		elemSz = 4
	default:
		panic("openPackNpyStream unsupported descr: " + descr + " (" + path + ")")
	}
	return &npyStream{f: f, r: r, descr: descr, n: n, rem: n, elemSz: elemSz}
}

func (s *npyStream) Close() {
	_ = s.f.Close()
}

func (s *npyStream) ReadU64(dst []uint64, rawBuf []byte) int {
	if s.rem <= 0 {
		return 0
	}
	if s.descr != "<u8" {
		panic("ReadU64 on descr=" + s.descr)
	}
	k := len(dst)
	if int64(k) > s.rem {
		k = int(s.rem)
	}
	need := k * 8
	if len(rawBuf) < need {
		rawBuf = make([]byte, need)
	}
	_, err := io.ReadFull(s.r, rawBuf[:need])
	check(err)
	for i := 0; i < k; i++ {
		dst[i] = binary.LittleEndian.Uint64(rawBuf[i*8:])
	}
	s.rem -= int64(k)
	return k
}

func (s *npyStream) ReadI64(dst []int64, rawBuf []byte) int {
	if s.rem <= 0 {
		return 0
	}
	k := len(dst)
	if int64(k) > s.rem {
		k = int(s.rem)
	}
	need := k * s.elemSz
	if len(rawBuf) < need {
		rawBuf = make([]byte, need)
	}
	_, err := io.ReadFull(s.r, rawBuf[:need])
	check(err)
	if s.elemSz == 8 {
		for i := 0; i < k; i++ {
			dst[i] = int64(binary.LittleEndian.Uint64(rawBuf[i*8:]))
		}
	} else {
		for i := 0; i < k; i++ {
			dst[i] = int64(int32(binary.LittleEndian.Uint32(rawBuf[i*4:])))
		}
	}
	s.rem -= int64(k)
	return k
}

func streamMaxCountI64(path string) (int64, int64) {
	s := openPackNpyStream(path)
	defer s.Close()
	const chunk = 1 << 20
	vals := make([]int64, chunk)
	raw := make([]byte, chunk*8)
	var mx int64
	for {
		k := s.ReadI64(vals, raw)
		if k == 0 {
			break
		}
		for i := 0; i < k; i++ {
			if vals[i] > mx {
				mx = vals[i]
			}
		}
	}
	return mx, s.n
}

// ================================================================ 2. ストリーミング PEF エンコーダ (encodePEF と 0-bit 完全一致)

type PEFStreamWriter struct {
	tmpPath string
	tmpF    *os.File
	tmpW    *bufio.Writer

	n       uint64
	hasPrev bool
	prev    uint64

	buf    [pefBlockSize]uint64
	bufLen int
	dBuf   [pefBlockSize]uint64
	blkBuf []byte

	firsts []uint64
	offs   []uint64
	payOff uint64
}

func newPEFStreamWriter(tmpPath string) *PEFStreamWriter {
	check(os.MkdirAll(filepath.Dir(tmpPath), 0o755))
	f, err := os.Create(tmpPath)
	check(err)
	return &PEFStreamWriter{
		tmpPath: tmpPath,
		tmpF:    f,
		tmpW:    bufio.NewWriterSize(f, 4<<20),
		blkBuf:  make([]byte, 0, 2048),
	}
}

func (w *PEFStreamWriter) Add(v uint64) {
	if w.hasPrev && v <= w.prev {
		panic(fmt.Sprintf("PEFStreamWriter: not strictly increasing at %d: %d <= %d", w.n, v, w.prev))
	}
	w.prev = v
	w.hasPrev = true
	w.buf[w.bufLen] = v
	w.bufLen++
	w.n++
	if w.bufLen == pefBlockSize {
		w.flushBlock()
	}
}

func (w *PEFStreamWriter) flushBlock() {
	k := w.bufLen
	if k == 0 {
		return
	}
	w.offs = append(w.offs, w.payOff)
	first := w.buf[0]
	w.firsts = append(w.firsts, first)
	w.bufLen = 0
	if k == 1 {
		return
	}

	w.blkBuf = w.blkBuf[:0]
	m := k - 1
	last := w.buf[k-1]
	span := last - first
	S := span - uint64(m)
	if S == 0 {
		w.blkBuf = append(w.blkBuf, 0xFF)
	} else {
		var l uint
		if S > uint64(m) {
			l = uint(bits.Len64(S/uint64(m)) - 1)
			if l > 56 {
				l = 56
			}
		}
		efLowBytes := (m*int(l) + 7) / 8
		efHighBits := m + int(S>>l) + 1
		efHighBytes := (efHighBits + 7) / 8
		efTotal := efLowBytes + efHighBytes

		bmBytes := int((span + 7) / 8)
		if span <= 2048 && bmBytes < efTotal {
			w.blkBuf = append(w.blkBuf, 0xFE)
			baseOff := len(w.blkBuf)
			w.blkBuf = append(w.blkBuf, make([]byte, bmBytes)...)
			for i := 1; i < k; i++ {
				bit := w.buf[i] - first - 1
				w.blkBuf[baseOff+int(bit>>3)] |= byte(1) << uint(bit&7)
			}
		} else {
			w.blkBuf = append(w.blkBuf, byte(l))
			for i := 1; i < k; i++ {
				w.dBuf[i-1] = (w.buf[i] - first) - uint64(i)
			}
			lowStart := len(w.blkBuf)
			w.blkBuf = append(w.blkBuf, make([]byte, efLowBytes+efHighBytes)...)
			if l > 0 {
				lowMask := (uint64(1) << l) - 1
				for i := 0; i < m; i++ {
					lv := w.dBuf[i] & lowMask
					bp := i * int(l)
					for bit := 0; bit < int(l); bit++ {
						if ((lv >> uint(bit)) & 1) != 0 {
							p := bp + bit
							w.blkBuf[lowStart+(p>>3)] |= byte(1) << uint(p&7)
						}
					}
				}
			}
			highStart := lowStart + efLowBytes
			for i := 0; i < m; i++ {
				hp := int(w.dBuf[i]>>l) + i
				w.blkBuf[highStart+(hp>>3)] |= byte(1) << uint(hp&7)
			}
		}
	}
	_, err := w.tmpW.Write(w.blkBuf)
	check(err)
	w.payOff += uint64(len(w.blkBuf))
}

func (w *PEFStreamWriter) Finish(outPath string) {
	w.flushBlock()
	check(w.tmpW.Flush())
	check(w.tmpF.Close())
	defer os.Remove(w.tmpPath)

	var bf, bo []byte
	var numBlocks uint32
	if w.n == 0 {
		bf = (&EF{}).MarshalBinary()
		bo = (&EF{}).MarshalBinary()
	} else {
		w.offs = append(w.offs, w.payOff)
		numBlocks = uint32(len(w.firsts))
		bf = encodeEF(w.firsts).MarshalBinary()
		bo = encodeEF(w.offs).MarshalBinary()
	}
	w.firsts = nil
	w.offs = nil

	outF, err := os.Create(outPath)
	check(err)
	outW := bufio.NewWriterSize(outF, 4<<20)
	var hdr [32]byte
	binary.LittleEndian.PutUint64(hdr[0:8], w.n)
	binary.LittleEndian.PutUint32(hdr[8:12], numBlocks)
	binary.LittleEndian.PutUint32(hdr[12:16], pefBlockSize)
	binary.LittleEndian.PutUint64(hdr[16:24], uint64(len(bf)))
	binary.LittleEndian.PutUint64(hdr[24:32], uint64(len(bo)))
	_, err = outW.Write(hdr[:])
	check(err)
	_, err = outW.Write(bf)
	check(err)
	_, err = outW.Write(bo)
	check(err)

	inF, err := os.Open(w.tmpPath)
	check(err)
	_, err = io.CopyBuffer(outW, inF, make([]byte, 4<<20))
	check(err)
	check(inF.Close())
	check(outW.Flush())
	check(outF.Close())
}

// ================================================================ 3. ストリーミング Canonical Huffman (encodeHuffCount と 0-bit 完全一致)

type HuffStreamWriter struct {
	tmpPath   string
	tmpF      *os.File
	tmpW      *bufio.Writer
	alphaSize uint32
	maxLen    uint32
	lens      []uint8
	encCode   []uint32

	n       uint64
	blkOff  []uint64
	acc     uint64
	accBits uint
	bitPos  uint64
	inBlock int
}

func newHuffStreamWriter(tmpPath string, freqs []uint64, alphaSize int) *HuffStreamWriter {
	check(os.MkdirAll(filepath.Dir(tmpPath), 0o755))
	lens := buildCanonicalCodeLens(freqs, huffMaxLen)
	hc := &HuffCount{
		AlphaSize: uint32(alphaSize),
		CodeLens:  lens,
	}
	hc.initDecodeTables()
	encCode := make([]uint32, alphaSize)
	for l := 1; l <= int(hc.MaxLen); l++ {
		start := hc.firstIdx[l]
		end := hc.firstIdx[l+1]
		for i := start; i < end; i++ {
			encCode[hc.syms[i]] = hc.firstCode[l] + (i - start)
		}
	}
	f, err := os.Create(tmpPath)
	check(err)
	return &HuffStreamWriter{
		tmpPath:   tmpPath,
		tmpF:      f,
		tmpW:      bufio.NewWriterSize(f, 4<<20),
		alphaSize: uint32(alphaSize),
		maxLen:    hc.MaxLen,
		lens:      lens,
		encCode:   encCode,
	}
}

func (w *HuffStreamWriter) Add(sym uint16) {
	if w.inBlock == 0 {
		w.blkOff = append(w.blkOff, w.bitPos)
	}
	l := uint(w.lens[sym])
	w.acc = (w.acc << l) | uint64(w.encCode[sym])
	w.accBits += l
	w.bitPos += uint64(l)
	for w.accBits >= 8 {
		w.accBits -= 8
		check(w.tmpW.WriteByte(byte(w.acc >> w.accBits)))
	}
	w.inBlock++
	if w.inBlock == huffBlockSize {
		w.inBlock = 0
	}
	w.n++
}

func (w *HuffStreamWriter) Finish(outPath string) {
	w.blkOff = append(w.blkOff, w.bitPos)
	if w.accBits > 0 {
		check(w.tmpW.WriteByte(byte(w.acc << (8 - w.accBits))))
	}
	var pad [8]byte
	_, err := w.tmpW.Write(pad[:])
	check(err)
	check(w.tmpW.Flush())
	check(w.tmpF.Close())
	defer os.Remove(w.tmpPath)

	ob := encodeEF(w.blkOff).MarshalBinary()
	w.blkOff = nil

	outF, err := os.Create(outPath)
	check(err)
	outW := bufio.NewWriterSize(outF, 4<<20)
	var hdr [24]byte
	binary.LittleEndian.PutUint64(hdr[0:8], w.n)
	binary.LittleEndian.PutUint32(hdr[8:12], w.alphaSize)
	binary.LittleEndian.PutUint32(hdr[12:16], w.maxLen)
	binary.LittleEndian.PutUint64(hdr[16:24], uint64(len(ob)))
	_, err = outW.Write(hdr[:])
	check(err)
	_, err = outW.Write(w.lens)
	check(err)
	_, err = outW.Write(ob)
	check(err)

	inF, err := os.Open(w.tmpPath)
	check(err)
	_, err = io.CopyBuffer(outW, inF, make([]byte, 4<<20))
	check(err)
	check(inF.Close())
	check(outW.Flush())
	check(outF.Close())
}

// ================================================================ 4. バケット分割ファイル (10B/件: key64 + code16)

type keyCode10 struct {
	k    uint64
	code uint16
}

type bucketWriters struct {
	dir   string
	paths []string
	files []*os.File
	bufs  []*bufio.Writer
	cnts  []int
	rec10 [10]byte
}

func newBucketWriters(dir, tag string, nBuckets int) *bucketWriters {
	check(os.MkdirAll(dir, 0o755))
	bw := &bucketWriters{
		dir:   dir,
		paths: make([]string, nBuckets),
		files: make([]*os.File, nBuckets),
		bufs:  make([]*bufio.Writer, nBuckets),
		cnts:  make([]int, nBuckets),
	}
	for i := 0; i < nBuckets; i++ {
		p := filepath.Join(dir, fmt.Sprintf("%s_bk_%02d.bin", tag, i))
		f, err := os.Create(p)
		check(err)
		bw.paths[i] = p
		bw.files[i] = f
		bw.bufs[i] = bufio.NewWriterSize(f, 1<<20)
	}
	return bw
}

func (bw *bucketWriters) Add(bk int, k uint64, code uint16) {
	binary.LittleEndian.PutUint64(bw.rec10[0:8], k)
	binary.LittleEndian.PutUint16(bw.rec10[8:10], code)
	_, err := bw.bufs[bk].Write(bw.rec10[:])
	check(err)
	bw.cnts[bk]++
}

func (bw *bucketWriters) CloseAll() {
	for i := range bw.files {
		if bw.bufs[i] != nil {
			check(bw.bufs[i].Flush())
		}
		if bw.files[i] != nil {
			check(bw.files[i].Close())
		}
	}
}

func (bw *bucketWriters) CleanupAll() {
	for _, p := range bw.paths {
		_ = os.Remove(p)
	}
}

func readBucket10(path string, expected int) []keyCode10 {
	if expected == 0 {
		return nil
	}
	f, err := os.Open(path)
	check(err)
	defer f.Close()
	r := bufio.NewReaderSize(f, 4<<20)
	out := make([]keyCode10, expected)
	const chunk = 1 << 18
	raw := make([]byte, chunk*10)
	pos := 0
	for pos < expected {
		k := expected - pos
		if k > chunk {
			k = chunk
		}
		_, err := io.ReadFull(r, raw[:k*10])
		check(err)
		for i := 0; i < k; i++ {
			o := i * 10
			out[pos+i] = keyCode10{
				k:    binary.LittleEndian.Uint64(raw[o : o+8]),
				code: binary.LittleEndian.Uint16(raw[o+8 : o+10]),
			}
		}
		pos += k
	}
	return out
}

// ================================================================ 5. バケット分割版 packWordTreeV2 / packCharsPackV2

func packWordTreeV2Stream(
	biKeysPath, biCntsPath, triKeysPath, triCntsPath string,
	out, tmpDir, prefix string,
	V int, N int64, countMode string, oldToNew []int,
) (int, int, int64, int64, []uint64) {
	const nBuckets = 16
	const chunk = 1 << 20

	// 1. 2-gram をストリーム読込して新 ID へ写像・ソート
	bkS := openPackNpyStream(biKeysPath)
	bcS := openPackNpyStream(biCntsPath)
	nBi := int(bkS.n)
	biList := make([]gramKV, 0, nBi)
	uBuf := make([]uint64, chunk)
	iBuf := make([]int64, chunk)
	rBuf1 := make([]byte, chunk*8)
	rBuf2 := make([]byte, chunk*8)
	for {
		k1 := bkS.ReadU64(uBuf, rBuf1)
		k2 := bcS.ReadI64(iBuf, rBuf2)
		if k1 != k2 {
			panic("bi keys/counts len mismatch")
		}
		if k1 == 0 {
			break
		}
		for i := 0; i < k1; i++ {
			kv := uBuf[i]
			a := uint64(oldToNew[int(kv>>shift)])
			b := uint64(oldToNew[int(kv&idMask)])
			biList = append(biList, gramKV{k: a<<shift | b, c: iBuf[i]})
		}
	}
	bkS.Close()
	bcS.Close()
	sort.Slice(biList, func(i, j int) bool { return biList[i].k < biList[j].k })

	// 2. 3-gram 最大カウント取得 (1パス) -> spec3 確定
	mx3, nTri64 := streamMaxCountI64(triCntsPath)
	nTri := int(nTri64)
	spec3 := makePackSpec(countMode, mx3)

	// 3. 3-gram をストリーム走査: extraBi 収集 + triFreqs 集計 + 先頭語 a で B=16 バケット振り分け
	bos := uint64(V)
	bb := bos<<shift | bos
	extraBi := make([]uint64, 0, nTri/16+64)
	extraBi = append(extraBi, bb)
	biKeyHas := func(k uint64) bool {
		idx := sort.Search(len(biList), func(i int) bool { return biList[i].k >= k })
		return idx < len(biList) && biList[idx].k == k
	}
	triFreqs := make([]uint64, spec3.MaxCode+1)
	bw := newBucketWriters(tmpDir, prefix+"3", nBuckets)
	defer bw.CleanupAll()

	tkS := openPackNpyStream(triKeysPath)
	tcS := openPackNpyStream(triCntsPath)
	u2 := uint64(V + 2)
	mask2 := (uint64(1) << (2 * shift)) - 1
	for {
		k1 := tkS.ReadU64(uBuf, rBuf1)
		k2 := tcS.ReadI64(iBuf, rBuf2)
		if k1 != k2 {
			panic("tri keys/counts len mismatch")
		}
		if k1 == 0 {
			break
		}
		for i := 0; i < k1; i++ {
			kv := uBuf[i]
			a := uint64(oldToNew[int(kv>>(2*shift))])
			b := uint64(oldToNew[int((kv>>shift)&idMask)])
			c := uint64(oldToNew[int(kv&idMask)])
			nk := a<<(2*shift) | b<<shift | c
			pref := nk >> shift
			suff := nk & mask2
			if !biKeyHas(pref) {
				extraBi = append(extraBi, pref)
			}
			if !biKeyHas(suff) {
				extraBi = append(extraBi, suff)
			}
			code := uint16(spec3.encodeInt(iBuf[i]))
			triFreqs[code]++
			bk := int((a * nBuckets) / u2)
			if bk >= nBuckets {
				bk = nBuckets - 1
			}
			bw.Add(bk, nk, code)
		}
	}
	tkS.Close()
	tcS.Close()
	bw.CloseAll()

	sort.Slice(extraBi, func(i, j int) bool { return extraBi[i] < extraBi[j] })
	uniqExtra := extraBi[:0]
	for _, k := range extraBi {
		if len(uniqExtra) == 0 || uniqExtra[len(uniqExtra)-1] != k {
			uniqExtra = append(uniqExtra, k)
		}
	}

	// 4. 完全閉包済み 2-gram を構築し、2-gram ファイル書き出し後 count 配列を解放
	grams2 := make([]gramKV, 0, len(biList)+len(uniqExtra))
	phantoms := make([]uint64, 0, len(uniqExtra))
	i1, i2 := 0, 0
	for i1 < len(biList) || i2 < len(uniqExtra) {
		if i1 < len(biList) && (i2 >= len(uniqExtra) || biList[i1].k < uniqExtra[i2]) {
			g := biList[i1]
			if g.k == bb {
				g.c = N
			}
			grams2 = append(grams2, g)
			i1++
		} else if i1 < len(biList) && biList[i1].k == uniqExtra[i2] {
			g := biList[i1]
			if g.k == bb {
				g.c = N
			}
			grams2 = append(grams2, g)
			i1++
			i2++
		} else {
			k := uniqExtra[i2]
			if k == bb {
				grams2 = append(grams2, gramKV{k: bb, c: N})
			} else {
				grams2 = append(grams2, gramKV{k: k, c: 0})
				phantoms = append(phantoms, k)
			}
			i2++
		}
	}
	biList = nil
	extraBi = nil
	uniqExtra = nil
	runtime.GC()

	var mx2 int64
	for _, g := range grams2 {
		if g.k != bb && g.c > mx2 {
			mx2 = g.c
		}
	}
	spec2 := makePackSpec(countMode, mx2)
	w1Off := make([]uint64, V+3)
	w2Freqs := make([]uint64, spec2.MaxCode+1)
	for _, g := range grams2 {
		a := int(g.k >> shift)
		w1Off[a+1]++
		var code int
		if g.k == bb {
			code = spec2.MaxCode
		} else {
			code = spec2.encodeInt(g.c)
		}
		w2Freqs[code]++
	}
	for i := 1; i < len(w1Off); i++ {
		w1Off[i] += w1Off[i-1]
	}
	writeEF(filepath.Join(out, prefix+"1.off.ef"), w1Off)

	pef2 := newPEFStreamWriter(filepath.Join(tmpDir, prefix+"2.pef.tmp"))
	huff2 := newHuffStreamWriter(filepath.Join(tmpDir, prefix+"2.huff.tmp"), w2Freqs, spec2.MaxCode+1)
	grams2Keys := make([]uint64, len(grams2))
	for i, g := range grams2 {
		a := g.k >> shift
		b := g.k & idMask
		grams2Keys[i] = g.k
		pef2.Add(a*u2 + b)
		if g.k == bb {
			huff2.Add(uint16(spec2.MaxCode))
		} else {
			huff2.Add(uint16(spec2.encodeInt(g.c)))
		}
	}
	grams2 = nil
	runtime.GC()
	pef2.Finish(filepath.Join(out, prefix+"2.id.pef"))
	huff2.Finish(filepath.Join(out, prefix+"2.cnt"))

	// 5. 3-gram をバケット単位でソート・文脈順位付け替え・ストリーミング出力
	findBiPos := func(b, c uint64) uint64 {
		lo := int(w1Off[b])
		hi := int(w1Off[b+1])
		k := b<<shift | c
		rel := sort.Search(hi-lo, func(i int) bool { return grams2Keys[lo+i] >= k })
		if lo+rel >= hi || grams2Keys[lo+rel] != k {
			panic(fmt.Sprintf("packWordTreeV2Stream(%s): missing suffix (%d,%d)", prefix, b, c))
		}
		return uint64(rel)
	}

	nG2 := len(grams2Keys)
	child := make([]uint64, nG2+1)
	w3Base := make([]uint64, nG2+1)
	pef3 := newPEFStreamWriter(filepath.Join(tmpDir, prefix+"3.pef.tmp"))
	huff3 := newHuffStreamWriter(filepath.Join(tmpDir, prefix+"3.huff.tmp"), triFreqs, spec3.MaxCode+1)

	g2Idx := 0
	var pTotal uint64
	var curBase uint64
	for bk := 0; bk < nBuckets; bk++ {
		recs := readBucket10(bw.paths[bk], bw.cnts[bk])
		_ = os.Remove(bw.paths[bk])
		sort.Slice(recs, func(i, j int) bool { return recs[i].k < recs[j].k })

		p := 0
		for g2Idx < nG2 {
			gk := grams2Keys[g2Idx]
			a := gk >> shift
			gbk := int((a * nBuckets) / u2)
			if gbk >= nBuckets {
				gbk = nBuckets - 1
			}
			if gbk != bk {
				break
			}
			child[g2Idx] = pTotal
			w3Base[g2Idx] = curBase
			b := gk & idMask
			startP := p
			var maxRank uint64
			for p < len(recs) && (recs[p].k>>shift) == gk {
				c := recs[p].k & idMask
				rank := findBiPos(b, c)
				pef3.Add(curBase + rank)
				huff3.Add(recs[p].code)
				maxRank = rank
				p++
				pTotal++
			}
			if p > startP {
				curBase += maxRank + 1
			}
			g2Idx++
		}
		if p != len(recs) {
			panic(fmt.Sprintf("packWordTreeV2Stream(%s) bk=%d: 3-grams left over %d != %d", prefix, bk, p, len(recs)))
		}
		recs = nil
		runtime.GC()
	}
	if g2Idx != nG2 {
		panic(fmt.Sprintf("packWordTreeV2Stream(%s): g2 left over %d != %d", prefix, g2Idx, nG2))
	}
	child[nG2] = pTotal
	w3Base[nG2] = curBase
	if int(pTotal) != nTri {
		panic(fmt.Sprintf("packWordTreeV2Stream(%s): total tri %d != %d", prefix, pTotal, nTri))
	}

	grams2Keys = nil
	w1Off = nil
	runtime.GC()

	writeEF(filepath.Join(out, prefix+"2.child.ef"), child)
	child = nil
	writeEF(filepath.Join(out, prefix+"3.base.ef"), w3Base)
	w3Base = nil
	runtime.GC()
	pef3.Finish(filepath.Join(out, prefix+"3.id.pef"))
	huff3.Finish(filepath.Join(out, prefix+"3.cnt"))
	return nG2, nTri, mx2, mx3, phantoms
}

func packCharsPackV2Stream(in, crDir, out, tmpDir, countMode string) ([4]int, int64, []uint64, []uint64) {
	const nBuckets = 16
	const chunk = 1 << 20

	cm := loadCharIDMapper(filepath.Join(in, "chars_map.bin"))
	allRunes := cm.snapshotRunes()
	oldM := len(allRunes)

	kPath := filepath.Join(crDir, "char_rev_keys.npy")
	cPath := filepath.Join(crDir, "char_rev_counts.npy")

	// Pass 1: 1-gram 頻度と 2..4-gram max_count 集計 (ストリーム)
	oldC1 := make([]uint64, oldM)
	var mx24 int64
	var lvCnt [5]int
	uBuf := make([]uint64, chunk)
	iBuf := make([]int64, chunk)
	rBuf1 := make([]byte, chunk*8)
	rBuf2 := make([]byte, chunk*8)

	ks := openPackNpyStream(kPath)
	cs := openPackNpyStream(cPath)
	for {
		k1 := ks.ReadU64(uBuf, rBuf1)
		k2 := cs.ReadI64(iBuf, rBuf2)
		if k1 != k2 {
			panic("char keys/counts len mismatch")
		}
		if k1 == 0 {
			break
		}
		for i := 0; i < k1; i++ {
			k := uBuf[i]
			n := charRevOrder(k)
			lvCnt[n]++
			if n == 1 {
				oldC1[(k>>48)&0xFFFF] = uint64(iBuf[i])
			} else if iBuf[i] > mx24 {
				mx24 = iBuf[i]
			}
		}
	}
	ks.Close()
	cs.Close()

	spec := makePackSpec(countMode, mx24)

	validOld := make([]int, 0, oldM)
	for oid := 0; oid < oldM; oid++ {
		if oid == 0 && allRunes[0] == 0 && oldC1[0] == 0 {
			continue
		}
		validOld = append(validOld, oid)
	}
	sort.Slice(validOld, func(i, j int) bool {
		a, b := validOld[i], validOld[j]
		if oldC1[a] != oldC1[b] {
			return oldC1[a] > oldC1[b]
		}
		return allRunes[a] < allRunes[b]
	})
	M := len(validOld)
	if M >= 1<<charBits {
		panic(fmt.Sprintf("too many chars: %d >= 1<<%d", M, charBits))
	}
	old2new := make([]int, oldM)
	for i := range old2new {
		old2new[i] = -1
	}
	newRunes := make([]uint32, M)
	newC1 := make([]uint64, M)
	for nid, oid := range validOld {
		old2new[oid] = nid
		newRunes[nid] = uint32(allRunes[oid])
		newC1[nid] = oldC1[oid]
	}
	writeRaw(filepath.Join(out, "chars.bin"), newRunes)
	writeRaw(filepath.Join(out, "c1.cnt"), newC1)

	// Pass 2: c2/c3 はインメモリ、c4 は先頭文字 a で B=16 バケット振り分け + c4Freqs 集計
	lv2 := make([]gramKV, 0, lvCnt[2])
	lv3 := make([]gramKV, 0, lvCnt[3])
	c4Freqs := make([]uint64, spec.MaxCode+1)
	bw4 := newBucketWriters(tmpDir, "c4", nBuckets)
	defer bw4.CleanupAll()
	MU := uint64(M)

	ks = openPackNpyStream(kPath)
	cs = openPackNpyStream(cPath)
	for {
		k1 := ks.ReadU64(uBuf, rBuf1)
		k2 := cs.ReadI64(iBuf, rBuf2)
		if k1 != k2 {
			panic("char keys/counts len mismatch")
		}
		if k1 == 0 {
			break
		}
		for i := 0; i < k1; i++ {
			k := uBuf[i]
			n := charRevOrder(k)
			if n < 2 {
				continue
			}
			var nk uint64
			for p := 0; p < n; p++ {
				oid := int((k >> uint(48-16*p)) & 0xFFFF)
				nid := old2new[oid]
				if nid < 0 {
					panic(fmt.Sprintf("packCharsPackV2Stream: unmapped old char id %d", oid))
				}
				nk |= uint64(nid) << uint(48-16*p)
			}
			if n == 2 {
				lv2 = append(lv2, gramKV{k: nk, c: iBuf[i]})
			} else if n == 3 {
				lv3 = append(lv3, gramKV{k: nk, c: iBuf[i]})
			} else {
				code := uint16(spec.encodeInt(iBuf[i]))
				c4Freqs[code]++
				a := nk >> 48
				bk := int((a * nBuckets) / MU)
				if bk >= nBuckets {
					bk = nBuckets - 1
				}
				bw4.Add(bk, nk, code)
			}
		}
	}
	ks.Close()
	cs.Close()
	bw4.CloseAll()

	sort.Slice(lv2, func(i, j int) bool { return lv2[i].k < lv2[j].k })
	sort.Slice(lv3, func(i, j int) bool { return lv3[i].k < lv3[j].k })

	// c4 -> c3 閉包 (各 c4 バケットファイルを 1 パス走査して extraC3 収集)
	mask3 := uint64(0xFFFFFFFFFFFF) << 16
	lv3Has := func(k uint64) bool {
		idx := sort.Search(len(lv3), func(i int) bool { return lv3[i].k >= k })
		return idx < len(lv3) && lv3[idx].k == k
	}
	extra3 := make([]uint64, 0, lvCnt[4]/32+64)
	for bk := 0; bk < nBuckets; bk++ {
		if bw4.cnts[bk] == 0 {
			continue
		}
		f, err := os.Open(bw4.paths[bk])
		check(err)
		r := bufio.NewReaderSize(f, 4<<20)
		const cChunk = 1 << 18
		rb := make([]byte, cChunk*10)
		rem := bw4.cnts[bk]
		for rem > 0 {
			take := rem
			if take > cChunk {
				take = cChunk
			}
			_, err := io.ReadFull(r, rb[:take*10])
			check(err)
			for i := 0; i < take; i++ {
				ck := binary.LittleEndian.Uint64(rb[i*10 : i*10+8])
				pref := ck & mask3
				suff := (ck << 16) & mask3
				if !lv3Has(pref) {
					extra3 = append(extra3, pref)
				}
				if !lv3Has(suff) {
					extra3 = append(extra3, suff)
				}
			}
			rem -= take
		}
		check(f.Close())
	}

	var c3Phantoms []uint64
	if len(extra3) > 0 {
		sort.Slice(extra3, func(i, j int) bool { return extra3[i] < extra3[j] })
		uniq := extra3[:0]
		for _, k := range extra3 {
			if len(uniq) == 0 || uniq[len(uniq)-1] != k {
				uniq = append(uniq, k)
			}
		}
		merged := make([]gramKV, 0, len(lv3)+len(uniq))
		i1, i2 := 0, 0
		for i1 < len(lv3) || i2 < len(uniq) {
			if i1 < len(lv3) && (i2 >= len(uniq) || lv3[i1].k < uniq[i2]) {
				merged = append(merged, lv3[i1])
				i1++
			} else if i1 < len(lv3) && lv3[i1].k == uniq[i2] {
				merged = append(merged, lv3[i1])
				i1++
				i2++
			} else {
				merged = append(merged, gramKV{k: uniq[i2], c: 0})
				i2++
			}
		}
		lv3 = merged
		c3Phantoms = uniq
		extra3 = nil
		runtime.GC()
	}

	// c3 -> c2 閉包
	mask2 := uint64(0xFFFFFFFF) << 32
	lv2Has := func(k uint64) bool {
		idx := sort.Search(len(lv2), func(i int) bool { return lv2[i].k >= k })
		return idx < len(lv2) && lv2[idx].k == k
	}
	extra2 := make([]uint64, 0, len(lv3)/32+64)
	for _, g3 := range lv3 {
		pref := g3.k & mask2
		suff := (g3.k << 16) & mask2
		if !lv2Has(pref) {
			extra2 = append(extra2, pref)
		}
		if !lv2Has(suff) {
			extra2 = append(extra2, suff)
		}
	}
	var c2Phantoms []uint64
	if len(extra2) > 0 {
		sort.Slice(extra2, func(i, j int) bool { return extra2[i] < extra2[j] })
		uniq := extra2[:0]
		for _, k := range extra2 {
			if len(uniq) == 0 || uniq[len(uniq)-1] != k {
				uniq = append(uniq, k)
			}
		}
		merged := make([]gramKV, 0, len(lv2)+len(uniq))
		i1, i2 := 0, 0
		for i1 < len(lv2) || i2 < len(uniq) {
			if i1 < len(lv2) && (i2 >= len(uniq) || lv2[i1].k < uniq[i2]) {
				merged = append(merged, lv2[i1])
				i1++
			} else if i1 < len(lv2) && lv2[i1].k == uniq[i2] {
				merged = append(merged, lv2[i1])
				i1++
				i2++
			} else {
				merged = append(merged, gramKV{k: uniq[i2], c: 0})
				i2++
			}
		}
		lv2 = merged
		c2Phantoms = uniq
		extra2 = nil
		runtime.GC()
	}

	// c2 書き出し & keys のみ保持
	nC2 := len(lv2)
	c1Child := make([]uint64, M+1)
	c2Vals := make([]uint64, len(lv2))
	c2Codes := make([]uint16, len(lv2))
	c2Keys := make([]uint64, len(lv2))
	for i, g := range lv2 {
		a := int(g.k >> 48)
		b := (g.k >> 32) & 0xFFFF
		c1Child[a+1]++
		c2Vals[i] = uint64(a)*MU + b
		c2Codes[i] = uint16(spec.encodeInt(g.c))
		c2Keys[i] = g.k
	}
	lv2 = nil
	for i := 1; i < len(c1Child); i++ {
		c1Child[i] += c1Child[i-1]
	}
	writeEF(filepath.Join(out, "c1.child.ef"), c1Child)
	writePEF(filepath.Join(out, "c2.id.pef"), c2Vals)
	writeHuffCount(filepath.Join(out, "c2.cnt"), c2Codes, spec.MaxCode+1)
	c2Vals = nil
	c2Codes = nil
	runtime.GC()

	findC2Rel := func(b, c uint64) uint64 {
		lo := int(c1Child[b])
		hi := int(c1Child[b+1])
		k := b<<48 | c<<32
		rel := sort.Search(hi-lo, func(i int) bool { return c2Keys[lo+i] >= k })
		if lo+rel >= hi || c2Keys[lo+rel] != k {
			panic(fmt.Sprintf("packCharsPackV2Stream: missing c2 suffix (%d,%d)", b, c))
		}
		return uint64(rel)
	}

	// c3 書き出し & keys のみ保持
	c2Child := make([]uint64, len(c2Keys)+1)
	c3Base := make([]uint64, len(c2Keys)+1)
	c3Freqs := make([]uint64, spec.MaxCode+1)
	for _, g3 := range lv3 {
		c3Freqs[spec.encodeInt(g3.c)]++
	}
	pef3 := newPEFStreamWriter(filepath.Join(tmpDir, "c3.pef.tmp"))
	huff3 := newHuffStreamWriter(filepath.Join(tmpDir, "c3.huff.tmp"), c3Freqs, spec.MaxCode+1)
	c3Keys := make([]uint64, len(lv3))
	p := 0
	var curBase uint64
	for i, gk2 := range c2Keys {
		c2Child[i] = uint64(p)
		c3Base[i] = curBase
		b := (gk2 >> 32) & 0xFFFF
		startP := p
		var maxRank uint64
		for p < len(lv3) && (lv3[p].k&mask2) == gk2 {
			c := (lv3[p].k >> 16) & 0xFFFF
			rank := findC2Rel(b, c)
			pef3.Add(curBase + rank)
			huff3.Add(uint16(spec.encodeInt(lv3[p].c)))
			c3Keys[p] = lv3[p].k
			maxRank = rank
			p++
		}
		if p > startP {
			curBase += maxRank + 1
		}
	}
	c2Child[len(c2Keys)] = uint64(p)
	c3Base[len(c2Keys)] = curBase
	if p != len(lv3) {
		panic(fmt.Sprintf("packCharsPackV2Stream: c3 left over %d != %d", p, len(lv3)))
	}
	lv3 = nil
	runtime.GC()
	writeEF(filepath.Join(out, "c2.child.ef"), c2Child)
	writeEF(filepath.Join(out, "c3.base.ef"), c3Base)
	c3Base = nil
	pef3.Finish(filepath.Join(out, "c3.id.pef"))
	huff3.Finish(filepath.Join(out, "c3.cnt"))
	runtime.GC()

	findC3Rel := func(b, c, d uint64) uint64 {
		lo2 := int(c1Child[b])
		hi2 := int(c1Child[b+1])
		k2 := b<<48 | c<<32
		rel2 := sort.Search(hi2-lo2, func(i int) bool { return c2Keys[lo2+i] >= k2 })
		if lo2+rel2 >= hi2 || c2Keys[lo2+rel2] != k2 {
			panic(fmt.Sprintf("packCharsPackV2Stream: missing c2 for c3 suffix (%d,%d)", b, c))
		}
		p2 := lo2 + rel2
		lo3 := int(c2Child[p2])
		hi3 := int(c2Child[p2+1])
		k3 := b<<48 | c<<32 | d<<16
		rel3 := sort.Search(hi3-lo3, func(i int) bool { return c3Keys[lo3+i] >= k3 })
		if lo3+rel3 >= hi3 || c3Keys[lo3+rel3] != k3 {
			panic(fmt.Sprintf("packCharsPackV2Stream: missing c3 suffix (%d,%d,%d)", b, c, d))
		}
		return uint64(rel3)
	}

	// c4 バケット単位ソート & ストリーミング出力
	nC3 := len(c3Keys)
	c3Child := make([]uint64, nC3+1)
	c4Base := make([]uint64, nC3+1)
	pef4 := newPEFStreamWriter(filepath.Join(tmpDir, "c4.pef.tmp"))
	huff4 := newHuffStreamWriter(filepath.Join(tmpDir, "c4.huff.tmp"), c4Freqs, spec.MaxCode+1)

	g3Idx := 0
	var pTotal uint64
	curBase = 0
	for bk := 0; bk < nBuckets; bk++ {
		recs := readBucket10(bw4.paths[bk], bw4.cnts[bk])
		_ = os.Remove(bw4.paths[bk])
		sort.Slice(recs, func(i, j int) bool { return recs[i].k < recs[j].k })

		p4 := 0
		for g3Idx < nC3 {
			gk3 := c3Keys[g3Idx]
			a := gk3 >> 48
			gbk := int((a * nBuckets) / MU)
			if gbk >= nBuckets {
				gbk = nBuckets - 1
			}
			if gbk != bk {
				break
			}
			c3Child[g3Idx] = pTotal
			c4Base[g3Idx] = curBase
			b := (gk3 >> 32) & 0xFFFF
			c := (gk3 >> 16) & 0xFFFF
			startP := p4
			var maxRank uint64
			for p4 < len(recs) && (recs[p4].k&mask3) == gk3 {
				d := recs[p4].k & 0xFFFF
				rank := findC3Rel(b, c, d)
				pef4.Add(curBase + rank)
				huff4.Add(recs[p4].code)
				maxRank = rank
				p4++
				pTotal++
			}
			if p4 > startP {
				curBase += maxRank + 1
			}
			g3Idx++
		}
		if p4 != len(recs) {
			panic(fmt.Sprintf("packCharsPackV2Stream bk=%d: c4 left over %d != %d", bk, p4, len(recs)))
		}
		recs = nil
		runtime.GC()
	}
	if g3Idx != nC3 {
		panic(fmt.Sprintf("packCharsPackV2Stream: c3 left over %d != %d", g3Idx, nC3))
	}
	c3Child[nC3] = pTotal
	c4Base[nC3] = curBase
	if int(pTotal) != lvCnt[4] {
		panic(fmt.Sprintf("packCharsPackV2Stream: c4 total %d != %d", pTotal, lvCnt[4]))
	}

	c2Keys = nil
	c3Keys = nil
	c1Child = nil
	c2Child = nil
	runtime.GC()

	writeEF(filepath.Join(out, "c3.child.ef"), c3Child)
	c3Child = nil
	writeEF(filepath.Join(out, "c4.base.ef"), c4Base)
	c4Base = nil
	runtime.GC()
	pef4.Finish(filepath.Join(out, "c4.id.pef"))
	huff4.Finish(filepath.Join(out, "c4.cnt"))
	return [4]int{M, nC2, nC3, lvCnt[4]}, mx24, c2Phantoms, c3Phantoms
}

// ================================================================ 6. メモリ 0B の .npy 二分探索 (ReadAt)

type npyDiskSearcher struct {
	kf      *os.File
	cf      *os.File
	kOff    int64
	cOff    int64
	cElemSz int64
	n       int64
}

func openNpyDiskSearcher(keyPath, cntPath string) *npyDiskSearcher {
	parseHeader := func(p string) (*os.File, int64, string, int64) {
		f, err := os.Open(p)
		check(err)
		var pre [10]byte
		_, err = io.ReadFull(f, pre[:])
		check(err)
		if string(pre[:6]) != "\x93NUMPY" {
			panic("bad npy magic: " + p)
		}
		var hlen int64
		var dataOff int64
		if pre[6] == 1 {
			hlen = int64(binary.LittleEndian.Uint16(pre[8:10]))
			dataOff = 10 + hlen
		} else {
			var h4 [4]byte
			copy(h4[:2], pre[8:10])
			_, err = io.ReadFull(f, h4[2:4])
			check(err)
			hlen = int64(binary.LittleEndian.Uint32(h4[:]))
			dataOff = 12 + hlen
		}
		hdr := make([]byte, hlen)
		_, err = io.ReadFull(f, hdr)
		check(err)
		descr, shape := parsePackNpyHeader(string(hdr))
		n := int64(1)
		for _, s := range shape {
			n *= int64(s)
		}
		return f, dataOff, descr, n
	}
	kf, kOff, kDescr, n := parseHeader(keyPath)
	if kDescr != "<u8" {
		panic("npyDiskSearcher key descr=" + kDescr)
	}
	cf, cOff, cDescr, nc := parseHeader(cntPath)
	if nc != n {
		panic("npyDiskSearcher len mismatch")
	}
	cElemSz := int64(8)
	if cDescr == "<i4" {
		cElemSz = 4
	} else if cDescr != "<i8" {
		panic("npyDiskSearcher cnt descr=" + cDescr)
	}
	return &npyDiskSearcher{kf: kf, cf: cf, kOff: kOff, cOff: cOff, cElemSz: cElemSz, n: n}
}

func (s *npyDiskSearcher) Close() {
	_ = s.kf.Close()
	_ = s.cf.Close()
}

func (s *npyDiskSearcher) KeyAt(i int64) uint64 {
	var b [8]byte
	_, err := s.kf.ReadAt(b[:], s.kOff+i*8)
	check(err)
	return binary.LittleEndian.Uint64(b[:])
}

func (s *npyDiskSearcher) CntAt(i int64) int64 {
	var b [8]byte
	_, err := s.cf.ReadAt(b[:s.cElemSz], s.cOff+i*s.cElemSz)
	check(err)
	if s.cElemSz == 8 {
		return int64(binary.LittleEndian.Uint64(b[:8]))
	}
	return int64(int32(binary.LittleEndian.Uint32(b[:4])))
}

func (s *npyDiskSearcher) Lookup(k uint64) (int64, bool) {
	lo, hi := int64(0), s.n
	for lo < hi {
		mid := int64(uint64(lo+hi) >> 1)
		if s.KeyAt(mid) < k {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	if lo < s.n && s.KeyAt(lo) == k {
		return s.CntAt(lo), true
	}
	return 0, false
}
