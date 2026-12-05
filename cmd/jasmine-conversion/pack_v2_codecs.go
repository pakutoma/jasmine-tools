package main

// pack_v2_codecs.go: Pack v2 (tongrams 型) の基本コーデック実装。
// - EF (Elias-Fano, select1 256 間隔)
// - PEF (Partitioned Elias-Fano, block=128, Full / Bitmap / Local EF 3 モード)
// - HuffCount (block=64 Canonical Huffman, maxLen<=24, 10-bit 直接 LUT)
// - VocabV2 (文字頻度順 1〜2B DenseByte + 16 語 Front-Coding + 21-bit 置換表)
// - UniV2 (2 セグメント降順 RLE + EF)
// - BlockDeltaU64 (df = uni - delta, block=64) / BlockSparseU64 (cwn1, block=64)
//
// Third-party algorithmic references (independent Go implementation):
//   - tongrams (https://github.com/jermp/tongrams, Apache-2.0)
//   - G. E. Pibiri and R. Venturini, "Efficient Data Structures for Massive N-Gram Datasets"
//     (SIGIR 2017 / ACM TOIS 2019)
//   - G. Ottaviano and R. Venturini, "Partitioned Elias-Fano Indexes" (SIGIR 2014)

import (
	"container/heap"
	"encoding/binary"
	"fmt"
	"math/bits"
	"os"
	"sort"
	"unicode/utf16"
)

// ================================================================ 1. Elias-Fano (EF)

type EF struct {
	N       uint64
	U       uint64
	L       uint
	IsSel64 bool
	SelLen  uint32
	Sel32   []uint32
	Sel64   []uint64
	Low     []uint64
	High    []uint64
}

func encodeEF(vals []uint64) *EF {
	n := uint64(len(vals))
	if n == 0 {
		return &EF{}
	}
	for i := 1; i < len(vals); i++ {
		if vals[i] < vals[i-1] {
			panic(fmt.Sprintf("encodeEF: non-monotonic at %d: %d < %d", i, vals[i], vals[i-1]))
		}
	}
	u := vals[len(vals)-1]
	var l uint
	if u > n {
		l = uint(bits.Len64(u/n) - 1)
		if l > 56 {
			l = 56
		}
	}
	lowMask := (uint64(1) << l) - 1
	lowBits := n * uint64(l)
	lowWords := (lowBits + 63) / 64
	low := make([]uint64, lowWords+1) // +1 安全パディング

	highBits := n + (u >> l) + 1
	highWords := (highBits + 63) / 64
	high := make([]uint64, highWords+1)

	selLen := uint32((n + 255) / 256)
	isSel64 := highBits >= (uint64(1) << 32)
	var sel32 []uint32
	var sel64 []uint64
	if isSel64 {
		sel64 = make([]uint64, selLen)
	} else {
		sel32 = make([]uint32, selLen)
	}

	for i, v := range vals {
		iu := uint64(i)
		if l > 0 {
			bp := iu * uint64(l)
			w := bp >> 6
			off := uint(bp & 63)
			lv := v & lowMask
			low[w] |= lv << off
			if off+l > 64 {
				low[w+1] |= lv >> (64 - off)
			}
		}
		hp := (v >> l) + iu
		high[hp>>6] |= uint64(1) << uint(hp&63)
		if (iu & 255) == 0 {
			if isSel64 {
				sel64[iu>>8] = hp
			} else {
				sel32[iu>>8] = uint32(hp)
			}
		}
	}
	return &EF{
		N:       n,
		U:       u,
		L:       l,
		IsSel64: isSel64,
		SelLen:  selLen,
		Sel32:   sel32,
		Sel64:   sel64,
		Low:     low,
		High:    high,
	}
}

func (ef *EF) MarshalBinary() []byte {
	selBytes := int(ef.SelLen) * 4
	if ef.IsSel64 {
		selBytes = int(ef.SelLen) * 8
	}
	lowBytes := len(ef.Low) * 8
	highBytes := len(ef.High) * 8
	buf := make([]byte, 32+selBytes+lowBytes+highBytes)
	binary.LittleEndian.PutUint64(buf[0:8], ef.N)
	binary.LittleEndian.PutUint64(buf[8:16], ef.U)
	lf := uint32(ef.L)
	if ef.IsSel64 {
		lf |= 0x100
	}
	binary.LittleEndian.PutUint32(buf[16:20], lf)
	binary.LittleEndian.PutUint32(buf[20:24], ef.SelLen)
	binary.LittleEndian.PutUint32(buf[24:28], uint32(len(ef.Low)))
	binary.LittleEndian.PutUint32(buf[28:32], uint32(len(ef.High)))
	o := 32
	if ef.IsSel64 {
		for _, v := range ef.Sel64 {
			binary.LittleEndian.PutUint64(buf[o:o+8], v)
			o += 8
		}
	} else {
		for _, v := range ef.Sel32 {
			binary.LittleEndian.PutUint32(buf[o:o+4], v)
			o += 4
		}
	}
	for _, v := range ef.Low {
		binary.LittleEndian.PutUint64(buf[o:o+8], v)
		o += 8
	}
	for _, v := range ef.High {
		binary.LittleEndian.PutUint64(buf[o:o+8], v)
		o += 8
	}
	return buf
}

func decodeEF(buf []byte) *EF {
	n := binary.LittleEndian.Uint64(buf[0:8])
	u := binary.LittleEndian.Uint64(buf[8:16])
	lf := binary.LittleEndian.Uint32(buf[16:20])
	l := uint(lf & 0xFF)
	isSel64 := (lf & 0x100) != 0
	selLen := binary.LittleEndian.Uint32(buf[20:24])
	lowLen := binary.LittleEndian.Uint32(buf[24:28])
	highLen := binary.LittleEndian.Uint32(buf[28:32])
	o := 32
	var sel32 []uint32
	var sel64 []uint64
	if isSel64 {
		sel64 = make([]uint64, selLen)
		for i := range sel64 {
			sel64[i] = binary.LittleEndian.Uint64(buf[o : o+8])
			o += 8
		}
	} else {
		sel32 = make([]uint32, selLen)
		for i := range sel32 {
			sel32[i] = binary.LittleEndian.Uint32(buf[o : o+4])
			o += 4
		}
	}
	low := make([]uint64, lowLen)
	for i := range low {
		low[i] = binary.LittleEndian.Uint64(buf[o : o+8])
		o += 8
	}
	high := make([]uint64, highLen)
	for i := range high {
		high[i] = binary.LittleEndian.Uint64(buf[o : o+8])
		o += 8
	}
	return &EF{
		N:       n,
		U:       u,
		L:       l,
		IsSel64: isSel64,
		SelLen:  selLen,
		Sel32:   sel32,
		Sel64:   sel64,
		Low:     low,
		High:    high,
	}
}

func writeEF(path string, vals []uint64) int64 {
	b := encodeEF(vals).MarshalBinary()
	check(os.WriteFile(path, b, 0o644))
	return int64(len(b))
}

func readEF(path string) *EF {
	b, err := os.ReadFile(path)
	check(err)
	return decodeEF(b)
}

func select1InWord(w uint64, k int) uint64 {
	for k > 0 {
		w &= w - 1
		k--
	}
	return uint64(bits.TrailingZeros64(w))
}

func (ef *EF) lowAt(i uint64) uint64 {
	if ef.L == 0 {
		return 0
	}
	bp := i * uint64(ef.L)
	w := bp >> 6
	off := uint(bp & 63)
	v := ef.Low[w] >> off
	if off+ef.L > 64 {
		v |= ef.Low[w+1] << (64 - off)
	}
	return v & ((uint64(1) << ef.L) - 1)
}

func (ef *EF) select1Pos(i uint64) uint64 {
	var pos uint64
	if ef.IsSel64 {
		pos = ef.Sel64[i>>8]
	} else {
		pos = uint64(ef.Sel32[i>>8])
	}
	rem := int(i & 255)
	if rem == 0 {
		return pos
	}
	wi := pos >> 6
	bit := uint(pos & 63)
	w := ef.High[wi] & (^uint64(0) << bit)
	// pos 自体の 1 ビットを除く
	w &= w - 1
	for {
		c := bits.OnesCount64(w)
		if rem <= c {
			return (wi << 6) + select1InWord(w, rem-1)
		}
		rem -= c
		wi++
		w = ef.High[wi]
	}
}

func (ef *EF) Get(i uint64) uint64 {
	p1 := ef.select1Pos(i)
	return ((p1 - i) << ef.L) | ef.lowAt(i)
}

func (ef *EF) GetPair(i uint64) (uint64, uint64) {
	p1 := ef.select1Pos(i)
	v1 := ((p1 - i) << ef.L) | ef.lowAt(i)
	// 次の 1 ビットを探す
	wi := p1 >> 6
	bit := uint(p1 & 63)
	var w uint64
	if bit < 63 {
		w = ef.High[wi] & (^uint64(0) << (bit + 1))
	}
	for w == 0 {
		wi++
		w = ef.High[wi]
	}
	p2 := (wi << 6) + uint64(bits.TrailingZeros64(w))
	v2 := ((p2 - (i + 1)) << ef.L) | ef.lowAt(i+1)
	return v1, v2
}

// ================================================================ 2. Partitioned Elias-Fano (PEF, B=128)

const pefBlockSize = 128

type PEF struct {
	N          uint64
	NumBlocks  uint32
	BlockFirst *EF
	BlockOff   *EF
	Payload    []byte
}

func encodePEF(vals []uint64) *PEF {
	n := uint64(len(vals))
	if n == 0 {
		return &PEF{BlockFirst: &EF{}, BlockOff: &EF{}}
	}
	for i := 1; i < len(vals); i++ {
		if vals[i] <= vals[i-1] {
			panic(fmt.Sprintf("encodePEF: not strictly increasing at %d: %d <= %d", i, vals[i], vals[i-1]))
		}
	}
	numBlocks := uint32((n + pefBlockSize - 1) / pefBlockSize)
	firsts := make([]uint64, numBlocks)
	offs := make([]uint64, numBlocks+1)
	payload := make([]byte, 0, len(vals)*2)

	var dBuf [pefBlockSize]uint64
	for b := uint32(0); b < numBlocks; b++ {
		offs[b] = uint64(len(payload))
		s := uint64(b) * pefBlockSize
		e := s + pefBlockSize
		if e > n {
			e = n
		}
		k := int(e - s)
		first := vals[s]
		firsts[b] = first
		if k == 1 {
			continue
		}
		m := k - 1
		last := vals[e-1]
		span := last - first // >= m
		S := span - uint64(m)
		if S == 0 {
			// Mode 0: Full 連続ブロック
			payload = append(payload, 0xFF)
			continue
		}
		// Mode 2 (Local EF) サイズ計算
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

		// Mode 1 (Dense Bitmap) サイズ計算
		bmBytes := int((span + 7) / 8)
		if span <= 2048 && bmBytes < efTotal {
			payload = append(payload, 0xFE)
			baseOff := len(payload)
			payload = append(payload, make([]byte, bmBytes)...)
			for i := 1; i < k; i++ {
				bit := vals[s+uint64(i)] - first - 1
				payload[baseOff+int(bit>>3)] |= byte(1) << uint(bit&7)
			}
			continue
		}

		// Mode 2: Local EF
		payload = append(payload, byte(l))
		for i := 1; i < k; i++ {
			dBuf[i-1] = (vals[s+uint64(i)] - first) - uint64(i)
		}
		lowStart := len(payload)
		payload = append(payload, make([]byte, efLowBytes+efHighBytes)...)
		if l > 0 {
			lowMask := (uint64(1) << l) - 1
			for i := 0; i < m; i++ {
				lv := dBuf[i] & lowMask
				bp := i * int(l)
				for bit := 0; bit < int(l); bit++ {
					if ((lv >> uint(bit)) & 1) != 0 {
						p := bp + bit
						payload[lowStart+(p>>3)] |= byte(1) << uint(p&7)
					}
				}
			}
		}
		highStart := lowStart + efLowBytes
		for i := 0; i < m; i++ {
			hp := int(dBuf[i]>>l) + i
			payload[highStart+(hp>>3)] |= byte(1) << uint(hp&7)
		}
	}
	offs[numBlocks] = uint64(len(payload))
	return &PEF{
		N:          n,
		NumBlocks:  numBlocks,
		BlockFirst: encodeEF(firsts),
		BlockOff:   encodeEF(offs),
		Payload:    payload,
	}
}

func (p *PEF) MarshalBinary() []byte {
	fb := p.BlockFirst.MarshalBinary()
	ob := p.BlockOff.MarshalBinary()
	buf := make([]byte, 32+len(fb)+len(ob)+len(p.Payload))
	binary.LittleEndian.PutUint64(buf[0:8], p.N)
	binary.LittleEndian.PutUint32(buf[8:12], p.NumBlocks)
	binary.LittleEndian.PutUint32(buf[12:16], pefBlockSize)
	binary.LittleEndian.PutUint64(buf[16:24], uint64(len(fb)))
	binary.LittleEndian.PutUint64(buf[24:32], uint64(len(ob)))
	o := 32
	copy(buf[o:], fb)
	o += len(fb)
	copy(buf[o:], ob)
	o += len(ob)
	copy(buf[o:], p.Payload)
	return buf
}

func decodePEF(buf []byte) *PEF {
	n := binary.LittleEndian.Uint64(buf[0:8])
	numBlocks := binary.LittleEndian.Uint32(buf[8:12])
	firstLen := binary.LittleEndian.Uint64(buf[16:24])
	offLen := binary.LittleEndian.Uint64(buf[24:32])
	o := uint64(32)
	bf := decodeEF(buf[o : o+firstLen])
	o += firstLen
	bo := decodeEF(buf[o : o+offLen])
	o += offLen
	pay := buf[o:]
	return &PEF{
		N:          n,
		NumBlocks:  numBlocks,
		BlockFirst: bf,
		BlockOff:   bo,
		Payload:    pay,
	}
}

func writePEF(path string, vals []uint64) int64 {
	b := encodePEF(vals).MarshalBinary()
	check(os.WriteFile(path, b, 0o644))
	return int64(len(b))
}

func readPEF(path string) *PEF {
	b, err := os.ReadFile(path)
	check(err)
	return decodePEF(b)
}

func (p *PEF) localEFGet(pay []byte, l uint, m int, idx int) uint64 {
	lowBytes := (m*int(l) + 7) / 8
	var lv uint64
	if l > 0 {
		bp := idx * int(l)
		for bit := 0; bit < int(l); bit++ {
			pos := bp + bit
			if (pay[pos>>3]>>uint(pos&7))&1 != 0 {
				lv |= uint64(1) << uint(bit)
			}
		}
	}
	high := pay[lowBytes:]
	rem := idx
	bi := 0
	for {
		b := high[bi]
		c := bits.OnesCount8(b)
		if rem < c {
			for rem > 0 {
				b &= b - 1
				rem--
			}
			hp := (bi << 3) + bits.TrailingZeros8(b)
			return (uint64(hp-idx) << l) | lv
		}
		rem -= c
		bi++
	}
}

// Get: 位置 pos の値を返す (検証・テスト用)。
func (p *PEF) Get(pos uint64) uint64 {
	b := pos >> 7
	idx := int(pos & 127)
	first := p.BlockFirst.Get(b)
	if idx == 0 {
		return first
	}
	s := b << 7
	e := s + pefBlockSize
	if e > p.N {
		e = p.N
	}
	k := int(e - s)
	off0, off1 := p.BlockOff.GetPair(b)
	pay := p.Payload[off0:off1]
	tag := pay[0]
	switch tag {
	case 0xFF:
		return first + uint64(idx)
	case 0xFE:
		bm := pay[1:]
		rem := idx - 1
		bi := 0
		for {
			bv := bm[bi]
			c := bits.OnesCount8(bv)
			if rem < c {
				for rem > 0 {
					bv &= bv - 1
					rem--
				}
				bit := (bi << 3) + bits.TrailingZeros8(bv)
				return first + uint64(bit+1)
			}
			rem -= c
			bi++
		}
	default:
		d := p.localEFGet(pay[1:], uint(tag), k-1, idx-1)
		return first + uint64(idx) + d
	}
}

// Find: 単調増加列の範囲 [lo, hi) の中から target を探し、位置を返す。なければ -1。
func (p *PEF) Find(lo, hi, target uint64) int64 {
	if lo >= hi || lo >= p.N {
		return -1
	}
	if hi > p.N {
		hi = p.N
	}
	bLo := lo >> 7
	bHi := (hi - 1) >> 7
	var b uint64
	var first uint64
	if bLo == bHi {
		b = bLo
		first = p.BlockFirst.Get(b)
		if target < first {
			return -1
		}
	} else {
		fLo := p.BlockFirst.Get(bLo)
		if target < fLo {
			return -1
		}
		// blockFirst[b] <= target となる最大の b in [bLo, bHi]
		l, r := bLo, bHi
		bestB, bestF := bLo, fLo
		for l <= r {
			mid := (l + r) >> 1
			fm := p.BlockFirst.Get(mid)
			if fm <= target {
				bestB = mid
				bestF = fm
				l = mid + 1
			} else {
				if mid == 0 {
					break
				}
				r = mid - 1
			}
		}
		b = bestB
		first = bestF
	}
	blockStart := b << 7
	blockEnd := blockStart + pefBlockSize
	if blockEnd > p.N {
		blockEnd = p.N
	}
	k := int(blockEnd - blockStart)
	idxLo := 0
	if lo > blockStart {
		idxLo = int(lo - blockStart)
	}
	idxHi := k
	if hi < blockEnd {
		idxHi = int(hi - blockStart)
	}
	if target == first {
		if idxLo == 0 {
			return int64(blockStart)
		}
		return -1
	}
	if k == 1 || idxHi <= 1 {
		return -1
	}
	off0, off1 := p.BlockOff.GetPair(b)
	pay := p.Payload[off0:off1]
	tag := pay[0]
	delta := target - first
	switch tag {
	case 0xFF:
		if delta < uint64(k) {
			idx := int(delta)
			if idx >= idxLo && idx < idxHi {
				return int64(blockStart + uint64(idx))
			}
		}
		return -1
	case 0xFE:
		bm := pay[1:]
		bitPos := delta - 1
		if bitPos >= uint64(len(bm)*8) {
			return -1
		}
		byteIdx := int(bitPos >> 3)
		bitOff := uint(bitPos & 7)
		if (bm[byteIdx]>>bitOff)&1 == 0 {
			return -1
		}
		// rank = 1 + popcount(bm[0..bitPos-1])
		rank := 1
		for i := 0; i < byteIdx; i++ {
			rank += bits.OnesCount8(bm[i])
		}
		if bitOff > 0 {
			rank += bits.OnesCount8(bm[byteIdx] & ((byte(1) << bitOff) - 1))
		}
		if rank >= idxLo && rank < idxHi {
			return int64(blockStart + uint64(rank))
		}
		return -1
	default:
		l := uint(tag)
		m := k - 1
		loIdx := idxLo
		if loIdx < 1 {
			loIdx = 1
		}
		hiIdx := idxHi - 1
		for loIdx <= hiIdx {
			mid := (loIdx + hiIdx) >> 1
			val := first + uint64(mid) + p.localEFGet(pay[1:], l, m, mid-1)
			if val < target {
				loIdx = mid + 1
			} else if val > target {
				hiIdx = mid - 1
			} else {
				return int64(blockStart + uint64(mid))
			}
		}
		return -1
	}
}

// ================================================================ 3. HuffCount (block=64 Canonical Huffman)

const (
	huffBlockSize = 64
	huffMaxLen    = 24
	huffLutBits   = 10
	huffLutSize   = 1 << huffLutBits
)

type HuffCount struct {
	N         uint64
	AlphaSize uint32
	MaxLen    uint32
	CodeLens  []uint8
	BlkOff    *EF
	Data      []byte

	// デコード用テーブル
	lutSym    [huffLutSize]uint16
	lutLen    [huffLutSize]uint8
	firstCode [huffMaxLen + 2]uint32
	firstIdx  [huffMaxLen + 2]uint32
	syms      []uint16
}

type huffNode struct {
	freq  uint64
	sym   int
	left  *huffNode
	right *huffNode
}

type huffHeap []*huffNode

func (h huffHeap) Len() int { return len(h) }
func (h huffHeap) Less(i, j int) bool {
	if h[i].freq != h[j].freq {
		return h[i].freq < h[j].freq
	}
	return h[i].sym < h[j].sym
}
func (h huffHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *huffHeap) Push(x any)   { *h = append(*h, x.(*huffNode)) }
func (h *huffHeap) Pop() any {
	old := *h
	n := len(old)
	x := old[n-1]
	*h = old[:n-1]
	return x
}

func buildCanonicalCodeLens(freqs []uint64, maxLen int) []uint8 {
	alpha := len(freqs)
	lens := make([]uint8, alpha)
	active := make([]int, 0, alpha)
	for s, f := range freqs {
		if f > 0 {
			active = append(active, s)
		}
	}
	if len(active) == 0 {
		return lens
	}
	if len(active) == 1 {
		lens[active[0]] = 1
		return lens
	}
	h := make(huffHeap, len(active))
	for i, s := range active {
		h[i] = &huffNode{freq: freqs[s], sym: s}
	}
	heap.Init(&h)
	for h.Len() > 1 {
		a := heap.Pop(&h).(*huffNode)
		b := heap.Pop(&h).(*huffNode)
		heap.Push(&h, &huffNode{freq: a.freq + b.freq, sym: min(a.sym, b.sym), left: a, right: b})
	}
	var walk func(nd *huffNode, d int)
	walk = func(nd *huffNode, d int) {
		if nd.left == nil && nd.right == nil {
			lens[nd.sym] = uint8(d)
			return
		}
		walk(nd.left, d+1)
		walk(nd.right, d+1)
	}
	walk(h[0], 0)

	// maxLen を超えた場合は標準 Kraft 再調整 (頻度昇順で過長を丸め、頻度降順で短い符号を 1 bit 伸ばす)
	needCap := false
	for _, s := range active {
		if int(lens[s]) > maxLen {
			lens[s] = uint8(maxLen)
			needCap = true
		}
	}
	if needCap {
		// Kraft 合計: sum(1 << (maxLen - len)) <= (1 << maxLen)
		budget := uint64(1) << uint(maxLen)
		var kraft uint64
		for _, s := range active {
			kraft += uint64(1) << uint(maxLen-int(lens[s]))
		}
		// kraft > budget の間、len < maxLen の中で最小頻度のシンボルを 1 bit 伸ばす
		sort.Slice(active, func(i, j int) bool {
			if freqs[active[i]] != freqs[active[j]] {
				return freqs[active[i]] < freqs[active[j]]
			}
			return active[i] < active[j]
		})
		for kraft > budget {
			changed := false
			for _, s := range active {
				if int(lens[s]) < maxLen {
					// 1 bit 伸ばすと kraft が (1 << (maxLen - l - 1)) だけ減る
					kraft -= uint64(1) << uint(maxLen-int(lens[s])-1)
					lens[s]++
					changed = true
					if kraft <= budget {
						break
					}
				}
			}
			if !changed {
				panic("buildCanonicalCodeLens: cannot satisfy Kraft inequality")
			}
		}
		// kraft < budget の余裕があれば最大頻度から 1 bit 短縮して最適に近づける
		for i := len(active) - 1; i >= 0 && kraft < budget; i-- {
			s := active[i]
			for lens[s] > 1 {
				add := uint64(1) << uint(maxLen-int(lens[s]))
				if kraft+add <= budget {
					kraft += add
					lens[s]--
				} else {
					break
				}
			}
		}
	}
	return lens
}

func (hc *HuffCount) initDecodeTables() {
	var blCount [huffMaxLen + 1]uint32
	var maxL uint32
	totalSyms := 0
	for _, l := range hc.CodeLens {
		if l > 0 {
			blCount[l]++
			totalSyms++
			if uint32(l) > maxL {
				maxL = uint32(l)
			}
		}
	}
	hc.MaxLen = maxL
	hc.syms = make([]uint16, totalSyms)
	var nextCode [huffMaxLen + 2]uint32
	var code uint32
	var idx uint32
	for l := 1; l <= int(maxL); l++ {
		code = (code + blCount[l-1]) << 1
		hc.firstCode[l] = code
		hc.firstIdx[l] = idx
		nextCode[l] = idx
		idx += blCount[l]
	}
	hc.firstCode[maxL+1] = ^uint32(0)
	hc.firstIdx[maxL+1] = idx

	for i := range hc.lutLen {
		hc.lutLen[i] = 0
	}
	for s, l := range hc.CodeLens {
		if l == 0 {
			continue
		}
		pos := nextCode[l]
		hc.syms[pos] = uint16(s)
		nextCode[l]++
		c := hc.firstCode[l] + (pos - hc.firstIdx[l])
		if int(l) <= huffLutBits {
			shift := uint(huffLutBits - int(l))
			base := c << shift
			rep := uint32(1) << shift
			for k := uint32(0); k < rep; k++ {
				hc.lutSym[base+k] = uint16(s)
				hc.lutLen[base+k] = l
			}
		}
	}
}

func encodeHuffCount(codes []uint16, alphaSize int) *HuffCount {
	n := uint64(len(codes))
	freqs := make([]uint64, alphaSize)
	for _, c := range codes {
		freqs[c]++
	}
	lens := buildCanonicalCodeLens(freqs, huffMaxLen)
	hc := &HuffCount{
		N:         n,
		AlphaSize: uint32(alphaSize),
		CodeLens:  lens,
	}
	hc.initDecodeTables()

	// シンボル → canonical code テーブル
	encCode := make([]uint32, alphaSize)
	for l := 1; l <= int(hc.MaxLen); l++ {
		start := hc.firstIdx[l]
		end := hc.firstIdx[l+1]
		for i := start; i < end; i++ {
			encCode[hc.syms[i]] = hc.firstCode[l] + (i - start)
		}
	}

	numBlocks := (len(codes) + huffBlockSize - 1) / huffBlockSize
	blkOff := make([]uint64, numBlocks+1)
	var out []byte
	var acc uint64
	var accBits uint
	var bitPos uint64

	flushBytes := func() {
		for accBits >= 8 {
			accBits -= 8
			out = append(out, byte(acc>>accBits))
		}
	}

	for b := 0; b < numBlocks; b++ {
		blkOff[b] = bitPos
		s := b * huffBlockSize
		e := s + huffBlockSize
		if e > len(codes) {
			e = len(codes)
		}
		for i := s; i < e; i++ {
			sym := codes[i]
			l := uint(lens[sym])
			acc = (acc << l) | uint64(encCode[sym])
			accBits += l
			bitPos += uint64(l)
			flushBytes()
		}
	}
	blkOff[numBlocks] = bitPos
	if accBits > 0 {
		out = append(out, byte(acc<<(8-accBits)))
	}
	// 末尾 8 バイト安全パディング
	out = append(out, make([]byte, 8)...)
	hc.BlkOff = encodeEF(blkOff)
	hc.Data = out
	return hc
}

func (hc *HuffCount) MarshalBinary() []byte {
	ob := hc.BlkOff.MarshalBinary()
	buf := make([]byte, 24+len(hc.CodeLens)+len(ob)+len(hc.Data))
	binary.LittleEndian.PutUint64(buf[0:8], hc.N)
	binary.LittleEndian.PutUint32(buf[8:12], hc.AlphaSize)
	binary.LittleEndian.PutUint32(buf[12:16], hc.MaxLen)
	binary.LittleEndian.PutUint64(buf[16:24], uint64(len(ob)))
	o := 24
	copy(buf[o:], hc.CodeLens)
	o += len(hc.CodeLens)
	copy(buf[o:], ob)
	o += len(ob)
	copy(buf[o:], hc.Data)
	return buf
}

func decodeHuffCount(buf []byte) *HuffCount {
	n := binary.LittleEndian.Uint64(buf[0:8])
	alpha := binary.LittleEndian.Uint32(buf[8:12])
	maxL := binary.LittleEndian.Uint32(buf[12:16])
	obLen := binary.LittleEndian.Uint64(buf[16:24])
	o := uint64(24)
	lens := make([]uint8, alpha)
	copy(lens, buf[o:o+uint64(alpha)])
	o += uint64(alpha)
	blkOff := decodeEF(buf[o : o+obLen])
	o += obLen
	hc := &HuffCount{
		N:         n,
		AlphaSize: alpha,
		MaxLen:    maxL,
		CodeLens:  lens,
		BlkOff:    blkOff,
		Data:      buf[o:],
	}
	hc.initDecodeTables()
	return hc
}

func writeHuffCount(path string, codes []uint16, alphaSize int) int64 {
	b := encodeHuffCount(codes, alphaSize).MarshalBinary()
	check(os.WriteFile(path, b, 0o644))
	return int64(len(b))
}

func readHuffCount(path string) *HuffCount {
	b, err := os.ReadFile(path)
	check(err)
	return decodeHuffCount(b)
}

func (hc *HuffCount) peek24(bitPos uint64) uint32 {
	bytePos := bitPos >> 3
	bitOff := uint(bitPos & 7)
	// Data 末尾には 8B パディングがあるため 4B 読出が常に安全
	v := binary.BigEndian.Uint32(hc.Data[bytePos : bytePos+4])
	return (v << bitOff) >> 8 // 上位 24 bit を右詰め
}

func (hc *HuffCount) Get(pos uint64) uint16 {
	b := pos >> 6
	rem := int(pos & 63)
	bitPos := hc.BlkOff.Get(b)
	var sym uint16
	for step := 0; step <= rem; step++ {
		w24 := hc.peek24(bitPos)
		top := w24 >> (24 - huffLutBits)
		if l := hc.lutLen[top]; l > 0 {
			sym = hc.lutSym[top]
			bitPos += uint64(l)
		} else {
			found := false
			for l := huffLutBits + 1; l <= int(hc.MaxLen); l++ {
				cnt := hc.firstIdx[l+1] - hc.firstIdx[l]
				if cnt == 0 {
					continue
				}
				c := w24 >> uint(24-l)
				if c >= hc.firstCode[l] && c < hc.firstCode[l]+cnt {
					sym = hc.syms[hc.firstIdx[l]+(c-hc.firstCode[l])]
					bitPos += uint64(l)
					found = true
					break
				}
			}
			if !found {
				panic(fmt.Sprintf("HuffCount.Get: decode failed at pos=%d step=%d bitPos=%d w24=%06x", pos, step, bitPos, w24))
			}
		}
	}
	return sym
}

// ================================================================ 4. VocabV2 (DenseByte + 16-word Front-Coding + 21-bit perm)

const (
	vocabBlockSize  = 16
	denseSingleMax  = 192
	denseDoubleSpan = 63 * 256 // bytes 192..254 -> 16128 entries; 255 = literal uint16
	denseLutMax     = denseSingleMax + denseDoubleSpan
)

type VocabV2 struct {
	V        uint32
	Lut      []uint16
	BlkCount uint32
	BlkOff   []uint32
	Data     []byte
	Perm     []byte // 21-bit packed lexIdx -> newWordID
}

func encodeVocabV2(words []string) *VocabV2 {
	V := len(words)
	// UTF-16 エンコード & 頻度集計
	u16Words := make([][]uint16, V)
	freq := make(map[uint16]uint64, 16384)
	for i, w := range words {
		u := utf16.Encode([]rune(w))
		u16Words[i] = u
		for _, ch := range u {
			freq[ch]++
		}
	}
	// UTF-16 コード単位頻度降順 LUT
	uniq := make([]uint16, 0, len(freq))
	for ch := range freq {
		uniq = append(uniq, ch)
	}
	sort.Slice(uniq, func(i, j int) bool {
		if freq[uniq[i]] != freq[uniq[j]] {
			return freq[uniq[i]] > freq[uniq[j]]
		}
		return uniq[i] < uniq[j]
	})
	if len(uniq) > denseLutMax {
		uniq = uniq[:denseLutMax]
	}
	rankOf := make(map[uint16]int, len(uniq))
	for r, ch := range uniq {
		rankOf[ch] = r
	}

	// UTF-16 コード単位列の辞書順ソート (重複語があれば後の ID を残す: 現行 Vocab 互換)
	order := make([]int, V)
	for i := range order {
		order[i] = i
	}
	cmpU16 := func(a, b []uint16) int {
		m := min(len(a), len(b))
		for k := 0; k < m; k++ {
			if a[k] != b[k] {
				if a[k] < b[k] {
					return -1
				}
				return 1
			}
		}
		if len(a) < len(b) {
			return -1
		}
		if len(a) > len(b) {
			return 1
		}
		return 0
	}
	sort.Slice(order, func(i, j int) bool {
		c := cmpU16(u16Words[order[i]], u16Words[order[j]])
		if c != 0 {
			return c < 0
		}
		return order[i] < order[j]
	})

	blkCount := (V + vocabBlockSize - 1) / vocabBlockSize
	blkOff := make([]uint32, blkCount+1)
	data := make([]byte, 0, V*6)

	appendLen := func(n int) {
		if n < 255 {
			data = append(data, byte(n))
		} else {
			data = append(data, 255, byte(n&0xFF), byte(n>>8))
		}
	}
	appendDense := func(s []uint16) {
		for _, ch := range s {
			if r, ok := rankOf[ch]; ok {
				if r < denseSingleMax {
					data = append(data, byte(r))
				} else {
					r2 := r - denseSingleMax
					data = append(data, byte(denseSingleMax+(r2>>8)), byte(r2&0xFF))
				}
			} else {
				data = append(data, 255, byte(ch&0xFF), byte(ch>>8))
			}
		}
	}

	for b := 0; b < blkCount; b++ {
		blkOff[b] = uint32(len(data))
		s := b * vocabBlockSize
		e := s + vocabBlockSize
		if e > V {
			e = V
		}
		var prev []uint16
		for idx := s; idx < e; idx++ {
			cur := u16Words[order[idx]]
			if idx == s {
				appendLen(len(cur))
				appendDense(cur)
			} else {
				lcp := 0
				m := min(len(prev), len(cur))
				for lcp < m && prev[lcp] == cur[lcp] {
					lcp++
				}
				appendLen(lcp)
				appendLen(len(cur) - lcp)
				appendDense(cur[lcp:])
			}
			prev = cur
		}
	}
	blkOff[blkCount] = uint32(len(data))

	// perm: 21-bit LSB-first パック (末尾 8B パディング)
	permBytes := (uint64(V)*21 + 7) / 8
	perm := make([]byte, permBytes+8)
	for lexIdx, wid := range order {
		bp := uint64(lexIdx) * 21
		bytePos := bp >> 3
		bitOff := uint(bp & 7)
		v := uint64(wid) << bitOff
		for k := 0; k < 4; k++ {
			perm[bytePos+uint64(k)] |= byte(v >> uint(8*k))
		}
	}

	return &VocabV2{
		V:        uint32(V),
		Lut:      uniq,
		BlkCount: uint32(blkCount),
		BlkOff:   blkOff,
		Data:     data,
		Perm:     perm,
	}
}

func (vv *VocabV2) MarshalBinary() []byte {
	lutBytes := len(vv.Lut) * 2
	offBytes := len(vv.BlkOff) * 4
	buf := make([]byte, 24+lutBytes+offBytes+len(vv.Data)+len(vv.Perm))
	binary.LittleEndian.PutUint32(buf[0:4], vv.V)
	binary.LittleEndian.PutUint32(buf[4:8], uint32(len(vv.Lut)))
	binary.LittleEndian.PutUint32(buf[8:12], vv.BlkCount)
	binary.LittleEndian.PutUint32(buf[12:16], uint32(len(vv.Data)))
	binary.LittleEndian.PutUint32(buf[16:20], uint32(len(vv.Perm)))
	binary.LittleEndian.PutUint32(buf[20:24], vocabBlockSize)
	o := 24
	for _, ch := range vv.Lut {
		binary.LittleEndian.PutUint16(buf[o:o+2], ch)
		o += 2
	}
	for _, off := range vv.BlkOff {
		binary.LittleEndian.PutUint32(buf[o:o+4], off)
		o += 4
	}
	copy(buf[o:], vv.Data)
	o += len(vv.Data)
	copy(buf[o:], vv.Perm)
	return buf
}

func decodeVocabV2(buf []byte) *VocabV2 {
	V := binary.LittleEndian.Uint32(buf[0:4])
	lutLen := binary.LittleEndian.Uint32(buf[4:8])
	blkCount := binary.LittleEndian.Uint32(buf[8:12])
	dataLen := binary.LittleEndian.Uint32(buf[12:16])
	permLen := binary.LittleEndian.Uint32(buf[16:20])
	o := 24
	lut := make([]uint16, lutLen)
	for i := range lut {
		lut[i] = binary.LittleEndian.Uint16(buf[o : o+2])
		o += 2
	}
	blkOff := make([]uint32, blkCount+1)
	for i := range blkOff {
		blkOff[i] = binary.LittleEndian.Uint32(buf[o : o+4])
		o += 4
	}
	data := buf[o : o+int(dataLen)]
	o += int(dataLen)
	perm := buf[o : o+int(permLen)]
	return &VocabV2{
		V:        V,
		Lut:      lut,
		BlkCount: blkCount,
		BlkOff:   blkOff,
		Data:     data,
		Perm:     perm,
	}
}

func writeVocabV2(path string, words []string) int64 {
	b := encodeVocabV2(words).MarshalBinary()
	check(os.WriteFile(path, b, 0o644))
	return int64(len(b))
}

func readVocabV2(path string) *VocabV2 {
	b, err := os.ReadFile(path)
	check(err)
	return decodeVocabV2(b)
}

func (vv *VocabV2) readLen(o int) (int, int) {
	b := int(vv.Data[o])
	if b < 255 {
		return b, o + 1
	}
	return int(binary.LittleEndian.Uint16(vv.Data[o+1 : o+3])), o + 3
}

func (vv *VocabV2) readDense(o int, n int, dst []uint16) int {
	for i := 0; i < n; i++ {
		b := int(vv.Data[o])
		o++
		if b < denseSingleMax {
			dst[i] = vv.Lut[b]
		} else if b < 255 {
			b2 := int(vv.Data[o])
			o++
			dst[i] = vv.Lut[denseSingleMax+((b-denseSingleMax)<<8)+b2]
		} else {
			dst[i] = binary.LittleEndian.Uint16(vv.Data[o : o+2])
			o += 2
		}
	}
	return o
}

func (vv *VocabV2) permAt(lexIdx int) int {
	bp := uint64(lexIdx) * 21
	bytePos := bp >> 3
	bitOff := uint(bp & 7)
	v := binary.LittleEndian.Uint32(vv.Perm[bytePos : bytePos+4])
	return int((v >> bitOff) & 0x1FFFFF)
}

func (vv *VocabV2) ID(word string) int {
	if vv.V == 0 {
		return -1
	}
	target := utf16.Encode([]rune(word))
	cmp := func(a, b []uint16) int {
		m := min(len(a), len(b))
		for k := 0; k < m; k++ {
			if a[k] != b[k] {
				if a[k] < b[k] {
					return -1
				}
				return 1
			}
		}
		if len(a) < len(b) {
			return -1
		}
		if len(a) > len(b) {
			return 1
		}
		return 0
	}
	buf := make([]uint16, 0, 64)
	decodeHead := func(b int) []uint16 {
		o := int(vv.BlkOff[b])
		ln, o := vv.readLen(o)
		if cap(buf) < ln {
			buf = make([]uint16, ln)
		} else {
			buf = buf[:ln]
		}
		vv.readDense(o, ln, buf)
		return buf
	}
	// ブロック先頭語で二分探索 (head <= target となる最大ブロック)
	lo, hi := 0, int(vv.BlkCount)-1
	best := -1
	for lo <= hi {
		mid := (lo + hi) >> 1
		c := cmp(decodeHead(mid), target)
		if c <= 0 {
			best = mid
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
	if best < 0 {
		return -1
	}
	// 該当ブロック内 16 語を線形スキャン
	s := best * vocabBlockSize
	e := s + vocabBlockSize
	if e > int(vv.V) {
		e = int(vv.V)
	}
	o := int(vv.BlkOff[best])
	found := -1
	for idx := s; idx < e; idx++ {
		if idx == s {
			ln, o2 := vv.readLen(o)
			if cap(buf) < ln {
				buf = make([]uint16, ln)
			} else {
				buf = buf[:ln]
			}
			o = vv.readDense(o2, ln, buf)
		} else {
			lcp, o2 := vv.readLen(o)
			sufLen, o3 := vv.readLen(o2)
			ln := lcp + sufLen
			if cap(buf) < ln {
				nb := make([]uint16, ln)
				copy(nb, buf[:lcp])
				buf = nb
			} else {
				buf = buf[:ln]
			}
			o = vv.readDense(o3, sufLen, buf[lcp:])
		}
		c := cmp(buf, target)
		if c == 0 {
			found = vv.permAt(idx) // 重複時は後の行を優先
		} else if c > 0 {
			break
		}
	}
	return found
}

// ================================================================ 5. UniV2 (2-segment RLE + EF)

type UniSeg struct {
	Len       uint32
	NumRuns   uint32
	RunStarts *EF // len = NumRuns + 1 (単調増加)
	RevVals   *EF // len = NumRuns (逆順 = 非減少)
}

type UniV2 struct {
	V    uint32
	Vecs uint32
	Seg  [2]UniSeg
}

func encodeUniSeg(vals []uint64) UniSeg {
	n := len(vals)
	if n == 0 {
		return UniSeg{RunStarts: &EF{}, RevVals: &EF{}}
	}
	for i := 1; i < n; i++ {
		if vals[i] > vals[i-1] {
			panic(fmt.Sprintf("encodeUniSeg: not non-increasing at %d: %d > %d", i, vals[i], vals[i-1]))
		}
	}
	starts := make([]uint64, 0, 1024)
	rvals := make([]uint64, 0, 1024)
	for i := 0; i < n; i++ {
		if i == 0 || vals[i] != vals[i-1] {
			starts = append(starts, uint64(i))
			rvals = append(rvals, vals[i])
		}
	}
	starts = append(starts, uint64(n))
	// rvals は降順なので逆順にして非減少列へ
	rev := make([]uint64, len(rvals))
	for i := range rvals {
		rev[i] = rvals[len(rvals)-1-i]
	}
	return UniSeg{
		Len:       uint32(n),
		NumRuns:   uint32(len(rvals)),
		RunStarts: encodeEF(starts),
		RevVals:   encodeEF(rev),
	}
}

func encodeUniV2(uni []uint64, vecs int) *UniV2 {
	return &UniV2{
		V:    uint32(len(uni)),
		Vecs: uint32(vecs),
		Seg: [2]UniSeg{
			encodeUniSeg(uni[:vecs]),
			encodeUniSeg(uni[vecs:]),
		},
	}
}

func (u *UniV2) MarshalBinary() []byte {
	var sBytes [2][2][]byte
	total := 40
	for k := 0; k < 2; k++ {
		sBytes[k][0] = u.Seg[k].RunStarts.MarshalBinary()
		sBytes[k][1] = u.Seg[k].RevVals.MarshalBinary()
		total += len(sBytes[k][0]) + len(sBytes[k][1])
	}
	buf := make([]byte, total)
	binary.LittleEndian.PutUint32(buf[0:4], u.V)
	binary.LittleEndian.PutUint32(buf[4:8], u.Vecs)
	binary.LittleEndian.PutUint32(buf[8:12], u.Seg[0].Len)
	binary.LittleEndian.PutUint32(buf[12:16], u.Seg[0].NumRuns)
	binary.LittleEndian.PutUint32(buf[16:20], uint32(len(sBytes[0][0])))
	binary.LittleEndian.PutUint32(buf[20:24], uint32(len(sBytes[0][1])))
	binary.LittleEndian.PutUint32(buf[24:28], u.Seg[1].Len)
	binary.LittleEndian.PutUint32(buf[28:32], u.Seg[1].NumRuns)
	binary.LittleEndian.PutUint32(buf[32:36], uint32(len(sBytes[1][0])))
	binary.LittleEndian.PutUint32(buf[36:40], uint32(len(sBytes[1][1])))
	o := 40
	for k := 0; k < 2; k++ {
		copy(buf[o:], sBytes[k][0])
		o += len(sBytes[k][0])
		copy(buf[o:], sBytes[k][1])
		o += len(sBytes[k][1])
	}
	return buf
}

func decodeUniV2(buf []byte) *UniV2 {
	u := &UniV2{
		V:    binary.LittleEndian.Uint32(buf[0:4]),
		Vecs: binary.LittleEndian.Uint32(buf[4:8]),
	}
	u.Seg[0].Len = binary.LittleEndian.Uint32(buf[8:12])
	u.Seg[0].NumRuns = binary.LittleEndian.Uint32(buf[12:16])
	s0a := binary.LittleEndian.Uint32(buf[16:20])
	s0b := binary.LittleEndian.Uint32(buf[20:24])
	u.Seg[1].Len = binary.LittleEndian.Uint32(buf[24:28])
	u.Seg[1].NumRuns = binary.LittleEndian.Uint32(buf[28:32])
	s1a := binary.LittleEndian.Uint32(buf[32:36])
	s1b := binary.LittleEndian.Uint32(buf[36:40])
	o := uint32(40)
	u.Seg[0].RunStarts = decodeEF(buf[o : o+s0a])
	o += s0a
	u.Seg[0].RevVals = decodeEF(buf[o : o+s0b])
	o += s0b
	u.Seg[1].RunStarts = decodeEF(buf[o : o+s1a])
	o += s1a
	u.Seg[1].RevVals = decodeEF(buf[o : o+s1b])
	return u
}

func (s *UniSeg) get(idx uint64) uint64 {
	// RunStarts[r] <= idx となる最大 r in [0, NumRuns-1]
	lo, hi := uint64(0), uint64(s.NumRuns)-1
	best := uint64(0)
	for lo <= hi {
		mid := (lo + hi) >> 1
		if s.RunStarts.Get(mid) <= idx {
			best = mid
			lo = mid + 1
		} else {
			if mid == 0 {
				break
			}
			hi = mid - 1
		}
	}
	return s.RevVals.Get(uint64(s.NumRuns) - 1 - best)
}

func (u *UniV2) Get(id int) uint64 {
	if id < int(u.Vecs) {
		return u.Seg[0].get(uint64(id))
	}
	return u.Seg[1].get(uint64(id) - uint64(u.Vecs))
}

func writeUniV2(path string, uni []uint64, vecs int) int64 {
	b := encodeUniV2(uni, vecs).MarshalBinary()
	check(os.WriteFile(path, b, 0o644))
	return int64(len(b))
}

func readUniV2(path string) *UniV2 {
	b, err := os.ReadFile(path)
	check(err)
	return decodeUniV2(b)
}

// ================================================================ 6. BlockSparseU64 (df delta / cwn1, block=64)
// 各 64 要素ブロック:
//   flag (1B): 0xFF=全0(追加0B), それ以外 = bit幅 b (1..64) + nonZeroMask (8B) + 非ゼロ要素数*b bit (LSB-first)

type BlockSparseU64 struct {
	N        uint32
	NumBlock uint32
	BlkOff   []uint32
	Data     []byte
}

func encodeBlockSparseU64(vals []uint64) *BlockSparseU64 {
	n := len(vals)
	nb := (n + 63) / 64
	blkOff := make([]uint32, nb+1)
	data := make([]byte, 0, n)
	var nzVals [64]uint64
	for b := 0; b < nb; b++ {
		blkOff[b] = uint32(len(data))
		s := b * 64
		e := s + 64
		if e > n {
			e = n
		}
		var mask uint64
		var maxV uint64
		nz := 0
		for i := s; i < e; i++ {
			v := vals[i]
			if v != 0 {
				mask |= uint64(1) << uint(i-s)
				nzVals[nz] = v
				nz++
				if v > maxV {
					maxV = v
				}
			}
		}
		if nz == 0 {
			data = append(data, 0xFF)
			continue
		}
		bw := bits.Len64(maxV) // 1..64
		data = append(data, byte(bw))
		var mb [8]byte
		binary.LittleEndian.PutUint64(mb[:], mask)
		data = append(data, mb[:]...)
		payBytes := (nz*bw + 7) / 8
		base := len(data)
		data = append(data, make([]byte, payBytes)...)
		for k := 0; k < nz; k++ {
			v := nzVals[k]
			bp := k * bw
			for bit := 0; bit < bw; bit++ {
				if ((v >> uint(bit)) & 1) != 0 {
					p := bp + bit
					data[base+(p>>3)] |= byte(1) << uint(p&7)
				}
			}
		}
	}
	blkOff[nb] = uint32(len(data))
	return &BlockSparseU64{
		N:        uint32(n),
		NumBlock: uint32(nb),
		BlkOff:   blkOff,
		Data:     data,
	}
}

func (bs *BlockSparseU64) MarshalBinary() []byte {
	offBytes := len(bs.BlkOff) * 4
	buf := make([]byte, 16+offBytes+len(bs.Data))
	binary.LittleEndian.PutUint32(buf[0:4], bs.N)
	binary.LittleEndian.PutUint32(buf[4:8], bs.NumBlock)
	binary.LittleEndian.PutUint32(buf[8:12], uint32(len(bs.Data)))
	binary.LittleEndian.PutUint32(buf[12:16], 64)
	o := 16
	for _, v := range bs.BlkOff {
		binary.LittleEndian.PutUint32(buf[o:o+4], v)
		o += 4
	}
	copy(buf[o:], bs.Data)
	return buf
}

func decodeBlockSparseU64(buf []byte) *BlockSparseU64 {
	n := binary.LittleEndian.Uint32(buf[0:4])
	nb := binary.LittleEndian.Uint32(buf[4:8])
	dLen := binary.LittleEndian.Uint32(buf[8:12])
	o := 16
	blkOff := make([]uint32, nb+1)
	for i := range blkOff {
		blkOff[i] = binary.LittleEndian.Uint32(buf[o : o+4])
		o += 4
	}
	return &BlockSparseU64{
		N:        n,
		NumBlock: nb,
		BlkOff:   blkOff,
		Data:     buf[o : o+int(dLen)],
	}
}

func (bs *BlockSparseU64) Get(id int) uint64 {
	b := id >> 6
	bit := uint(id & 63)
	o := int(bs.BlkOff[b])
	bw := int(bs.Data[o])
	if bw == 0xFF {
		return 0
	}
	mask := binary.LittleEndian.Uint64(bs.Data[o+1 : o+9])
	if (mask>>bit)&1 == 0 {
		return 0
	}
	rank := bits.OnesCount64(mask & ((uint64(1) << bit) - 1))
	pay := bs.Data[o+9:]
	bp := rank * bw
	var v uint64
	for k := 0; k < bw; k++ {
		p := bp + k
		if (pay[p>>3]>>uint(p&7))&1 != 0 {
			v |= uint64(1) << uint(k)
		}
	}
	return v
}

func writeBlockSparseU64(path string, vals []uint64) int64 {
	b := encodeBlockSparseU64(vals).MarshalBinary()
	check(os.WriteFile(path, b, 0o644))
	return int64(len(b))
}

func readBlockSparseU64(path string) *BlockSparseU64 {
	b, err := os.ReadFile(path)
	check(err)
	return decodeBlockSparseU64(b)
}
