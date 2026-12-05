package main

import (
	"archive/zip"
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math/bits"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unicode/utf16"
)

// Minimal Java Object Serialization reader for Jasmine Android LOUDS assets
// (pos_table.dat, {system,sudachi,neologd}/*.dat.zip, symbol_lattice/*.dat).

const (
	jserMagic          uint16 = 0xACED
	jserVersion        uint16 = 0x0005
	jserTCNull         byte   = 0x70
	jserTCReference    byte   = 0x71
	jserTCClassDesc    byte   = 0x72
	jserTCObject       byte   = 0x73
	jserTCString       byte   = 0x74
	jserTCArray        byte   = 0x75
	jserTCEndBlockData byte   = 0x78
	jserSCWriteMethod  byte   = 0x01
	jserBaseHandle     uint32 = 0x007E0000
)

type jserBitVec struct {
	words     []uint64
	prefix1   []int // prefix1[i] = number of 1-bits in words[0..i-1]
	prefix0   []int // prefix0[i] = number of 0-bits in words[0..i-1]
	totalOnes int
}

func newJserBitVec(words []uint64) *jserBitVec {
	n := len(words)
	p1 := make([]int, n+1)
	p0 := make([]int, n+1)
	for i, w := range words {
		o := bits.OnesCount64(w)
		p1[i+1] = p1[i] + o
		p0[i+1] = p0[i] + (64 - o)
	}
	return &jserBitVec{words: words, prefix1: p1, prefix0: p0, totalOnes: p1[n]}
}

func (b *jserBitVec) bitSize() int { return len(b.words) * 64 }

func (b *jserBitVec) get(pos int) bool {
	wi := pos >> 6
	if wi < 0 || wi >= len(b.words) {
		return false
	}
	return (b.words[wi] & (1 << uint(pos&63))) != 0
}

func (b *jserBitVec) rank1(pos int) int {
	if pos < 0 || len(b.words) == 0 {
		return 0
	}
	wi := pos >> 6
	if wi >= len(b.words) {
		return b.totalOnes
	}
	mask := (^uint64(0)) >> uint(63-(pos&63))
	return b.prefix1[wi] + bits.OnesCount64(b.words[wi]&mask)
}

func (b *jserBitVec) rank0(pos int) int {
	if pos < 0 {
		return 0
	}
	return (pos + 1) - b.rank1(pos)
}

func (b *jserBitVec) select0(k int) int {
	if k <= 0 || len(b.words) == 0 || k > b.prefix0[len(b.words)] {
		return -1
	}
	// Binary search on prefix0: find largest wi with prefix0[wi] < k
	lo, hi := 0, len(b.words)
	for lo+1 < hi {
		mid := (lo + hi) >> 1
		if b.prefix0[mid] < k {
			lo = mid
		} else {
			hi = mid
		}
	}
	rem := k - b.prefix0[lo]
	inv := ^b.words[lo]
	for inv != 0 {
		tz := bits.TrailingZeros64(inv)
		rem--
		if rem == 0 {
			return lo*64 + tz
		}
		inv &= inv - 1
	}
	return -1
}

func (b *jserBitVec) select1(k int) int {
	if k <= 0 || len(b.words) == 0 || k > b.totalOnes {
		return -1
	}
	lo, hi := 0, len(b.words)
	for lo+1 < hi {
		mid := (lo + hi) >> 1
		if b.prefix1[mid] < k {
			lo = mid
		} else {
			hi = mid
		}
	}
	rem := k - b.prefix1[lo]
	w := b.words[lo]
	for w != 0 {
		tz := bits.TrailingZeros64(w)
		rem--
		if rem == 0 {
			return lo*64 + tz
		}
		w &= w - 1
	}
	return -1
}

type jserReader struct {
	r       *bufio.Reader
	handles []any
}

type jserClassDesc struct {
	name  string
	flags byte
}

func newJserReader(r io.Reader) (*jserReader, error) {
	jr := &jserReader{r: bufio.NewReaderSize(r, 1<<20)}
	m, err := jr.u16()
	if err != nil {
		return nil, err
	}
	v, err := jr.u16()
	if err != nil {
		return nil, err
	}
	if m != jserMagic || v != jserVersion {
		return nil, fmt.Errorf("bad java stream header: 0x%04x 0x%04x", m, v)
	}
	return jr, nil
}

func (jr *jserReader) alloc(v any) int {
	idx := len(jr.handles)
	jr.handles = append(jr.handles, v)
	return idx
}

func (jr *jserReader) ref(h uint32) (any, error) {
	idx := int(h - jserBaseHandle)
	if h < jserBaseHandle || idx < 0 || idx >= len(jr.handles) {
		return nil, fmt.Errorf("bad handle 0x%08x", h)
	}
	return jr.handles[idx], nil
}

func (jr *jserReader) u8() (byte, error) { return jr.r.ReadByte() }

func (jr *jserReader) full(p []byte) error {
	_, err := io.ReadFull(jr.r, p)
	return err
}

func (jr *jserReader) u16() (uint16, error) {
	var b [2]byte
	if err := jr.full(b[:]); err != nil {
		return 0, err
	}
	return binary.BigEndian.Uint16(b[:]), nil
}

func (jr *jserReader) u32() (uint32, error) {
	var b [4]byte
	if err := jr.full(b[:]); err != nil {
		return 0, err
	}
	return binary.BigEndian.Uint32(b[:]), nil
}

func (jr *jserReader) u64() (uint64, error) {
	var b [8]byte
	if err := jr.full(b[:]); err != nil {
		return 0, err
	}
	return binary.BigEndian.Uint64(b[:]), nil
}

func (jr *jserReader) utf() (string, error) {
	n, err := jr.u16()
	if err != nil {
		return "", err
	}
	buf := make([]byte, n)
	if err := jr.full(buf); err != nil {
		return "", err
	}
	return string(buf), nil
}

func (jr *jserReader) strObj() (string, error) {
	tc, err := jr.u8()
	if err != nil {
		return "", err
	}
	switch tc {
	case jserTCString:
		s, err := jr.utf()
		if err != nil {
			return "", err
		}
		jr.alloc(s)
		return s, nil
	case jserTCReference:
		h, err := jr.u32()
		if err != nil {
			return "", err
		}
		v, err := jr.ref(h)
		if err != nil {
			return "", err
		}
		return v.(string), nil
	default:
		return "", fmt.Errorf("unexpected str tc 0x%02x", tc)
	}
}

func (jr *jserReader) classDesc() (*jserClassDesc, error) {
	tc, err := jr.u8()
	if err != nil {
		return nil, err
	}
	switch tc {
	case jserTCNull:
		return nil, nil
	case jserTCReference:
		h, err := jr.u32()
		if err != nil {
			return nil, err
		}
		v, err := jr.ref(h)
		if err != nil {
			return nil, err
		}
		return v.(*jserClassDesc), nil
	case jserTCClassDesc:
		name, err := jr.utf()
		if err != nil {
			return nil, err
		}
		var suid [8]byte
		if err := jr.full(suid[:]); err != nil {
			return nil, err
		}
		flags, err := jr.u8()
		if err != nil {
			return nil, err
		}
		fc, err := jr.u16()
		if err != nil {
			return nil, err
		}
		cd := &jserClassDesc{name: name, flags: flags}
		jr.alloc(cd)
		for i := 0; i < int(fc); i++ {
			t, err := jr.u8()
			if err != nil {
				return nil, err
			}
			if _, err := jr.utf(); err != nil {
				return nil, err
			}
			if t == '[' || t == 'L' {
				if _, err := jr.strObj(); err != nil {
					return nil, err
				}
			}
		}
		end, err := jr.u8()
		if err != nil || end != jserTCEndBlockData {
			return nil, fmt.Errorf("bad classDesc end 0x%02x err=%v", end, err)
		}
		if _, err := jr.classDesc(); err != nil {
			return nil, err
		}
		return cd, nil
	default:
		return nil, fmt.Errorf("unexpected classDesc tc 0x%02x", tc)
	}
}

func (jr *jserReader) obj() (any, error) {
	tc, err := jr.u8()
	if err != nil {
		return nil, err
	}
	switch tc {
	case jserTCNull:
		return nil, nil
	case jserTCReference:
		h, err := jr.u32()
		if err != nil {
			return nil, err
		}
		return jr.ref(h)
	case jserTCArray:
		cd, err := jr.classDesc()
		if err != nil {
			return nil, err
		}
		hi := jr.alloc(nil)
		length, err := jr.u32()
		if err != nil {
			return nil, err
		}
		n := int(length)
		var arr any
		switch cd.name {
		case "[S":
			out := make([]int16, n)
			raw := make([]byte, n*2)
			if err := jr.full(raw); err != nil {
				return nil, err
			}
			for i := 0; i < n; i++ {
				out[i] = int16(binary.BigEndian.Uint16(raw[i*2:]))
			}
			arr = out
		case "[I":
			out := make([]int32, n)
			raw := make([]byte, n*4)
			if err := jr.full(raw); err != nil {
				return nil, err
			}
			for i := 0; i < n; i++ {
				out[i] = int32(binary.BigEndian.Uint32(raw[i*4:]))
			}
			arr = out
		case "[C":
			out := make([]uint16, n)
			raw := make([]byte, n*2)
			if err := jr.full(raw); err != nil {
				return nil, err
			}
			for i := 0; i < n; i++ {
				out[i] = binary.BigEndian.Uint16(raw[i*2:])
			}
			arr = out
		case "[J":
			out := make([]uint64, n)
			raw := make([]byte, n*8)
			if err := jr.full(raw); err != nil {
				return nil, err
			}
			for i := 0; i < n; i++ {
				out[i] = binary.BigEndian.Uint64(raw[i*8:])
			}
			arr = out
		default:
			return nil, fmt.Errorf("unsupported array %q", cd.name)
		}
		jr.handles[hi] = arr
		return arr, nil
	case jserTCObject:
		cd, err := jr.classDesc()
		if err != nil {
			return nil, err
		}
		if cd == nil || cd.name != "java.util.BitSet" {
			return nil, fmt.Errorf("unsupported object %v", cd)
		}
		hi := jr.alloc(nil)
		wAny, err := jr.obj()
		if err != nil {
			return nil, err
		}
		if cd.flags&jserSCWriteMethod != 0 {
			end, err := jr.u8()
			if err != nil || end != jserTCEndBlockData {
				return nil, fmt.Errorf("bad BitSet end 0x%02x err=%v", end, err)
			}
		}
		words, ok := wAny.([]uint64)
		if !ok {
			return nil, fmt.Errorf("unexpected BitSet words type %T", wAny)
		}
		bv := newJserBitVec(words)
		jr.handles[hi] = bv
		return bv, nil
	default:
		return nil, fmt.Errorf("unexpected obj tc 0x%02x", tc)
	}
}

func openJavaObjFile(path string, fn func(*jserReader) error) error {
	if strings.HasSuffix(strings.ToLower(path), ".zip") {
		zr, err := zip.OpenReader(path)
		if err != nil {
			return err
		}
		defer zr.Close()
		if len(zr.File) == 0 {
			return fmt.Errorf("empty zip: %s", path)
		}
		rc, err := zr.File[0].Open()
		if err != nil {
			return err
		}
		defer rc.Close()
		jr, err := newJserReader(rc)
		if err != nil {
			return err
		}
		return fn(jr)
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	jr, err := newJserReader(f)
	if err != nil {
		return err
	}
	return fn(jr)
}

// loudsAssetDict directly queries a Jasmine Android LOUDS dictionary triple without expanding it.
type loudsAssetDict struct {
	yomiLBS    *jserBitVec
	yomiLeaf   *jserBitVec
	yomiLabels []uint16
	yomiTerms  []int32

	tangoLBS    *jserBitVec
	tangoLabels []uint16

	posIdx  []int16
	costs   []int16
	nodeIDs []int32
	tokBits *jserBitVec

	leftIDs  []int16
	rightIDs []int16
}

func jserReadAs[T any](jr *jserReader, label string) (T, error) {
	var zero T
	v, err := jr.obj()
	if err != nil {
		return zero, err
	}
	typed, ok := v.(T)
	if !ok {
		return zero, fmt.Errorf("%s: expected %T, got %T", label, zero, v)
	}
	return typed, nil
}

func loadLoudsAssetDict(yomiPath, tangoPath, tokenPath string, leftIDs, rightIDs []int16) (*loudsAssetDict, error) {
	d := &loudsAssetDict{leftIDs: leftIDs, rightIDs: rightIDs}
	if err := openJavaObjFile(yomiPath, func(jr *jserReader) error {
		var err error
		if d.yomiLBS, err = jserReadAs[*jserBitVec](jr, "yomiLBS"); err != nil {
			return err
		}
		if d.yomiLeaf, err = jserReadAs[*jserBitVec](jr, "yomiLeaf"); err != nil {
			return err
		}
		if d.yomiLabels, err = jserReadAs[[]uint16](jr, "yomiLabels"); err != nil {
			return err
		}
		if d.yomiTerms, err = jserReadAs[[]int32](jr, "yomiTerms"); err != nil {
			return err
		}
		return nil
	}); err != nil {
		return nil, fmt.Errorf("load yomi %s: %w", yomiPath, err)
	}
	if err := openJavaObjFile(tangoPath, func(jr *jserReader) error {
		var err error
		if d.tangoLBS, err = jserReadAs[*jserBitVec](jr, "tangoLBS"); err != nil {
			return err
		}
		if _, err := jr.obj(); err != nil {
			return err
		}
		if d.tangoLabels, err = jserReadAs[[]uint16](jr, "tangoLabels"); err != nil {
			return err
		}
		return nil
	}); err != nil {
		return nil, fmt.Errorf("load tango %s: %w", tangoPath, err)
	}
	if err := openJavaObjFile(tokenPath, func(jr *jserReader) error {
		var err error
		if d.posIdx, err = jserReadAs[[]int16](jr, "posIdx"); err != nil {
			return err
		}
		if d.costs, err = jserReadAs[[]int16](jr, "costs"); err != nil {
			return err
		}
		if d.nodeIDs, err = jserReadAs[[]int32](jr, "nodeIDs"); err != nil {
			return err
		}
		if d.tokBits, err = jserReadAs[*jserBitVec](jr, "tokBits"); err != nil {
			return err
		}
		return nil
	}); err != nil {
		return nil, fmt.Errorf("load token %s: %w", tokenPath, err)
	}
	return d, nil
}

func (d *loudsAssetDict) decodeTango(nodeIndex int) string {
	var rev [64]uint16
	buf := rev[:0]
	cur := nodeIndex
	for {
		nid := d.tangoLBS.rank1(cur)
		if nid <= 1 {
			break
		}
		buf = append(buf, d.tangoLabels[nid])
		cur = d.tangoLBS.select1(d.tangoLBS.rank0(cur))
		if cur < 0 {
			break
		}
	}
	for i, j := 0, len(buf)-1; i < j; i, j = i+1, j-1 {
		buf[i], buf[j] = buf[j], buf[i]
	}
	return string(utf16.Decode(buf))
}

func hiraToKataStr(s string) string {
	return strings.Map(func(r rune) rune {
		if r >= 'ぁ' && r <= 'ゖ' {
			return r + 0x60
		}
		return r
	}, s)
}

// child finds a UTF-16 labelled edge. Position zero is the implicit root.
func (d *loudsAssetDict) child(pos int, unit uint16) int {
	for c := d.yomiLBS.select0(d.yomiLBS.rank1(pos)) + 1; c > 0 && d.yomiLBS.get(c); c++ {
		if d.yomiLabels[d.yomiLBS.rank1(c)] == unit {
			return c
		}
	}
	return -1
}

func (d *loudsAssetDict) advance(pos int, r rune) int {
	if r <= 0xffff {
		return d.child(pos, uint16(r))
	}
	a, b := utf16.EncodeRune(r)
	if pos = d.child(pos, uint16(a)); pos >= 0 {
		return d.child(pos, uint16(b))
	}
	return -1
}

// wordsAt decodes all dictionary entries at a terminal reading node.
func (d *loudsAssetDict) wordsAt(pos int, reading string, yield func(dictWord)) {
	leaf := d.yomiLeaf.rank1(pos) - 1
	if !d.yomiLeaf.get(pos) || leaf < 0 || leaf >= len(d.yomiTerms) {
		return
	}
	id := int(d.yomiTerms[leaf])
	first, last := d.tokBits.select0(id), d.tokBits.select0(id+1)
	if first < 0 || last <= first {
		return
	}
	for i, end := d.tokBits.rank1(first), d.tokBits.rank1(last); i < end; i++ {
		var surface string
		switch d.nodeIDs[i] {
		case -2:
			surface = reading
		case -1:
			surface = hiraToKataStr(reading)
		default:
			surface = d.decodeTango(int(d.nodeIDs[i]))
		}
		pi := d.posIdx[i]
		yield(dictWord{surface, d.leftIDs[pi], d.rightIDs[pi], d.costs[i]})
	}
}

func (d *loudsAssetDict) commonPrefixSearch(runes []rune, start int, fn func(length int, w dictWord)) bool {
	if d == nil {
		return false
	}
	pos, found := 0, false
	for i := start; i < len(runes); i++ {
		pos = d.advance(pos, runes[i])
		if pos < 0 {
			break
		}
		if d.yomiLeaf.get(pos) {
			found = true
			d.wordsAt(pos, string(runes[start:i+1]), func(w dictWord) { fn(i-start+1, w) })
		}
	}
	return found
}

// completions visits strict extensions of the observed reading up to the phone's UTF-16 lookahead.
func (d *loudsAssetDict) completions(prefix string, lookahead int, yield func(string, dictWord)) {
	pos := 0
	for _, r := range prefix {
		pos = d.advance(pos, r)
		if pos < 0 {
			return
		}
	}
	var visit func(int, []uint16)
	visit = func(parent int, suffix []uint16) {
		if len(suffix) == lookahead {
			return
		}
		for c := d.yomiLBS.select0(d.yomiLBS.rank1(parent)) + 1; c > 0 && d.yomiLBS.get(c); c++ {
			next := append(suffix, d.yomiLabels[d.yomiLBS.rank1(c)])
			if d.yomiLeaf.get(c) {
				reading := prefix + string(utf16.Decode(next))
				d.wordsAt(c, reading, func(w dictWord) { yield(reading, w) })
			}
			visit(c, next)
		}
	}
	visit(pos, make([]uint16, 0, lookahead))
}

// loadLatticeBuilderFromAssets loads system, sudachi, neologd, and symbol_lattice directly
// from Jasmine's Android assets directory for 100% parity with the Android IME.
func loadLatticeBuilderFromAssets(assetsDir string) (*latticeBuilder, error) {
	t0 := time.Now()
	var leftIDs, rightIDs []int16
	posPath := filepath.Join(assetsDir, "pos_table.dat")
	if err := openJavaObjFile(posPath, func(jr *jserReader) error {
		var err error
		if leftIDs, err = jserReadAs[[]int16](jr, "leftIDs"); err != nil {
			return err
		}
		if rightIDs, err = jserReadAs[[]int16](jr, "rightIDs"); err != nil {
			return err
		}
		return nil
	}); err != nil {
		return nil, fmt.Errorf("load %s: %w", posPath, err)
	}
	if len(leftIDs) != len(rightIDs) {
		return nil, fmt.Errorf("%s length mismatch: left=%d right=%d", posPath, len(leftIDs), len(rightIDs))
	}

	sysDict, err := loadLoudsAssetDict(
		filepath.Join(assetsDir, "system", "yomi.dat.zip"),
		filepath.Join(assetsDir, "system", "tango.dat.zip"),
		filepath.Join(assetsDir, "system", "token.dat.zip"),
		leftIDs, rightIDs,
	)
	if err != nil {
		return nil, err
	}

	lb := &latticeBuilder{sysAsset: sysDict}
	for _, spec := range [][2]string{{"sudachi", "sudachi"}, {"neologd", "neologd"}} {
		yp := filepath.Join(assetsDir, spec[0], "yomi_"+spec[1]+".dat.zip")
		if _, err := os.Stat(yp); err != nil {
			continue
		}
		d, err := loadLoudsAssetDict(
			yp,
			filepath.Join(assetsDir, spec[0], "tango_"+spec[1]+".dat.zip"),
			filepath.Join(assetsDir, spec[0], "token_"+spec[1]+".dat.zip"),
			leftIDs, rightIDs,
		)
		if err != nil {
			return nil, err
		}
		lb.extAssets = append(lb.extAssets, d)
	}

	symYomi := filepath.Join(assetsDir, "symbol_lattice", "yomi_symbol.dat")
	if _, err := os.Stat(symYomi); err == nil {
		d, err := loadLoudsAssetDict(
			symYomi,
			filepath.Join(assetsDir, "symbol_lattice", "tango_symbol.dat"),
			filepath.Join(assetsDir, "symbol_lattice", "token_symbol.dat"),
			leftIDs, rightIDs,
		)
		if err != nil {
			return nil, err
		}
		lb.symbolAsset = d
	}

	fmt.Printf("Loaded Android LOUDS assets from %s (ext=%d, symbol=%v) [%.2fs]\n",
		assetsDir, len(lb.extAssets), lb.symbolAsset != nil, time.Since(t0).Seconds())
	return lb, nil
}
