package main

// pack_v2_reader.go: Pack v2 (tongrams 型) の Go 側リーダー・強化版検証 (-verify)・Go->Kotlin 照合ベクタ出力。

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
)

type PackV2Reader struct {
	V          int
	N          int64
	CharTotal  int64
	CwordTotal int64
	BOS        int
	EOS       int
	Vecs      int
	Dim       int
	CountMode string
	W2VMode   string
	W2VWhich  string

	Vocab *VocabV2
	Uni   *UniV2
	DfDel *BlockSparseU64

	HasWng  bool
	W1Off   *EF
	W2ID    *PEF
	W2Cnt   *HuffCount
	W2Child *EF
	W3Base  *EF
	W3ID    *PEF
	W3Cnt   *HuffCount
	W2Lut   []int64
	W3Lut   []int64

	HasCwn   bool
	Cwn1     *BlockSparseU64
	Cw1Off   *EF
	Cw2ID    *PEF
	Cw2Cnt   *HuffCount
	Cw2Child *EF
	Cw3Base  *EF
	Cw3ID    *PEF
	Cw3Cnt   *HuffCount
	Cw2Lut   []int64
	Cw3Lut   []int64

	HasChr   bool
	Chars    []uint32
	CharMap  map[uint32]int
	C1Cnt    []uint64
	C1Child  *EF
	C2ID     *PEF
	C2Cnt    *HuffCount
	C2Child  *EF
	C3Base   *EF
	C3ID     *PEF
	C3Cnt    *HuffCount
	C3Child  *EF
	C4Base   *EF
	C4ID     *PEF
	C4Cnt    *HuffCount
	CharLut  []int64

	HasVec    bool
	VecNF4    []byte
	VecI8     []int8
	VecScale  []float32
	SymWeight []float32
	SymSign   []float32
}

func openPackV2(dir string) *PackV2Reader {
	meta := map[string]string{}
	data, err := os.ReadFile(filepath.Join(dir, "meta.txt"))
	check(err)
	for _, line := range strings.Split(string(data), "\n") {
		if k, v, ok := strings.Cut(strings.TrimSpace(line), "="); ok {
			meta[k] = v
		}
	}
	getI := func(k string) int64 {
		v, err := strconv.ParseInt(meta[k], 10, 64)
		check(err)
		return v
	}
	getIOpt := func(k string) int64 {
		s, ok := meta[k]
		if !ok || s == "" {
			return 0
		}
		v, err := strconv.ParseInt(s, 10, 64)
		check(err)
		return v
	}
	if getI("pack_version") != packVersion {
		panic("not Pack v2: " + dir)
	}
	r := &PackV2Reader{
		V:          int(getI("V")),
		N:          getI("N"),
		CharTotal:  getIOpt("char_total"),
		CwordTotal: getIOpt("cword_total"),
		Vecs:       int(getI("vecs")),
		Dim:        int(getI("dim")),
		CountMode:  meta["count_mode"],
		W2VMode:    meta["w2v_mode"],
		W2VWhich:   meta["w2v_which"],
	}
	r.BOS = r.V
	r.EOS = r.V + 1
	r.Vocab = readVocabV2(filepath.Join(dir, "vocab.fc"))
	r.Uni = readUniV2(filepath.Join(dir, "uni.v2"))
	r.DfDel = readBlockSparseU64(filepath.Join(dir, "df.v2"))
	r.loadWng(dir, getI)
	r.loadCwn(dir, getI)
	r.loadChr(dir, getI)
	r.loadVec(dir, getI)
	return r
}

func openPackV2Lazy(dir string) (*PackV2Reader, func(string) int64) {
	meta := map[string]string{}
	data, err := os.ReadFile(filepath.Join(dir, "meta.txt"))
	check(err)
	for _, line := range strings.Split(string(data), "\n") {
		if k, v, ok := strings.Cut(strings.TrimSpace(line), "="); ok {
			meta[k] = v
		}
	}
	getI := func(k string) int64 {
		v, err := strconv.ParseInt(meta[k], 10, 64)
		check(err)
		return v
	}
	getIOpt := func(k string) int64 {
		s, ok := meta[k]
		if !ok || s == "" {
			return 0
		}
		v, err := strconv.ParseInt(s, 10, 64)
		check(err)
		return v
	}
	if getI("pack_version") != packVersion {
		panic("not Pack v2: " + dir)
	}
	r := &PackV2Reader{
		V:          int(getI("V")),
		N:          getI("N"),
		CharTotal:  getIOpt("char_total"),
		CwordTotal: getIOpt("cword_total"),
		Vecs:       int(getI("vecs")),
		Dim:        int(getI("dim")),
		CountMode:  meta["count_mode"],
		W2VMode:    meta["w2v_mode"],
		W2VWhich:   meta["w2v_which"],
	}
	r.BOS = r.V
	r.EOS = r.V + 1
	r.Vocab = readVocabV2(filepath.Join(dir, "vocab.fc"))
	r.Uni = readUniV2(filepath.Join(dir, "uni.v2"))
	r.DfDel = readBlockSparseU64(filepath.Join(dir, "df.v2"))
	if fileExists(filepath.Join(dir, "cwn1.v2")) {
		r.HasCwn = true
		r.Cwn1 = readBlockSparseU64(filepath.Join(dir, "cwn1.v2"))
	}
	return r, getI
}

func (r *PackV2Reader) loadWng(dir string, getI func(string) int64) {
	if !fileExists(filepath.Join(dir, "w1.off.ef")) {
		return
	}
	r.HasWng = true
	r.W1Off = readEF(filepath.Join(dir, "w1.off.ef"))
	r.W2ID = readPEF(filepath.Join(dir, "w2.id.pef"))
	r.W2Cnt = readHuffCount(filepath.Join(dir, "w2.cnt"))
	r.W2Child = readEF(filepath.Join(dir, "w2.child.ef"))
	r.W3Base = readEF(filepath.Join(dir, "w3.base.ef"))
	r.W3ID = readPEF(filepath.Join(dir, "w3.id.pef"))
	r.W3Cnt = readHuffCount(filepath.Join(dir, "w3.cnt"))
	r.W2Lut = makePackSpec(r.CountMode, getI("log_max_w2")).LUT
	r.W3Lut = makePackSpec(r.CountMode, getI("log_max_w3")).LUT
}

func (r *PackV2Reader) unloadWng() {
	r.HasWng = false
	r.W1Off, r.W2ID, r.W2Cnt, r.W2Child = nil, nil, nil, nil
	r.W3Base, r.W3ID, r.W3Cnt = nil, nil, nil
	r.W2Lut, r.W3Lut = nil, nil
	runtime.GC()
}

func (r *PackV2Reader) loadCwn(dir string, getI func(string) int64) {
	if !fileExists(filepath.Join(dir, "cw1.off.ef")) {
		return
	}
	r.HasCwn = true
	if r.Cwn1 == nil {
		r.Cwn1 = readBlockSparseU64(filepath.Join(dir, "cwn1.v2"))
	}
	r.Cw1Off = readEF(filepath.Join(dir, "cw1.off.ef"))
	r.Cw2ID = readPEF(filepath.Join(dir, "cw2.id.pef"))
	r.Cw2Cnt = readHuffCount(filepath.Join(dir, "cw2.cnt"))
	r.Cw2Child = readEF(filepath.Join(dir, "cw2.child.ef"))
	r.Cw3Base = readEF(filepath.Join(dir, "cw3.base.ef"))
	r.Cw3ID = readPEF(filepath.Join(dir, "cw3.id.pef"))
	r.Cw3Cnt = readHuffCount(filepath.Join(dir, "cw3.cnt"))
	r.Cw2Lut = makePackSpec(r.CountMode, getI("log_max_cw2")).LUT
	r.Cw3Lut = makePackSpec(r.CountMode, getI("log_max_cw3")).LUT
}

func (r *PackV2Reader) unloadCwn() {
	r.Cw1Off, r.Cw2ID, r.Cw2Cnt, r.Cw2Child = nil, nil, nil, nil
	r.Cw3Base, r.Cw3ID, r.Cw3Cnt = nil, nil, nil
	r.Cw2Lut, r.Cw3Lut = nil, nil
	runtime.GC()
}

func (r *PackV2Reader) loadChr(dir string, getI func(string) int64) {
	if !fileExists(filepath.Join(dir, "chars.bin")) {
		return
	}
	r.HasChr = true
	r.Chars = readRaw[uint32](filepath.Join(dir, "chars.bin"))
	r.CharMap = make(map[uint32]int, len(r.Chars))
	for i, cp := range r.Chars {
		r.CharMap[cp] = i
	}
	r.C1Cnt = readRaw[uint64](filepath.Join(dir, "c1.cnt"))
	r.C1Child = readEF(filepath.Join(dir, "c1.child.ef"))
	r.C2ID = readPEF(filepath.Join(dir, "c2.id.pef"))
	r.C2Cnt = readHuffCount(filepath.Join(dir, "c2.cnt"))
	r.C2Child = readEF(filepath.Join(dir, "c2.child.ef"))
	r.C3Base = readEF(filepath.Join(dir, "c3.base.ef"))
	r.C3ID = readPEF(filepath.Join(dir, "c3.id.pef"))
	r.C3Cnt = readHuffCount(filepath.Join(dir, "c3.cnt"))
	r.C3Child = readEF(filepath.Join(dir, "c3.child.ef"))
	r.C4Base = readEF(filepath.Join(dir, "c4.base.ef"))
	r.C4ID = readPEF(filepath.Join(dir, "c4.id.pef"))
	r.C4Cnt = readHuffCount(filepath.Join(dir, "c4.cnt"))
	r.CharLut = makePackSpec(r.CountMode, getI("log_max_char")).LUT
}

func (r *PackV2Reader) unloadChr() {
	r.HasChr = false
	r.Chars, r.CharMap, r.C1Cnt = nil, nil, nil
	r.C1Child, r.C2ID, r.C2Cnt, r.C2Child = nil, nil, nil, nil
	r.C3Base, r.C3ID, r.C3Cnt, r.C3Child = nil, nil, nil, nil
	r.C4Base, r.C4ID, r.C4Cnt, r.CharLut = nil, nil, nil, nil
	runtime.GC()
}

func (r *PackV2Reader) loadVec(dir string, _ func(string) int64) {
	if !(r.Vecs > 0 && r.Dim > 0 && r.W2VWhich == "sym") {
		return
	}
	r.HasVec = true
	r.SymSign = readRaw[float32](filepath.Join(dir, "vec_sym.sign"))
	switch r.W2VMode {
	case "nf4":
		r.VecScale = readRaw[float32](filepath.Join(dir, "vec_in.scale"))
		r.VecNF4 = readRaw[byte](filepath.Join(dir, "vec_in.nf4"))
	case "svdp5_nf4":
		r.VecScale = readRaw[float32](filepath.Join(dir, "vec_in.scale"))
		r.VecNF4 = readRaw[byte](filepath.Join(dir, "vec_in.nf4"))
		r.SymWeight = loadSymWeightF32(filepath.Join(dir, "vec_sym.weight"), r.Dim)
	case "int8":
		r.VecScale = readRaw[float32](filepath.Join(dir, "vec_in.scale"))
		r.VecI8 = readRaw[int8](filepath.Join(dir, "vec_in.i8"))
	default:
		panic("Pack v2 unsupported w2v_mode: " + r.W2VMode)
	}
}

func (r *PackV2Reader) unloadVec() {
	r.HasVec = false
	r.SymSign, r.SymWeight, r.VecScale, r.VecNF4, r.VecI8 = nil, nil, nil, nil, nil
	runtime.GC()
}

func (r *PackV2Reader) UniAt(id int) int64 { return int64(r.Uni.Get(id)) }
func (r *PackV2Reader) DfAt(id int) int64  { return int64(r.Uni.Get(id) - r.DfDel.Get(id)) }
func (r *PackV2Reader) Cwn1At(id int) int64 {
	if !r.HasCwn || id < 0 {
		return 0
	}
	if id == r.BOS {
		return r.N
	}
	if id >= int(r.Cwn1.N) {
		return 0
	}
	return int64(r.Cwn1.Get(id))
}

func (r *PackV2Reader) w2PosAndRank(a, b int) (int64, uint64) {
	if a < 0 || b < 0 || a >= r.V+2 || b >= r.V+2 {
		return -1, 0
	}
	lo, hi := r.W1Off.GetPair(uint64(a))
	if lo >= hi {
		return -1, 0
	}
	pos := r.W2ID.Find(lo, hi, uint64(a)*uint64(r.V+2)+uint64(b))
	if pos < 0 {
		return -1, 0
	}
	return pos, uint64(pos) - lo
}

func (r *PackV2Reader) Bigram(a, b int) int64 {
	if !r.HasWng || a < 0 || b < 0 {
		return 0
	}
	if a == r.BOS && b == r.BOS {
		return r.N
	}
	p, _ := r.w2PosAndRank(a, b)
	if p < 0 {
		return 0
	}
	return r.W2Lut[r.W2Cnt.Get(uint64(p))]
}

func (r *PackV2Reader) Trigram(a, b, c int) int64 {
	if !r.HasWng || a < 0 || b < 0 || c < 0 {
		return 0
	}
	p, _ := r.w2PosAndRank(a, b)
	if p < 0 {
		return 0
	}
	lo, hi := r.W2Child.GetPair(uint64(p))
	if lo >= hi {
		return 0
	}
	bcPos, bcRank := r.w2PosAndRank(b, c)
	if bcPos < 0 {
		return 0
	}
	base := r.W3Base.Get(uint64(p))
	q := r.W3ID.Find(lo, hi, base+bcRank)
	if q < 0 {
		return 0
	}
	return r.W3Lut[r.W3Cnt.Get(uint64(q))]
}

func (r *PackV2Reader) cw2PosAndRank(a, b int) (int64, uint64) {
	if a < 0 || b < 0 || a >= r.V+2 || b >= r.V+2 {
		return -1, 0
	}
	lo, hi := r.Cw1Off.GetPair(uint64(a))
	if lo >= hi {
		return -1, 0
	}
	pos := r.Cw2ID.Find(lo, hi, uint64(a)*uint64(r.V+2)+uint64(b))
	if pos < 0 {
		return -1, 0
	}
	return pos, uint64(pos) - lo
}

func (r *PackV2Reader) Cwn2(a, b int) int64 {
	if !r.HasCwn || a < 0 || b < 0 {
		return 0
	}
	if a == r.BOS && b == r.BOS {
		return r.N
	}
	p, _ := r.cw2PosAndRank(a, b)
	if p < 0 {
		return 0
	}
	return r.Cw2Lut[r.Cw2Cnt.Get(uint64(p))]
}

func (r *PackV2Reader) Cwn3(a, b, c int) int64 {
	if !r.HasCwn || a < 0 || b < 0 || c < 0 {
		return 0
	}
	if a == r.BOS && b == r.BOS && c == r.BOS {
		return r.N
	}
	p, _ := r.cw2PosAndRank(a, b)
	if p < 0 {
		return 0
	}
	lo, hi := r.Cw2Child.GetPair(uint64(p))
	if lo >= hi {
		return 0
	}
	bcPos, bcRank := r.cw2PosAndRank(b, c)
	if bcPos < 0 {
		return 0
	}
	base := r.Cw3Base.Get(uint64(p))
	q := r.Cw3ID.Find(lo, hi, base+bcRank)
	if q < 0 {
		return 0
	}
	return r.Cw3Lut[r.Cw3Cnt.Get(uint64(q))]
}

func (r *PackV2Reader) c2PosAndRank(a, b int) (int64, uint64) {
	M := len(r.Chars)
	if a < 0 || b < 0 || a >= M || b >= M {
		return -1, 0
	}
	lo, hi := r.C1Child.GetPair(uint64(a))
	if lo >= hi {
		return -1, 0
	}
	pos := r.C2ID.Find(lo, hi, uint64(a)*uint64(M)+uint64(b))
	if pos < 0 {
		return -1, 0
	}
	return pos, uint64(pos) - lo
}

func (r *PackV2Reader) c3PosAndRank(a, b, c int) (int64, uint64) {
	p2, _ := r.c2PosAndRank(a, b)
	if p2 < 0 {
		return -1, 0
	}
	lo, hi := r.C2Child.GetPair(uint64(p2))
	if lo >= hi {
		return -1, 0
	}
	bcPos, bcRank := r.c2PosAndRank(b, c)
	if bcPos < 0 {
		return -1, 0
	}
	base := r.C3Base.Get(uint64(p2))
	pos := r.C3ID.Find(lo, hi, base+bcRank)
	if pos < 0 {
		return -1, 0
	}
	return pos, uint64(pos) - lo
}

func (r *PackV2Reader) CharCount(ids []int) int64 {
	if !r.HasChr || len(ids) == 0 || len(ids) > 4 {
		return 0
	}
	for _, x := range ids {
		if x < 0 || x >= len(r.Chars) {
			return 0
		}
	}
	switch len(ids) {
	case 1:
		return int64(r.C1Cnt[ids[0]])
	case 2:
		p2, _ := r.c2PosAndRank(ids[0], ids[1])
		if p2 < 0 {
			return 0
		}
		return r.CharLut[r.C2Cnt.Get(uint64(p2))]
	case 3:
		p3, _ := r.c3PosAndRank(ids[0], ids[1], ids[2])
		if p3 < 0 {
			return 0
		}
		return r.CharLut[r.C3Cnt.Get(uint64(p3))]
	case 4:
		p3, _ := r.c3PosAndRank(ids[0], ids[1], ids[2])
		if p3 < 0 {
			return 0
		}
		lo, hi := r.C3Child.GetPair(uint64(p3))
		if lo >= hi {
			return 0
		}
		bcdPos, bcdRank := r.c3PosAndRank(ids[1], ids[2], ids[3])
		if bcdPos < 0 {
			return 0
		}
		base := r.C4Base.Get(uint64(p3))
		p4 := r.C4ID.Find(lo, hi, base+bcdRank)
		if p4 < 0 {
			return 0
		}
		return r.CharLut[r.C4Cnt.Get(uint64(p4))]
	}
	return 0
}

// ---------------------------------------------------------------- 強化版 verify + Go->Kotlin テストベクタ出力

type packV2TestVectors struct {
	V         int              `json:"V"`
	N         int64            `json:"N"`
	Vecs      int              `json:"vecs"`
	Dim       int              `json:"dim"`
	Vocab     []tvVocab        `json:"vocab"`
	W2        []tvW2           `json:"w2"`
	W3        []tvW3           `json:"w3"`
	Cw2       []tvW2           `json:"cw2"`
	Cw3       []tvW3           `json:"cw3"`
	Chars     []tvChar         `json:"chars"`
	VecChecks []tvVecCheck     `json:"vec_checks"`
}

type tvVocab struct {
	Word string `json:"word"`
	Kind string `json:"kind"`
	Hit  bool   `json:"hit"`
	Uni  int64  `json:"uni"`
	Df   int64  `json:"df"`
	Cwn1 int64  `json:"cwn1"`
}

type tvW2 struct {
	A    string `json:"a"`
	B    string `json:"b"`
	Kind string `json:"kind"`
	Want int64  `json:"want"`
}

type tvW3 struct {
	A    string `json:"a"`
	B    string `json:"b"`
	C    string `json:"c"`
	Kind string `json:"kind"`
	Want int64  `json:"want"`
}

type tvChar struct {
	CPs  []uint32 `json:"cps"`
	Kind string   `json:"kind"`
	Want int64    `json:"want"`
}

type tvVecCheck struct {
	Word       string    `json:"word"`
	HasVec     bool      `json:"has_vec"`
	InRawHead  []float32 `json:"in_raw_head,omitempty"`
	OutRaw0    float32   `json:"out_raw_0"`
	OutRawLast float32   `json:"out_raw_last"`
}

func verifyPackV2All(
	in, cwnDir, sDir, out string,
	oldWords []string, oldToNew, newToOld []int,
	countMode, w2vMode, w2vWhich string,
	w2Phantoms, cw2Phantoms, c2Phantoms, c3Phantoms []uint64,
	dumpVecsPath string,
) {
	r, getI := openPackV2Lazy(out)
	V := r.V
	rng := rand.New(rand.NewSource(42))

	newWordOf := func(nid int) string {
		switch nid {
		case V:
			return "\x01BOS"
		case V + 1:
			return "\x01EOS"
		default:
			return oldWords[newToOld[nid]]
		}
	}

	tv := &packV2TestVectors{V: V, N: r.N, Vecs: r.Vecs, Dim: r.Dim}
	needTV := dumpVecsPath != ""

	// 1. Vocab + uni + df + cwn1 全数一致検証
	oldUni := readCountsI64(filepath.Join(in, "uni.npy"))
	oldDf := readCountsI64(filepath.Join(in, "df.npy"))
	var oldCwn1 []int64
	if r.HasCwn {
		oldCwn1 = readCountsI64(filepath.Join(cwnDir, "cwn1.npy"))
	}
	// 重複語がある場合は最後の新 ID を期待
	lastIDOfWord := make(map[string]int, V)
	for nid := 0; nid < V; nid++ {
		lastIDOfWord[oldWords[newToOld[nid]]] = nid
	}
	for nid := 0; nid < V; nid++ {
		w := oldWords[newToOld[nid]]
		gotID := r.Vocab.ID(w)
		if gotID != lastIDOfWord[w] {
			panic(fmt.Sprintf("verify vocab mismatch %q: got=%d want=%d", w, gotID, lastIDOfWord[w]))
		}
		if r.UniAt(nid) != oldUni[newToOld[nid]] {
			panic(fmt.Sprintf("verify uni mismatch nid=%d: got=%d want=%d", nid, r.UniAt(nid), oldUni[newToOld[nid]]))
		}
		if r.DfAt(nid) != oldDf[newToOld[nid]] {
			panic(fmt.Sprintf("verify df mismatch nid=%d: got=%d want=%d", nid, r.DfAt(nid), oldDf[newToOld[nid]]))
		}
		if r.HasCwn && newToOld[nid] < len(oldCwn1) {
			if r.Cwn1At(nid) != oldCwn1[newToOld[nid]] {
				panic(fmt.Sprintf("verify cwn1 mismatch nid=%d: got=%d want=%d", nid, r.Cwn1At(nid), oldCwn1[newToOld[nid]]))
			}
		}
	}
	// 不在語テスト
	absentWords := []string{"", "__absent_v2_0__", "存在しない未知語テストXYZ", "\uFFFF\uFFFE", "00000000000000000000"}
	for _, w := range absentWords {
		if _, ok := lastIDOfWord[w]; !ok {
			if r.Vocab.ID(w) != -1 {
				panic(fmt.Sprintf("verify absent vocab %q returned %d", w, r.Vocab.ID(w)))
			}
			if needTV {
				tv.Vocab = append(tv.Vocab, tvVocab{Word: w, Kind: "absent", Hit: false})
			}
		}
	}
	if needTV {
		// 境界・先頭・末尾・ブロック境界 (0,1,15,16,17,vecs-1,vecs,V-1) + ランダム 200 語
		picks := []int{0, 1, 15, 16, 17, 63, 64, 65, r.Vecs - 1, r.Vecs, V - 2, V - 1}
		for i := 0; i < 200; i++ {
			picks = append(picks, rng.Intn(V))
		}
		for _, nid := range picks {
			if nid < 0 || nid >= V {
				continue
			}
			w := oldWords[newToOld[nid]]
			id := r.Vocab.ID(w)
			tv.Vocab = append(tv.Vocab, tvVocab{Word: w, Kind: "present", Hit: true, Uni: r.UniAt(id), Df: r.DfAt(id), Cwn1: r.Cwn1At(id)})
		}
	}
	if r.HasCwn && len(oldCwn1) >= V+2 {
		if r.Cwn1At(V+1) != oldCwn1[V+1] {
			panic(fmt.Sprintf("verify cwn1 EOS mismatch: got=%d want=%d", r.Cwn1At(V+1), oldCwn1[V+1]))
		}
		if needTV {
			tv.Vocab = append(tv.Vocab, tvVocab{Word: "\x01EOS", Kind: "eos_cwn1", Hit: true, Cwn1: r.Cwn1At(V + 1)})
		}
	}
	fmt.Printf("[verify-v2] vocab+uni+df+cwn1 OK (V=%d)\n", V)

	newToOldFull := func(nid int) int {
		if nid < V {
			return newToOld[nid]
		}
		return nid // BOS=V, EOS=V+1
	}

	// 2. 語 / 内容語 N-gram 強化検証 (ストリーム全数一致 + phantom=0 + ReadAt 不在/境界, 省メモリ・並列高速化)
	verifyTree := func(label, biKP, biCP, triKP, triCP string, phantoms []uint64,
		lut2, lut3 []int64,
		get2 func(int, int) int64, get3 func(int, int, int) int64,
		emit2 func(tvW2), emit3 func(tvW3),
	) {
		spec2 := makePackSpec(countMode, lut2[len(lut2)-1])
		spec3 := makePackSpec(countMode, lut3[len(lut3)-1])

		workers := runtime.NumCPU()
		if workers > 16 {
			workers = 16
		}
		runPar := func(total int, fn func(lo, hi int)) {
			if total == 0 {
				return
			}
			var wg sync.WaitGroup
			chunk := (total + workers - 1) / workers
			for w := 0; w < workers; w++ {
				lo := w * chunk
				if lo >= total {
					break
				}
				hi := lo + chunk
				if hi > total {
					hi = total
				}
				wg.Add(1)
				go func(lo, hi int) {
					defer wg.Done()
					fn(lo, hi)
				}(lo, hi)
			}
			wg.Wait()
		}

		const sChunk = 4 << 20
		uBuf := make([]uint64, sChunk)
		iBuf := make([]int64, sChunk)
		rBuf1 := make([]byte, sChunk*8)
		rBuf2 := make([]byte, sChunk*8)

		// 2-gram 全数一致検証 (ストリーム + 並列)
		bkS := openPackNpyStream(biKP)
		bcS := openPackNpyStream(biCP)
		nBiTotal := bkS.n
		for {
			k1 := bkS.ReadU64(uBuf, rBuf1)
			k2 := bcS.ReadI64(iBuf, rBuf2)
			if k1 != k2 {
				panic("verify bi len mismatch")
			}
			if k1 == 0 {
				break
			}
			runPar(k1, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					k := uBuf[i]
					a := oldToNew[int(k>>shift)]
					b := oldToNew[int(k&idMask)]
					want := spec2.roundTrip(iBuf[i])
					if a == V && b == V {
						want = r.N
					}
					got := get2(a, b)
					if got != want {
						panic(fmt.Sprintf("verify %s2 mismatch (%d,%d): got=%d want=%d", label, a, b, got, want))
					}
				}
			})
		}
		bkS.Close()
		bcS.Close()

		// (BOS, BOS)
		if get2(V, V) != r.N {
			panic(fmt.Sprintf("verify %s2 (BOS,BOS) got=%d want=%d", label, get2(V, V), r.N))
		}
		// Phantom suffix / prefix 全数検証 (並列、必ず 0!)
		runPar(len(phantoms), func(lo, hi int) {
			for i := lo; i < hi; i++ {
				pk := phantoms[i]
				a := int(pk >> shift)
				b := int(pk & idMask)
				if got := get2(a, b); got != 0 {
					panic(fmt.Sprintf("verify %s2 phantom (%d,%d) returned %d != 0", label, a, b, got))
				}
			}
		})

		// 3-gram 全数一致検証 (ストリーム + 並列)
		tkS := openPackNpyStream(triKP)
		tcS := openPackNpyStream(triCP)
		nTriTotal := tkS.n
		for {
			k1 := tkS.ReadU64(uBuf, rBuf1)
			k2 := tcS.ReadI64(iBuf, rBuf2)
			if k1 != k2 {
				panic("verify tri len mismatch")
			}
			if k1 == 0 {
				break
			}
			runPar(k1, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					k := uBuf[i]
					a := oldToNew[int(k>>(2*shift))]
					b := oldToNew[int((k>>shift)&idMask)]
					c := oldToNew[int(k&idMask)]
					want := spec3.roundTrip(iBuf[i])
					got := get3(a, b, c)
					if got != want {
						panic(fmt.Sprintf("verify %s3 mismatch (%d,%d,%d): got=%d want=%d", label, a, b, c, got, want))
					}
				}
			})
		}
		tkS.Close()
		tcS.Close()

		biDS := openNpyDiskSearcher(biKP, biCP)
		defer biDS.Close()
		triDS := openNpyDiskSearcher(triKP, triCP)
		defer triDS.Close()

		biWant := func(a, b int) int64 {
			if a == V && b == V {
				return r.N
			}
			oldK := uint64(newToOldFull(a))<<shift | uint64(newToOldFull(b))
			if rawC, ok := biDS.Lookup(oldK); ok {
				return spec2.roundTrip(rawC)
			}
			return 0
		}
		triHas := func(a, b, c int) bool {
			oldK := uint64(newToOldFull(a))<<(2*shift) | uint64(newToOldFull(b))<<shift | uint64(newToOldFull(c))
			_, ok := triDS.Lookup(oldK)
			return ok
		}
		// ランダム不在キー検証 (各 2,000 件)
		abs2 := 0
		for tries := 0; abs2 < 2000 && tries < 20000; tries++ {
			a := rng.Intn(V + 2)
			b := rng.Intn(V + 2)
			if a == V && b == V {
				continue
			}
			if biWant(a, b) > 0 {
				continue
			}
			if got := get2(a, b); got != 0 {
				panic(fmt.Sprintf("verify %s2 absent (%d,%d) returned %d != 0", label, a, b, got))
			}
			if needTV && abs2 < 100 {
				emit2(tvW2{A: newWordOf(a), B: newWordOf(b), Kind: "absent", Want: 0})
			}
			abs2++
		}
		abs3 := 0
		for tries := 0; abs3 < 2000 && tries < 20000; tries++ {
			a := rng.Intn(V + 2)
			b := rng.Intn(V + 2)
			c := rng.Intn(V + 2)
			if a == V && b == V && c == V {
				continue
			}
			if triHas(a, b, c) {
				continue
			}
			if got := get3(a, b, c); got != 0 {
				panic(fmt.Sprintf("verify %s3 absent (%d,%d,%d) returned %d != 0", label, a, b, c, got))
			}
			if needTV && abs3 < 100 {
				emit3(tvW3{A: newWordOf(a), B: newWordOf(b), C: newWordOf(c), Kind: "absent", Want: 0})
			}
			abs3++
		}
		// 隣接・境界キー検証 (格納済みキーの ±1 ID を照会)
		nBiCheck := min(500, int(nBiTotal))
		for i := 0; i < nBiCheck; i++ {
			idx := int64(i)
			if i >= 200 {
				idx = rng.Int63n(nBiTotal)
			}
			rk := biDS.KeyAt(idx)
			a := oldToNew[int(rk>>shift)]
			b := oldToNew[int(rk&idMask)]
			for _, db := range []int{-1, 0, 1} {
				nb := b + db
				if nb < 0 || nb >= V+2 || (a == V && nb == V) {
					continue
				}
				want := biWant(a, nb)
				got := get2(a, nb)
				if got != want {
					panic(fmt.Sprintf("verify %s2 adj (%d,%d) got=%d want=%d", label, a, nb, got, want))
				}
				if needTV && i < 60 {
					kind := "present"
					if want == 0 {
						kind = "adj_absent"
					}
					emit2(tvW2{A: newWordOf(a), B: newWordOf(nb), Kind: kind, Want: want})
				}
			}
		}
		nTriCheck := min(500, int(nTriTotal))
		for i := 0; i < nTriCheck; i++ {
			idx := int64(i)
			if i >= 200 {
				idx = rng.Int63n(nTriTotal)
			}
			rk := triDS.KeyAt(idx)
			rc := triDS.CntAt(idx)
			a := oldToNew[int(rk>>(2*shift))]
			b := oldToNew[int((rk>>shift)&idMask)]
			c := oldToNew[int(rk&idMask)]
			for _, dc := range []int{-1, 0, 1} {
				nc := c + dc
				if nc < 0 || nc >= V+2 {
					continue
				}
				got := get3(a, b, nc)
				if dc == 0 {
					want := spec3.roundTrip(rc)
					if got != want {
						panic(fmt.Sprintf("verify %s3 hit mismatch", label))
					}
				} else if !triHas(a, b, nc) && got != 0 {
					panic(fmt.Sprintf("verify %s3 adj absent (%d,%d,%d) got=%d", label, a, b, nc, got))
				}
				if needTV && i < 60 {
					kind := "present"
					if got == 0 {
						kind = "adj_absent"
					}
					emit3(tvW3{A: newWordOf(a), B: newWordOf(b), C: newWordOf(nc), Kind: kind, Want: got})
				}
			}
		}
		if needTV {
			for i := 0; i < min(100, len(phantoms)); i++ {
				pk := phantoms[i]
				emit2(tvW2{A: newWordOf(int(pk >> shift)), B: newWordOf(int(pk & idMask)), Kind: "phantom", Want: 0})
			}
		}
		fmt.Printf("[verify-v2] %s OK (bi=%d phantom=%d tri=%d absent_checked=%d/%d)\n",
			label, nBiTotal, len(phantoms), nTriTotal, abs2, abs3)
	}

	if fileExists(filepath.Join(out, "w1.off.ef")) {
		r.loadWng(out, getI)
		verifyTree("w",
			filepath.Join(in, "bigram_keys.npy"), filepath.Join(in, "bigram_counts.npy"),
			filepath.Join(in, "trigram_keys.npy"), filepath.Join(in, "trigram_counts.npy"),
			w2Phantoms, r.W2Lut, r.W3Lut, r.Bigram, r.Trigram,
			func(x tvW2) { tv.W2 = append(tv.W2, x) },
			func(x tvW3) { tv.W3 = append(tv.W3, x) },
		)
		r.unloadWng()
	}
	if fileExists(filepath.Join(out, "cw1.off.ef")) {
		r.loadCwn(out, getI)
		verifyTree("cw",
			filepath.Join(cwnDir, "cwn2_keys.npy"), filepath.Join(cwnDir, "cwn2_counts.npy"),
			filepath.Join(cwnDir, "cwn3_keys.npy"), filepath.Join(cwnDir, "cwn3_counts.npy"),
			cw2Phantoms, r.Cw2Lut, r.Cw3Lut, r.Cwn2, r.Cwn3,
			func(x tvW2) { tv.Cw2 = append(tv.Cw2, x) },
			func(x tvW3) { tv.Cw3 = append(tv.Cw3, x) },
		)
		r.unloadCwn()
	}

	// 3. 文字 N-gram 強化検証 (オンデマンドロード + ストリーム全数一致 + 非ゼロ総数一致 + phantom=0 + ReadAt 不在)
	if fileExists(filepath.Join(out, "chars.bin")) && fileExists(filepath.Join(in, "char_keys.npy")) {
		r.loadChr(out, getI)
		specCh := makePackSpec(countMode, r.CharLut[len(r.CharLut)-1])
		M := len(r.Chars)
		revKP := filepath.Join(in, "char_rev_keys.npy")
		revCP := filepath.Join(in, "char_rev_counts.npy")
		var checked int64
		var apiVerified int64

		if fileExists(revKP) && fileExists(revCP) {
			cm := loadCharIDMapper(filepath.Join(in, "chars_map.bin"))
			allRunes := cm.snapshotRunes()
			oldToNewCh := make([]int, len(allRunes))
			for i := range oldToNewCh {
				oldToNewCh[i] = -1
				if nid, ok := r.CharMap[uint32(allRunes[i])]; ok {
					oldToNewCh[i] = nid
				}
			}
			const sChunk = 4 << 20
			uBuf := make([]uint64, sChunk)
			iBuf := make([]int64, sChunk)
			rBuf1 := make([]byte, sChunk*8)
			rBuf2 := make([]byte, sChunk*8)
			ks := openPackNpyStream(revKP)
			cs := openPackNpyStream(revCP)
			totalRev := ks.n
			workers := runtime.NumCPU()
			if workers > 16 {
				workers = 16
			}
			var tvMu sync.Mutex
			for {
				k1 := ks.ReadU64(uBuf, rBuf1)
				k2 := cs.ReadI64(iBuf, rBuf2)
				if k1 != k2 {
					panic("verify char_rev len mismatch")
				}
				if k1 == 0 {
					break
				}
				var wg sync.WaitGroup
				part := (k1 + workers - 1) / workers
				for w := 0; w < workers; w++ {
					lo := w * part
					if lo >= k1 {
						break
					}
					hi := lo + part
					if hi > k1 {
						hi = k1
					}
					wg.Add(1)
					go func(lo, hi int) {
						defer wg.Done()
						var ids [4]int
						for i := lo; i < hi; i++ {
							k := uBuf[i]
							n := charRevOrder(k)
							for p := 0; p < n; p++ {
								oid := int((k >> uint(48-16*p)) & 0xFFFF)
								ids[p] = oldToNewCh[oid]
							}
							want := iBuf[i]
							if n > 1 {
								want = specCh.roundTrip(want)
							}
							got := r.CharCount(ids[:n])
							if got != want {
								panic(fmt.Sprintf("verify-v2 CharCount mismatch len=%d ids=%v got=%d want=%d", n, ids[:n], got, want))
							}
							if needTV && i < lo+8 {
								tvMu.Lock()
								if len(tv.Chars) < 250 {
									cps := make([]uint32, n)
									for p := 0; p < n; p++ {
										cps[p] = r.Chars[ids[p]]
									}
									tv.Chars = append(tv.Chars, tvChar{CPs: cps, Kind: "present", Want: want})
								}
								tvMu.Unlock()
							}
						}
					}(lo, hi)
				}
				wg.Wait()
				checked += int64(k1)
				apiVerified += int64(k1)
			}
			ks.Close()
			cs.Close()

			// パック内の非ゼロエントリ総数が元ファイルと厳密一致することを確認 (偽陽性 0 件証明)
			var packNonZero int64
			for a := 0; a < M; a++ {
				if r.C1Cnt[a] > 0 {
					packNonZero++
				}
			}
			for i := uint64(0); i < r.C2Cnt.N; i++ {
				if r.C2Cnt.Get(i) > 0 {
					packNonZero++
				}
			}
			for i := uint64(0); i < r.C3Cnt.N; i++ {
				if r.C3Cnt.Get(i) > 0 {
					packNonZero++
				}
			}
			for i := uint64(0); i < r.C4Cnt.N; i++ {
				if r.C4Cnt.Get(i) > 0 {
					packNonZero++
				}
			}
			if packNonZero != totalRev {
				panic(fmt.Sprintf("verify-v2 chars nonZero=%d != char_rev=%d", packNonZero, totalRev))
			}
		} else {
			ck := asSlice[uint64](mmapNpy(filepath.Join(in, "char_keys.npy")), "<u8")
			cc := readCountsI64(filepath.Join(in, "char_counts.npy"))
			checkWalk := func(ids []int, got int64, isC1 bool) {
				if got == 0 {
					return
				}
				codes := make([]uint64, len(ids))
				for i, id := range ids {
					codes[i] = uint64(r.Chars[id])
				}
				orig := lookup(ck, cc, charHash(codes))
				want := orig
				if !isC1 {
					want = specCh.roundTrip(orig)
				}
				if got != want {
					panic(fmt.Sprintf("verify-v2 char mismatch len=%d ids=%v got=%d want=%d", len(ids), ids, got, want))
				}
				if checked < 2000 || checked%977 == 0 {
					if apiGot := r.CharCount(ids); apiGot != want {
						panic(fmt.Sprintf("verify-v2 CharCount API mismatch ids=%v apiGot=%d want=%d", ids, apiGot, want))
					}
					apiVerified++
					if needTV && len(tv.Chars) < 250 {
						cps := make([]uint32, len(ids))
						for i, id := range ids {
							cps[i] = r.Chars[id]
						}
						tv.Chars = append(tv.Chars, tvChar{CPs: cps, Kind: "present", Want: want})
					}
				}
				checked++
			}
			for a := 0; a < M; a++ {
				if r.C1Cnt[a] > 0 {
					checkWalk([]int{a}, int64(r.C1Cnt[a]), true)
				}
				lo2, hi2 := r.C1Child.GetPair(uint64(a))
				base2 := uint64(a) * uint64(M)
				for p2 := lo2; p2 < hi2; p2++ {
					b := int(r.C2ID.Get(p2) - base2)
					cnt2 := r.CharLut[r.C2Cnt.Get(p2)]
					checkWalk([]int{a, b}, cnt2, false)
					lo3, hi3 := r.C2Child.GetPair(p2)
					if lo3 < hi3 {
						b3 := r.C3Base.Get(p2)
						blo2, _ := r.C1Child.GetPair(uint64(b))
						bBase2 := uint64(b) * uint64(M)
						for p3 := lo3; p3 < hi3; p3++ {
							rank3 := r.C3ID.Get(p3) - b3
							c := int(r.C2ID.Get(blo2+rank3) - bBase2)
							cnt3 := r.CharLut[r.C3Cnt.Get(p3)]
							checkWalk([]int{a, b, c}, cnt3, false)
							lo4, hi4 := r.C3Child.GetPair(p3)
							if lo4 < hi4 {
								b4 := r.C4Base.Get(p3)
								bcPos := blo2 + rank3
								bclo3, _ := r.C2Child.GetPair(bcPos)
								bcBase3 := r.C3Base.Get(bcPos)
								clo2, _ := r.C1Child.GetPair(uint64(c))
								cBase2 := uint64(c) * uint64(M)
								for p4 := lo4; p4 < hi4; p4++ {
									rank4 := r.C4ID.Get(p4) - b4
									c3Rank := r.C3ID.Get(bclo3+rank4) - bcBase3
									d := int(r.C2ID.Get(clo2+c3Rank) - cBase2)
									cnt4 := r.CharLut[r.C4Cnt.Get(p4)]
									checkWalk([]int{a, b, c, d}, cnt4, false)
								}
							}
						}
					}
				}
			}
			if int(checked) != len(ck) {
				panic(fmt.Sprintf("verify-v2 chars count mismatch: checked=%d != char_keys=%d", checked, len(ck)))
			}
		}

		// Phantom c2/c3 全件検証 (必ず 0!)
		for i, pk := range c2Phantoms {
			a, b := int(pk>>48), int((pk>>32)&0xFFFF)
			if got := r.CharCount([]int{a, b}); got != 0 {
				panic(fmt.Sprintf("verify-v2 c2 phantom (%d,%d) got=%d != 0", a, b, got))
			}
			if needTV && i < 80 {
				tv.Chars = append(tv.Chars, tvChar{CPs: []uint32{r.Chars[a], r.Chars[b]}, Kind: "phantom_c2", Want: 0})
			}
		}
		for i, pk := range c3Phantoms {
			a, b, c := int(pk>>48), int((pk>>32)&0xFFFF), int((pk>>16)&0xFFFF)
			if got := r.CharCount([]int{a, b, c}); got != 0 {
				panic(fmt.Sprintf("verify-v2 c3 phantom (%d,%d,%d) got=%d != 0", a, b, c, got))
			}
			if needTV && i < 80 {
				tv.Chars = append(tv.Chars, tvChar{CPs: []uint32{r.Chars[a], r.Chars[b], r.Chars[c]}, Kind: "phantom_c3", Want: 0})
			}
		}
		// ランダム不在文字 N-gram (2,3,4-gram 各 2,000 件, ReadAt メモリ 0B)
		chDS := openNpyDiskSearcher(filepath.Join(in, "char_keys.npy"), filepath.Join(in, "char_counts.npy"))
		for n := 2; n <= 4; n++ {
			absN := 0
			for tries := 0; absN < 2000 && tries < 20000; tries++ {
				ids := make([]int, n)
				codes := make([]uint64, n)
				for k := 0; k < n; k++ {
					ids[k] = rng.Intn(M)
					codes[k] = uint64(r.Chars[ids[k]])
				}
				if _, ok := chDS.Lookup(charHash(codes)); ok {
					continue
				}
				if got := r.CharCount(ids); got != 0 {
					panic(fmt.Sprintf("verify-v2 c%d absent %v got=%d != 0", n, ids, got))
				}
				if needTV && absN < 50 {
					cps := make([]uint32, n)
					for k := 0; k < n; k++ {
						cps[k] = r.Chars[ids[k]]
					}
					tv.Chars = append(tv.Chars, tvChar{CPs: cps, Kind: fmt.Sprintf("absent_c%d", n), Want: 0})
				}
				absN++
			}
		}
		chDS.Close()
		fmt.Printf("[verify-v2] chars OK (entries=%d api_checked=%d phantom_c2=%d phantom_c3=%d)\n",
			checked, apiVerified, len(c2Phantoms), len(c3Phantoms))
		r.unloadChr()
	}

	// 4. Word2Vec 検証 (vec_in + vec_sym.sign [+ vec_sym.weight]、vec.row 不在確認)
	r.loadVec(out, getI)
	defer r.unloadVec()
	if r.HasVec {
		if fileExists(filepath.Join(out, "vec.row")) {
			panic("verify-v2: unexpected vec.row in Pack v2")
		}
		vIn, _ := loadVectorsOpt(filepath.Join(sDir, "vectors.tsv"), 0, nil, nil)
		wantSign := loadSymSignF32(filepath.Join(sDir, "w2v_sym_sign.f32"), r.Dim)
		for i := range wantSign {
			if math.Float32bits(r.SymSign[i]) != math.Float32bits(wantSign[i]) {
				panic(fmt.Sprintf("verify-v2: vec_sym.sign mismatch at %d", i))
			}
		}
		if len(r.VecScale) != r.Vecs {
			panic(fmt.Sprintf("verify-v2: scale len %d != vecs %d", len(r.VecScale), r.Vecs))
		}
		var wantWeight []float32
		if r.W2VMode == "svdp5_nf4" {
			weightPath := filepath.Join(sDir, "w2v_sym_weight.f32")
			if fileExists(weightPath) {
				wantWeight = loadSymWeightF32(weightPath, r.Dim)
			} else {
				vecRowOld := make([]int, V)
				for i := range vecRowOld {
					vecRowOld[i] = -1
				}
				for nid := 0; nid < r.Vecs; nid++ {
					oid := newToOld[nid]
					origRow, ok := vIn.index[oldWords[oid]]
					if !ok {
						panic("verify-v2: seg0 word missing in vectors.tsv: " + oldWords[oid])
					}
					vecRowOld[oid] = origRow
				}
				wantWeight = computeSvdP5Weight(vIn, newToOld[:r.Vecs], vecRowOld)
			}
			for i := range wantWeight {
				if math.Float32bits(r.SymWeight[i]) != math.Float32bits(wantWeight[i]) {
					panic(fmt.Sprintf("verify-v2: vec_sym.weight mismatch at %d", i))
				}
			}
		}
		for nid := 0; nid < r.Vecs; nid++ {
			w := oldWords[newToOld[nid]]
			origRow, ok := vIn.index[w]
			if !ok {
				panic("verify-v2: seg0 word missing in vectors.tsv: " + w)
			}
			src := vIn.mat[origRow*r.Dim : (origRow+1)*r.Dim]
			var amax float32
			if r.W2VMode == "svdp5_nf4" {
				for j, x := range src {
					zj := x / r.SymWeight[j]
					if ax := float32(math.Abs(float64(zj))); ax > amax {
						amax = ax
					}
				}
			} else {
				for _, x := range src {
					if ax := float32(math.Abs(float64(x))); ax > amax {
						amax = ax
					}
				}
			}
			if math.Float32bits(r.VecScale[nid]) != math.Float32bits(amax) {
				panic(fmt.Sprintf("verify-v2: scale mismatch nid=%d", nid))
			}
		}
		if needTV {
			picks := []int{0, 1, 100, r.Vecs - 1, r.Vecs, V - 1}
			for _, nid := range picks {
				if nid < 0 || nid >= V {
					continue
				}
				w := oldWords[newToOld[nid]]
				if nid >= r.Vecs {
					tv.VecChecks = append(tv.VecChecks, tvVecCheck{Word: w, HasVec: false})
					continue
				}
				raw := r.DecodeVecRaw(nid, false)
				tv.VecChecks = append(tv.VecChecks, tvVecCheck{
					Word:       w,
					HasVec:     true,
					InRawHead:  raw[:4],
					OutRaw0:    raw[0] * r.SymSign[0],
					OutRawLast: raw[r.Dim-1] * r.SymSign[r.Dim-1],
				})
			}
		}
		fmt.Printf("[verify-v2] w2v OK (vecs=%d dim=%d mode=%s no vec.row)\n", r.Vecs, r.Dim, r.W2VMode)
	}

	if needTV {
		check(os.MkdirAll(filepath.Dir(dumpVecsPath), 0o755))
		b, err := json.MarshalIndent(tv, "", " ")
		check(err)
		check(os.WriteFile(dumpVecsPath, b, 0o644))
		fmt.Printf("[verify-v2] dumped Kotlin test vectors -> %s (vocab=%d w2=%d w3=%d cw2=%d cw3=%d chars=%d vec=%d)\n",
			dumpVecsPath, len(tv.Vocab), len(tv.W2), len(tv.W3), len(tv.Cw2), len(tv.Cw3), len(tv.Chars), len(tv.VecChecks))
	}
}
