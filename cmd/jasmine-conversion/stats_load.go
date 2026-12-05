package main

// 特徴の計算で引く表 (tools/kkc_draft.py の Stats、Own、Vectors と kkc_draft_ngram.py の NGrams)。

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"unicode/utf8"
)

const (
	maxCandidates = 20 // JasmineConversionSampleTest と同じ
	maxContext    = 32 // 左文脈の内容語は近い方から 32 語まで
	segMaxLen     = 16
	backoff       = -0.916290731874155 // log(0.4)
	floorLP       = -23.025850929940457 // log(1e-10)
)

type Stats struct {
	words            []string
	id               map[string]int32
	V                int
	BOS, EOS         int
	uni, df          []int64
	isContent        []bool // V + 2
	bk               []uint64
	bc               []int32
	bc64             []int64
	bkFallback       []uint64
	bcFallback       []int32
	bc64Fallback     []int64
	biHash           *flatHashU64
	biQuant          *logQSpec
	pk               []uint64
	pc               []int32
	pc64             []int64
	pkFallback       []uint64
	pcFallback       []int32
	pc64Fallback     []int64
	pairHash         *flatHashU64
	pairQuant        *logQSpec
	prob8Mode        bool
	N                int64
	own              map[string][]string
	segCost          map[string]float64
	uniTotal         float64
	unkCost          float64
	packV2           *PackV2Reader
	ng               *NGrams
	vec              *Vectors
	vecOut           *Vectors
	conn             *matrix // 連接行列 (draft/connection.bin、格子の書き出しが書く)
	cwng             *CWordNGrams
	cwSeg            *cwordSegModel
	col              *keyCollector
	mask             *attrMask
}

func init() {
	// 定数は Python と同じ値を math から作る (書いた数字の丸めの違いを避ける)
	if backoff != math.Log(0.4) || floorLP != math.Log(1e-10) {
		panic("constants")
	}
}

func parseSummaryVectors(sDir string) int {
	b, err := os.ReadFile(filepath.Join(sDir, "summary.txt"))
	if err != nil {
		return 0
	}
	s := string(b)
	idx := strings.Index(s, "vectors=")
	if idx < 0 {
		return 0
	}
	tok := strings.Fields(s[idx+len("vectors="):])[0]
	n, err := strconv.Atoi(tok)
	if err != nil || n < 0 {
		return 0
	}
	return n
}

func loadStats() *Stats {
	st := &Stats{}
	st.words, _ = loadVocab()
	st.V = len(st.words)
	st.BOS, st.EOS = st.V, st.V+1
	if st.V+2 >= (1 << shift) {
		panic(fmt.Sprintf("vocab overflow: V+2=%d >= 1<<%d", st.V+2, shift))
	}
	st.id = make(map[string]int32, st.V)
	for i, w := range st.words {
		st.id[w] = int32(i)
	}
	td := tablesDir()
	st.uni = asSlice[int64](readNpy(filepath.Join(td, "uni.npy")), "<i8")
	st.df = asSlice[int64](readNpy(filepath.Join(td, "df.npy")), "<i8")
	c := asSlice[bool](readNpy(filepath.Join(td, "content.npy")), "|b1")
	st.isContent = append(append([]bool{}, c...), false, false)
	st.bk = asSlice[uint64](mmapNpy(filepath.Join(td, "bigram_keys.npy")), "<u8")
	bca := mmapNpy(filepath.Join(td, "bigram_counts.npy"))
	if bca.descr == "<i8" {
		st.bc64 = asSlice[int64](bca, "<i8")
	} else {
		st.bc = asSlice[int32](bca, "<i4")
	}
	st.pk = asSlice[uint64](mmapNpy(filepath.Join(td, "pair_keys.npy")), "<u8")
	pca := mmapNpy(filepath.Join(td, "pair_counts.npy"))
	if pca.descr == "<i8" {
		st.pc64 = asSlice[int64](pca, "<i8")
	} else {
		st.pc = asSlice[int32](pca, "<i4")
	}
	sum, err := os.ReadFile(filepath.Join(td, "summary.txt"))
	check(err)
	ns := strings.Fields(strings.SplitN(string(sum), "sentences=", 2)[1])[0]
	st.N, err = strconv.ParseInt(ns, 10, 64)
	check(err)
	st.own = map[string][]string{}
	forJSONL(filepath.Join(td, "own.jsonl"), func(b []byte) {
		var r struct {
			ID    string   `json:"id"`
			Words []string `json:"words"`
		}
		check(jsonUnmarshal(b, &r))
		st.own[r.ID] = r.Words
	})
	var total float64
	for _, u := range st.uni[:st.V] {
		total += float64(u)
	}
	st.segCost = make(map[string]float64, st.V)
	for i, w := range st.words {
		if st.uni[i] > 0 && w != "<X>" {
			st.segCost[w] = -math.Log(float64(st.uni[i]) / total)
		}
	}
	st.unkCost = -math.Log(0.1 / total)
	if _, err := os.Stat(filepath.Join(td, "char_total.txt")); err == nil {
		st.ng = loadNGrams(st, td)
	}
	st.conn = loadMatrix()
	expVecN := parseSummaryVectors(statsDir())
	if _, err := os.Stat(filepath.Join(statsDir(), "vectors.tsv")); err == nil {
		var vecWords []string
		st.vec, vecWords = loadVectorsOpt(filepath.Join(statsDir(), "vectors.tsv"), expVecN, nil, nil)
		runtime.GC()
		if os.Getenv("KKC_NO_W2V_OUT") != "1" {
			if _, err := os.Stat(filepath.Join(statsDir(), "vectors_out.tsv")); err == nil {
				st.vecOut, _ = loadVectorsOpt(filepath.Join(statsDir(), "vectors_out.tsv"), len(vecWords), st.vec.index, vecWords)
				runtime.GC()
			}
		}
		vecWords = nil
	}
	if cd := cwordTablesDir(); cd != "" {
		st.cwng = loadCWordNGrams(cd)
		st.cwSeg = loadCwordSegModel(statsDir())
	}
	return st
}

func loadCWordOnlyStats() *Stats {
	cd := cwordTablesDir()
	if cd == "" {
		panic("tables_cword not found")
	}
	return &Stats{
		cwng:  loadCWordNGrams(cd),
		cwSeg: loadCwordSegModel(statsDir()),
	}
}

func forJSONL(path string, fn func([]byte)) {
	f, err := os.Open(path)
	check(err)
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<28)
	for sc.Scan() {
		fn(sc.Bytes())
	}
	check(sc.Err())
}

// idOf: 表記 → 語の番号 (数字は 0 にまとめて引く)。なければ -1。
func (st *Stats) idOf(w string) int {
	if st.packV2 != nil {
		return st.packV2.Vocab.ID(numClass(w))
	}
	if i, ok := st.id[numClass(w)]; ok {
		return int(i)
	}
	return -1
}

func (st *Stats) segCostOf(w string) (float64, bool) {
	if st.packV2 != nil {
		if w == "<X>" {
			return 0, false
		}
		id := st.packV2.Vocab.ID(w)
		if id < 0 {
			return 0, false
		}
		u := st.uni[id]
		if u <= 0 {
			return 0, false
		}
		return -math.Log(float64(u) / st.uniTotal), true
	}
	c, ok := st.segCost[w]
	return c, ok
}

func lookup[T int32 | int64](keys []uint64, counts []T, key uint64) int64 {
	lo, hi := 0, len(keys)
	for lo < hi {
		m := int(uint(lo+hi) >> 1)
		if keys[m] < key {
			lo = m + 1
		} else {
			hi = m
		}
	}
	if lo < len(keys) && keys[lo] == key {
		return int64(counts[lo])
	}
	return 0
}

func lookupCacheOrFallback(
	ck []uint64, cc64 []int64, cc32 []int32,
	hasFallback bool, fk []uint64, fc64 []int64, fc32 []int32,
	q *log8Spec, unquantSet map[uint64]bool, key uint64,
) int64 {
	lo, hi := 0, len(ck)
	for lo < hi {
		m := int(uint(lo+hi) >> 1)
		if ck[m] < key {
			lo = m + 1
		} else {
			hi = m
		}
	}
	if lo < len(ck) && ck[lo] == key {
		if cc64 != nil {
			return cc64[lo]
		}
		return int64(cc32[lo])
	}
	if !hasFallback {
		return 0
	}
	var c int64
	if fc64 != nil {
		c = lookup(fk, fc64, key)
	} else {
		c = lookup(fk, fc32, key)
	}
	if c > 0 && q != nil && (unquantSet == nil || !unquantSet[key]) {
		c = q.roundTrip(c)
	}
	return c
}

func (st *Stats) bigram(a, b int) int64 {
	if a < 0 || b < 0 {
		return 0
	}
	k := uint64(a)<<shift | uint64(b)
	if st.col != nil {
		st.col.addBi(k)
		return 0
	}
	if st.mask != nil && st.mask.biOn && k == st.mask.biKey {
		return 0
	}
	if st.packV2 != nil {
		return st.packV2.Bigram(a, b)
	}
	var c int64
	if st.biHash != nil {
		c = st.biHash.lookup(k)
	} else {
		c = lookupCacheOrFallback(
			st.bk, st.bc64, st.bc,
			st.bkFallback != nil, st.bkFallback, st.bc64Fallback, st.bcFallback,
			st.biQuant, nil, k,
		)
	}
	if st.mask != nil && st.mask.record && c > 0 {
		st.mask.hitBi = append(st.mask.hitBi, k)
	}
	if st.prob8Mode && c > 0 {
		var parent int64
		if a == st.BOS || a == st.EOS {
			parent = st.N
		} else if a < st.V {
			parent = st.uni[a]
		}
		c = int64(prob8Reconstruct(float64(c), float64(parent), float64(parent)))
	}
	return c
}

func (st *Stats) pair(a, b int) int64 {
	if a < 0 || b < 0 || a == b {
		return 0
	}
	lo, hi := min(a, b), max(a, b)
	k := uint64(lo)<<shift | uint64(hi)
	if st.col != nil {
		st.col.addPair(k)
		return 0
	}
	if st.mask != nil && st.mask.pairOn && k == st.mask.pairKey {
		return 0
	}
	if st.packV2 != nil {
		return 0
	}
	var c int64
	if st.pairHash != nil {
		c = st.pairHash.lookup(k)
	} else {
		c = lookupCacheOrFallback(
			st.pk, st.pc64, st.pc,
			st.pkFallback != nil, st.pkFallback, st.pc64Fallback, st.pcFallback,
			st.pairQuant, nil, k,
		)
	}
	if st.mask != nil && st.mask.record && c > 0 {
		st.mask.hitPair = append(st.mask.hitPair, k)
	}
	return c
}

// segmenter: 表記だけの 1-gram Viterbi で語に区切る (数字は 0 にまとめた表記で区切って返す)。goroutine ごとに 1 つ。
type segmenter struct {
	st      *Stats
	cache   map[string][]string
	cwCache map[string][]string
}

func (s *segmenter) segment(text string) []string {
	text = numClass(text)
	if v, ok := s.cache[text]; ok {
		return v
	}
	rs := []rune(text)
	n := len(rs)
	best := make([]float64, n+1)
	back := make([]int, n+1)
	for i := 1; i <= n; i++ {
		best[i] = math.Inf(1)
	}
	for i := 0; i < n; i++ {
		if math.IsInf(best[i], 1) {
			continue
		}
		for L := 1; L <= min(segMaxLen, n-i); L++ {
			c, ok := s.st.segCostOf(string(rs[i : i+L]))
			if !ok {
				if L > 1 {
					continue
				}
				c = s.st.unkCost
			}
			if best[i]+c < best[i+L] {
				best[i+L] = best[i] + c
				back[i+L] = i
			}
		}
	}
	var out []string
	for i := n; i > 0; i = back[i] {
		out = append(out, string(rs[back[i]:i]))
	}
	for a, b := 0, len(out)-1; a < b; a, b = a+1, b-1 {
		out[a], out[b] = out[b], out[a]
	}
	if len(s.cache) < 500_000 {
		s.cache[text] = out
	}
	return out
}

func (s *segmenter) leftContext(left string) []string {
	var ws []string
	for _, w := range s.segment(left) {
		if isContent(w) {
			ws = append(ws, w)
		}
	}
	if len(ws) > maxContext {
		ws = ws[len(ws)-maxContext:]
	}
	return ws
}

// Own: 一つ抜き。コーパスに入っている文 (学習側の文) の自分の分。
type Own struct {
	active bool
	uni    map[int]int64
	df     map[int]bool
	bigram map[[2]int]int64
	pairs  map[[2]int]bool
}

func newOwn(st *Stats, sid string) *Own {
	o := &Own{}
	ws, ok := st.own[sid]
	if sid == "" || !ok {
		return o
	}
	o.active = true
	var ids []int
	for _, w := range ws {
		if i := st.idOf(w); i >= 0 {
			ids = append(ids, i)
		}
	}
	o.uni, o.df, o.bigram, o.pairs = map[int]int64{}, map[int]bool{}, map[[2]int]int64{}, map[[2]int]bool{}
	for _, i := range ids {
		o.uni[i]++
		o.df[i] = true
	}
	seq := append(append([]int{st.BOS}, ids...), st.EOS)
	for i := 0; i+1 < len(seq); i++ {
		o.bigram[[2]int{seq[i], seq[i+1]}]++
	}
	var cs []int
	for i := range o.df {
		if st.isContent[i] {
			cs = append(cs, i)
		}
	}
	for a := range cs {
		for b := range cs {
			if cs[a] < cs[b] {
				o.pairs[[2]int{cs[a], cs[b]}] = true
			}
		}
	}
	return o
}

// ---------------------------------------------------------------- 語ベクトル (word2vec)

type Vectors struct {
	index     map[string]int
	dim       int
	mat       []float32
	origRow   []int32   // nil のときは row index 自体が元 vectors.tsv の行番号
	unitMat   []float32 // 事前 L2 正規化済みキャッシュ (get(w) ゼロアロケーション用)
	unitValid []bool
	packV2    *PackV2Reader
	packOut   bool
	mask      *attrMask
}

// rebuildUnit: mat から事前 L2 正規化済みキャッシュを構築する (get() とビット完全一致)。
func (v *Vectors) rebuildUnit() {
	if v == nil || v.dim <= 0 {
		return
	}
	nRows := len(v.mat) / v.dim
	if len(v.unitMat) != len(v.mat) {
		v.unitMat = make([]float32, len(v.mat))
	}
	if len(v.unitValid) != nRows {
		v.unitValid = make([]bool, nRows)
	}
	dim := v.dim
	for r := 0; r < nRows; r++ {
		row := v.mat[r*dim : (r+1)*dim]
		n := float32(math.Sqrt(float64(sumSq32(row))))
		if !(n > 0) {
			v.unitValid[r] = false
			continue
		}
		v.unitValid[r] = true
		d := max(n, float32(1e-8))
		dst := v.unitMat[r*dim : (r+1)*dim]
		for i, x := range row {
			dst[i] = x / d
		}
	}
}

func loadVectors(path string) *Vectors {
	v, _ := loadVectorsOpt(path, 0, nil, nil)
	return v
}

func loadVectorsOpt(path string, expectedN int, shareIndex map[string]int, shareWords []string) (*Vectors, []string) {
	v := &Vectors{}
	shared := shareIndex != nil && len(shareWords) > 0
	var words []string
	if !shared {
		if expectedN > 0 {
			v.index = make(map[string]int, expectedN)
			words = make([]string, 0, expectedN)
		} else {
			v.index = map[string]int{}
		}
	}
	f, err := os.Open(path)
	check(err)
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	rowIdx := 0
	for sc.Scan() {
		w, rest, _ := strings.Cut(sc.Text(), "\t")
		fs := strings.Split(rest, " ")
		if v.dim == 0 {
			v.dim = len(fs)
			if expectedN > 0 {
				v.mat = make([]float32, 0, expectedN*v.dim)
			}
		}
		if shared {
			if rowIdx >= len(shareWords) || shareWords[rowIdx] != w {
				// 語順が異なる場合は独立インデックスに切り替える
				shared = false
				v.index = make(map[string]int, max(expectedN, rowIdx+1))
				for i := 0; i < rowIdx; i++ {
					v.index[shareWords[i]] = i
				}
				v.index[w] = rowIdx
			}
		} else {
			v.index[w] = rowIdx
			words = append(words, w)
		}
		for _, s := range fs {
			x, err := strconv.ParseFloat(s, 64)
			check(err)
			v.mat = append(v.mat, float32(x))
		}
		rowIdx++
	}
	check(sc.Err())
	if shared {
		if rowIdx == len(shareWords) {
			v.index = shareIndex
		} else {
			v.index = make(map[string]int, rowIdx)
			for i := 0; i < rowIdx; i++ {
				v.index[shareWords[i]] = i
			}
		}
	}
	v.mat = slices.Clip(v.mat)
	return v, words
}

// get: 語ごとの長さ 1 のベクトル (数字は 0 にまとめて引く)。ない語・長さ 0 は nil。
func (v *Vectors) get(w string) []float32 {
	if v.packV2 != nil {
		id := v.packV2.Vocab.ID(numClass(w))
		if id < 0 || id >= v.packV2.Vecs {
			return nil
		}
		row := v.packV2.DecodeVecRaw(id, v.packOut)
		if row == nil {
			return nil
		}
		n := float32(math.Sqrt(float64(sumSq32(row))))
		if !(n > 0) {
			return nil
		}
		d := max(n, float32(1e-8))
		for i, x := range row {
			row[i] = x / d
		}
		return row
	}
	r, ok := v.index[numClass(w)]
	if !ok {
		return nil
	}
	if v.mask != nil {
		if v.mask.w2vRow >= 0 && r == v.mask.w2vRow {
			return nil
		}
		if v.mask.record {
			v.mask.hitW2V = append(v.mask.hitW2V, r)
		}
	}
	if len(v.unitValid) > r {
		if !v.unitValid[r] {
			return nil
		}
		return v.unitMat[r*v.dim : (r+1)*v.dim]
	}
	row := v.mat[r*v.dim : (r+1)*v.dim]
	n := float32(math.Sqrt(float64(sumSq32(row))))
	if !(n > 0) {
		return nil
	}
	d := max(n, float32(1e-8))
	out := make([]float32, v.dim)
	for i, x := range row {
		out[i] = x / d
	}
	return out
}

// getRaw: 非正規化ベクトルをそのまま返す (読み取り専用・ゼロコピー)。ない語・長さ 0 は nil。
func (v *Vectors) getRaw(w string) []float32 {
	if v.packV2 != nil {
		id := v.packV2.Vocab.ID(numClass(w))
		if id < 0 || id >= v.packV2.Vecs {
			return nil
		}
		row := v.packV2.DecodeVecRaw(id, v.packOut)
		if row == nil || !(sumSq32(row) > 0) {
			return nil
		}
		return row
	}
	r, ok := v.index[numClass(w)]
	if !ok {
		return nil
	}
	if v.mask != nil {
		if v.mask.w2vRow >= 0 && r == v.mask.w2vRow {
			return nil
		}
		if v.mask.record {
			v.mask.hitW2V = append(v.mask.hitW2V, r)
		}
	}
	row := v.mat[r*v.dim : (r+1)*v.dim]
	if !(sumSq32(row) > 0) {
		return nil
	}
	return row
}

// meanRaw32: 非正規化ベクトルの算術平均 (L2 正規化なし)。
func meanRaw32(rows [][]float32, dim int) []float32 {
	if len(rows) == 0 {
		return nil
	}
	m := make([]float32, dim)
	for _, r := range rows {
		for i, x := range r {
			m[i] += x
		}
	}
	inv := float32(1.0) / float32(len(rows))
	for i := range m {
		m[i] *= inv
	}
	return m
}

// decayRaw32: 非正規化ベクトルの距離減衰加重平均 (重み和で除算し文脈長不変スケールを維持、L2 正規化なし)。
func decayRaw32(rows [][]float32, ws []float32, dim int) []float32 {
	if len(rows) == 0 {
		return nil
	}
	m := make([]float32, dim)
	var wsum float32
	for idx, r := range rows {
		wt := ws[idx]
		wsum += wt
		for i, x := range r {
			m[i] += wt * x
		}
	}
	if !(wsum > 0) {
		return nil
	}
	inv := float32(1.0) / wsum
	for i := range m {
		m[i] *= inv
	}
	return m
}

func sumSq32(x []float32) float32 {
	var s float32
	for _, a := range x {
		s += a * a
	}
	return s
}

func dot32(a, b []float32) float32 {
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

// meanUnit32: 行の平均を長さ 1 にしたもの (行が 1 つもなければ nil)。
func meanUnit32(rows [][]float32, dim int) []float32 {
	if len(rows) == 0 {
		return nil
	}
	m := make([]float32, dim)
	for _, r := range rows {
		for i, x := range r {
			m[i] += x
		}
	}
	for i := range m {
		m[i] /= float32(len(rows))
	}
	d := max(float32(math.Sqrt(float64(sumSq32(m)))), float32(1e-8))
	for i := range m {
		m[i] /= d
	}
	return m
}

// ---------------------------------------------------------------- n-gram

type NGrams struct {
	st           *Stats
	wk           []uint64
	wc           []int32
	wc64         []int64
	wkFallback   []uint64
	wcFallback   []int32
	wc64Fallback []int64
	wordHash     *flatHashU64
	wordQuant    *log8Spec
	ck           []uint64
	cc           []int32
	cc64         []int64
	ckFallback   []uint64
	ccFallback   []int32
	cc64Fallback []int64
	charHash     *flatHashU64
	charQuant    *logQSpec
	char1Set     map[uint64]bool
	prob8Mode    bool
	charTotal    int64
	tokens       int64
	ownSurface   map[string]string
	wordN        int
	charN        int
	wordMaxN     int
	ownMu        sync.Mutex
	col          *keyCollector
	mask         *attrMask
}

func (ng *NGrams) charLookup(key uint64) int64 {
	if ng.col != nil {
		ng.col.addChar(key)
		return 0
	}
	if ng.mask != nil && ng.mask.charOn && key == ng.mask.charKey {
		return 0
	}
	var c int64
	if ng.charHash != nil {
		c = ng.charHash.lookup(key)
	} else {
		c = lookupCacheOrFallback(
			ng.ck, ng.cc64, ng.cc,
			ng.ckFallback != nil, ng.ckFallback, ng.cc64Fallback, ng.ccFallback,
			ng.charQuant, ng.char1Set, key,
		)
	}
	if ng.mask != nil && ng.mask.record && c > 0 && (ng.char1Set == nil || !ng.char1Set[key]) {
		ng.mask.hitChar = append(ng.mask.hitChar, key)
	}
	return c
}

func (ng *NGrams) wordLookup(key uint64) int64 {
	if ng.col != nil {
		ng.col.addWord(key)
		return 0
	}
	if ng.mask != nil && ng.mask.wordOn && key == ng.mask.wordKey {
		return 0
	}
	var c int64
	if ng.wordHash != nil {
		c = ng.wordHash.lookup(key)
	} else {
		c = lookupCacheOrFallback(
			ng.wk, ng.wc64, ng.wc,
			ng.wkFallback != nil, ng.wkFallback, ng.wc64Fallback, ng.wcFallback,
			ng.wordQuant, nil, key,
		)
	}
	if ng.mask != nil && ng.mask.record && c > 0 {
		ng.mask.hitWord = append(ng.mask.hitWord, key)
	}
	return c
}

func loadNGrams(st *Stats, td string) *NGrams {
	ng := &NGrams{st: st, wordN: envInt("KKC_WORD_N", 3), charN: envInt("KKC_CHAR_N", 4), wordMaxN: envInt("KKC_WORD_MAX_N", 3)}
	ng.wk = asSlice[uint64](mmapNpy(filepath.Join(td, "wordgram_keys.npy")), "<u8")
	wca := mmapNpy(filepath.Join(td, "wordgram_counts.npy"))
	if wca.descr == "<i8" {
		ng.wc64 = asSlice[int64](wca, "<i8")
	} else {
		ng.wc = asSlice[int32](wca, "<i4")
	}
	ng.ck = asSlice[uint64](mmapNpy(filepath.Join(td, "char_keys.npy")), "<u8")
	cca := mmapNpy(filepath.Join(td, "char_counts.npy"))
	if cca.descr == "<i8" {
		ng.cc64 = asSlice[int64](cca, "<i8")
	} else {
		ng.cc = asSlice[int32](cca, "<i4")
	}
	b, err := os.ReadFile(filepath.Join(td, "char_total.txt"))
	check(err)
	ng.charTotal, err = strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64)
	check(err)
	for _, u := range st.uni[:st.V] {
		ng.tokens += u
	}
	ng.tokens += st.N
	ng.ownSurface = map[string]string{}
	forJSONL(filepath.Join(td, "own_surface.jsonl"), func(b []byte) {
		var r struct {
			ID      string `json:"id"`
			Surface string `json:"surface"`
		}
		check(jsonUnmarshal(b, &r))
		ng.ownSurface[r.ID] = r.Surface
	})
	return ng
}

type ngOwn struct {
	grams map[string]int64 // 語の番号の並び (カンマ区切り) → 回数
	chars map[uint64]int64
}

func gramKey(g []int) string {
	var b strings.Builder
	for i, x := range g {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.Itoa(x))
	}
	return b.String()
}

// own: 一つ抜き。学習側の文の自分の分の n-gram (表を作ったときと同じ数え方)。
func (ng *NGrams) own(sid string) *ngOwn {
	if sid == "" {
		return nil
	}
	ws, ok1 := ng.st.own[sid]
	surface, ok2 := ng.ownSurface[sid]
	if !ok1 || !ok2 {
		return nil
	}
	st := ng.st
	ids := make([]int, len(ws))
	for i, w := range ws {
		if x, ok := st.id[numClass(w)]; ok {
			ids[i] = int(x)
		} else {
			ids[i] = st.BOS
		}
	}
	o := &ngOwn{grams: map[string]int64{}, chars: map[uint64]int64{}}
	for _, i := range ids {
		o.grams[gramKey([]int{i})]++
	}
	o.grams[gramKey([]int{st.EOS})]++
	for n := 2; n <= ng.wordMaxN; n++ {
		seq := []int{}
		for i := 0; i < n-1; i++ {
			seq = append(seq, st.BOS)
		}
		seq = append(append(seq, ids...), st.EOS)
		for i := 0; i+n <= len(seq); i++ {
			o.grams[gramKey(seq[i:i+n])]++
		}
	}
	for _, k := range charNgramKeys(surface, envInt("KKC_CHAR_MAX_N", 4), nil) {
		o.chars[k]++
	}
	return o
}

func wordHash(g []int) uint64 {
	h := uint64(len(g) + 16)
	for _, x := range g {
		h = h*mult ^ uint64(x)
	}
	return h
}

func charHash(codes []uint64) uint64 {
	h := uint64(len(codes))
	for _, x := range codes {
		h = h*mult ^ x
	}
	return h
}

// gramCountRaw: 量子化なしの生カウント。
func (ng *NGrams) gramCountRaw(g []int, own *ngOwn) float64 {
	st := ng.st
	allBOS := true
	for _, x := range g {
		if x != st.BOS {
			allBOS = false
		}
	}
	var c int64
	switch {
	case allBOS:
		c = st.N
	case len(g) == 1:
		if g[0] == st.EOS {
			c = st.N
		} else if g[0] < st.V {
			c = st.uni[g[0]]
		}
	default:
		if st.packV2 != nil {
			if len(g) == 2 {
				c = st.packV2.Bigram(g[0], g[1])
			} else if len(g) == 3 {
				c = st.packV2.Trigram(g[0], g[1], g[2])
			}
		} else {
			c = ng.wordLookup(wordHash(g))
		}
	}
	if own != nil {
		if allBOS {
			c--
		} else {
			c -= own.grams[gramKey(g)]
		}
	}
	return float64(max(c, 0))
}

// gramCount: 語の並びの数え (一つ抜きのときは自分の文の分を引く)。全部 <BOS> の並びは文の数。
func (ng *NGrams) gramCount(g []int, own *ngOwn) float64 {
	raw := ng.gramCountRaw(g, own)
	if !ng.prob8Mode || ng.col != nil || len(g) < 2 || raw <= 0 {
		return raw
	}
	st := ng.st
	allBOS := true
	for _, x := range g {
		if x != st.BOS {
			allBOS = false
			break
		}
	}
	if allBOS {
		return raw
	}
	exactP := ng.gramCountRaw(g[:len(g)-1], own)
	hatP := exactP
	if len(g) >= 3 {
		hatP = ng.gramCount(g[:len(g)-1], own)
	}
	return prob8Reconstruct(raw, exactP, hatP)
}

func (ng *NGrams) charCountRaw(codes []uint64, own *ngOwn) float64 {
	if ng.st.packV2 != nil {
		if len(codes) == 0 || len(codes) > 4 {
			return 0
		}
		var idBuf [4]int
		for i, cp := range codes {
			id, ok := ng.st.packV2.CharMap[uint32(cp)]
			if !ok {
				return 0
			}
			idBuf[i] = id
		}
		return float64(ng.st.packV2.CharCount(idBuf[:len(codes)]))
	}
	k := charHash(codes)
	if k == 0 {
		return 0
	}
	c := ng.charLookup(k)
	if own != nil {
		c -= own.chars[k]
	}
	return float64(max(c, 0))
}

func (ng *NGrams) charCount(codes []uint64, own *ngOwn) float64 {
	raw := ng.charCountRaw(codes, own)
	if !ng.prob8Mode || ng.col != nil || len(codes) < 2 || raw <= 0 {
		return raw
	}
	exactP := ng.charCountRaw(codes[:len(codes)-1], own)
	hatP := exactP
	if len(codes) >= 3 {
		hatP = ng.charCount(codes[:len(codes)-1], own)
	}
	return prob8Reconstruct(raw, exactP, hatP)
}

// wordLogp: stupid backoff の log P(w | 前の wordN-1 語) と、いちばん長い n-gram の数え。ok でなければ (NaN, 0)。
func (ng *NGrams) wordLogp(ctx []int, w int, own *ngOwn) (float64, float64) {
	if w < 0 {
		return math.NaN(), 0
	}
	for _, x := range ctx {
		if x < 0 {
			return math.NaN(), 0
		}
	}
	N := ng.wordN
	lp := floorLP
	found := false
	var top float64
	for j := 0; j < N; j++ {
		n := N - j
		g := append(append([]int{}, ctx[len(ctx)-(n-1):]...), w)
		num := ng.gramCount(g, own)
		if j == 0 {
			top = num
		}
		den := float64(ng.tokens)
		if n > 1 {
			den = ng.gramCount(g[:len(g)-1], own)
		}
		if !found && num > 0 && den > 0 {
			if num > den {
				num = den
			}
			lp = float64(j)*backoff + math.Log(num/den)
			found = true
		}
	}
	return lp, top
}

// wordLogpSafe: wordLogp と同等の stupid backoff だが、OOV 文脈語・OOV 候補語でも NaN にせず安全側下限で返す。
func (ng *NGrams) wordLogpSafe(ctx []int, w int, own *ngOwn) (float64, float64) {
	N := ng.wordN
	lp := float64(N-1)*backoff + floorLP
	if w < 0 {
		return lp, 0
	}
	found := false
	var top float64
	for j := 0; j < N; j++ {
		n := N - j
		sub := ctx[len(ctx)-(n-1):]
		validCtx := true
		for _, x := range sub {
			if x < 0 {
				validCtx = false
				break
			}
		}
		if !validCtx {
			continue
		}
		g := append(append([]int{}, sub...), w)
		num := ng.gramCount(g, own)
		if j == 0 {
			top = num
		}
		den := float64(ng.tokens)
		if n > 1 {
			den = ng.gramCount(g[:len(g)-1], own)
		}
		if !found && num > 0 && den > 0 {
			if num > den {
				num = den
			}
			lp = float64(j)*backoff + math.Log(num/den)
			found = true
		}
	}
	return lp, top
}

// charLogp: context に続けて texts を読んだときの、texts の 1 文字ごとの log P。
func (ng *NGrams) charLogp(context string, texts []string, own *ngOwn) [][]float64 {
	CN := ng.charN
	cr := []rune(numClass(context))
	var ctx []uint64
	if len(cr) < CN-1 {
		ctx = append(ctx, bosChar)
		for _, r := range cr {
			ctx = append(ctx, uint64(r))
		}
	} else {
		for _, r := range cr[len(cr)-(CN-1):] {
			ctx = append(ctx, uint64(r))
		}
	}
	if len(ctx) > CN-1 {
		ctx = ctx[len(ctx)-(CN-1):]
	}
	out := make([][]float64, len(texts))
	for t, text := range texts {
		codes := append([]uint64{}, ctx...)
		for _, r := range numClass(text) {
			codes = append(codes, uint64(r))
		}
		L := len(codes) - len(ctx)
		lps := make([]float64, L)
		for i := 0; i < L; i++ {
			end := len(ctx) + i
			lp := floorLP
			for n := CN; n >= 1; n-- {
				s := end - n + 1
				if s < 0 {
					continue
				}
				num := ng.charCount(codes[s:end+1], own)
				var den float64
				if n > 1 {
					den = ng.charCount(codes[s:end], own)
				} else {
					den = float64(ng.charTotal)
				}
				if num > 0 && den > 0 {
					if num > den {
						num = den
					}
					lp = float64(CN-n)*backoff + math.Log(num/den)
					break
				}
			}
			lps[i] = lp
		}
		out[t] = lps
	}
	return out
}

func runeLen(s string) int { return utf8.RuneCountInString(s) }
