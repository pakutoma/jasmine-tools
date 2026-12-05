package main

// tables_cword の内容語 1/2/3-gram 特徴量 (cwn.* 40 列)。
// cword_ngram/cword.go と完全同一の正規化・内容語判定・Viterbi 分割・64-bit ハッシュ仕様を使用する。

import (
	"bufio"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
)

const (
	cwordSeed      uint64 = 0x43574F524400
	cwordMult1     uint64 = 0x9E3779B97F4A7C15
	cwordMult2     uint64 = 0xBF58476D1CE4E5B9
	cwordMult3     uint64 = 0x94D049BB133111EB
	fnvOffset      uint64 = 0xCBF29CE484222325
	fnvPrime       uint64 = 0x100000001B3
	bosTok                = "\x01BOS"
	eosTok                = "\x01EOS"
	cwordSegMaxLen        = 32
	cwordMaxCache         = 500_000
)

var cwnCols = []string{
	"cwn.is_cw", "cwn.d_is_cw",
	"cwn.lp_c", "cwn.d_lp_c",
	"cwn.l_gain", "cwn.d_l_gain",
	"cwn.l_sppmi2", "cwn.d_l_sppmi2",
	"cwn.l_sppmi3", "cwn.d_l_sppmi3",
	"cwn.log_bi_lc", "cwn.d_log_bi_lc",
	"cwn.log_tri_lc", "cwn.d_log_tri_lc",
	"cwn.lp_r1_eos", "cwn.d_lp_r1_eos",
	"cwn.r_gain_eos", "cwn.d_r_gain_eos",
	"cwn.r_sppmi2_eos", "cwn.d_r_sppmi2_eos",
	"cwn.r_sppmi_real", "cwn.d_r_sppmi_real",
	"cwn.bridge_sppmi3", "cwn.d_bridge_sppmi3",
	"cwn.log_bi_cr1", "cwn.d_log_bi_cr1",
	"cwn.chain_lp_mean", "cwn.d_chain_lp_mean",
	"cwn.ctx_pll", "cwn.d_ctx_pll",
	"cwn.both_sppmi_sum", "cwn.d_both_sppmi_sum",
	"cwn.lr_dir_sppmi_decay", "cwn.d_lr_dir_sppmi_decay",
	"cwn.ralt_lp_max", "cwn.d_ralt_lp_max", "cwn.ralt_lp_gain",
	"cwn.ralt_sppmi_max", "cwn.d_ralt_sppmi_max", "cwn.ralt_sppmi_gain",
}

func cwordTablesDir() string {
	if d := os.Getenv("KKC_CWORD_DIR"); d != "" {
		return d
	}
	cand1 := filepath.Join(corpusDir(), "tables_cword")
	if _, err := os.Stat(filepath.Join(cand1, "cwordgram_keys.npy")); err == nil {
		return cand1
	}
	return ""
}

func isAsciiLatinRune(r rune) bool {
	return (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z')
}

// normWord: 半角/全角数字は '0' に、全角英字は半角英字に統一する (大文字小文字は維持)。
func normWord(s string) string {
	needs := false
	for i := 0; i < len(s); i++ {
		b := s[i]
		if (b >= '1' && b <= '9') || b == 0xEF {
			needs = true
			break
		}
	}
	if !needs {
		return s
	}
	changed := false
	var b strings.Builder
	for i, r := range s {
		switch {
		case r >= '0' && r <= '9':
			if r != '0' {
				if !changed {
					b.Grow(len(s))
					b.WriteString(s[:i])
					changed = true
				}
				b.WriteByte('0')
			} else if changed {
				b.WriteByte('0')
			}
		case r >= '０' && r <= '９':
			if !changed {
				b.Grow(len(s))
				b.WriteString(s[:i])
				changed = true
			}
			b.WriteByte('0')
		case r >= 'Ａ' && r <= 'Ｚ':
			if !changed {
				b.Grow(len(s))
				b.WriteString(s[:i])
				changed = true
			}
			b.WriteByte(byte('A' + (r - 'Ａ')))
		case r >= 'ａ' && r <= 'ｚ':
			if !changed {
				b.Grow(len(s))
				b.WriteString(s[:i])
				changed = true
			}
			b.WriteByte(byte('a' + (r - 'ａ')))
		default:
			if changed {
				b.WriteRune(r)
			}
		}
	}
	if !changed {
		return s
	}
	return b.String()
}

// isContentCword: normWord 適用済みの語に対する内容語判定。
// 漢字 (U+4E00..U+9FFF) を含む、または 2 文字以上で長音符・中黒以外のカタカナ (U+30A0..U+30FF \ {U+30FB, U+30FC}) か半角英字を含む。
func isContentCword(w string) bool {
	if w == "" || w == "<X>" {
		return false
	}
	kataOrLatin := false
	nRunes := 0
	for _, r := range w {
		nRunes++
		if r >= '一' && r <= '鿿' {
			return true
		}
		if (r >= '゠' && r <= 'ヿ' && r != '・' && r != 'ー') || (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z') {
			kataOrLatin = true
		}
	}
	return kataOrLatin && nRunes >= 2
}

func mix64(z uint64) uint64 {
	z = (z ^ (z >> 30)) * cwordMult2
	z = (z ^ (z >> 27)) * cwordMult3
	return z ^ (z >> 31)
}

func tokHash(s string) uint64 {
	h := fnvOffset ^ uint64(len(s))
	for i := 0; i < len(s); i++ {
		h = (h ^ uint64(s[i])) * fnvPrime
	}
	return mix64(h)
}

var (
	bosHash = tokHash(bosTok)
	eosHash = tokHash(eosTok)
)

func tokH(s string) uint64 {
	switch s {
	case bosTok:
		return bosHash
	case eosTok:
		return eosHash
	default:
		return tokHash(s)
	}
}

func cwordGramHash1(a uint64) uint64 {
	h := mix64(mix64(cwordSeed+1)*cwordMult1 ^ a)
	if h == 0 {
		return 1
	}
	return h
}

func cwordGramHash2(a, b uint64) uint64 {
	h := mix64(cwordSeed + 2)
	h = mix64(h*cwordMult1 ^ a)
	h = mix64(h*cwordMult1 ^ b)
	if h == 0 {
		return 1
	}
	return h
}

func cwordGramHash3(a, b, c uint64) uint64 {
	h := mix64(cwordSeed + 3)
	h = mix64(h*cwordMult1 ^ a)
	h = mix64(h*cwordMult1 ^ b)
	h = mix64(h*cwordMult1 ^ c)
	if h == 0 {
		return 1
	}
	return h
}

func appendCwordSentenceHashKeys(hashes []uint64, out []uint64) []uint64 {
	for _, h := range hashes {
		out = append(out, cwordGramHash1(h))
	}
	out = append(out, cwordGramHash1(eosHash))

	prev := bosHash
	for _, h := range hashes {
		out = append(out, cwordGramHash2(prev, h))
		prev = h
	}
	out = append(out, cwordGramHash2(prev, eosHash))

	p2, p1 := bosHash, bosHash
	for _, h := range hashes {
		out = append(out, cwordGramHash3(p2, p1, h))
		p2, p1 = p1, h
	}
	out = append(out, cwordGramHash3(p2, p1, eosHash))
	return out
}

type CWordMeta struct {
	Order         int   `json:"order"`
	Sentences     int64 `json:"sentences"`
	ContentTokens int64 `json:"content_tokens"`
	CWordTotal    int64 `json:"cword_total"`
}

type CWordOwn struct {
	grams     map[uint64]int64
	sentences int64
	tokens    int64
}

type CWordNGrams struct {
	keys             []uint64
	counts           []int32
	counts64         []int64
	keysFallback     []uint64
	countsFallback   []int32
	counts64Fallback []int64
	cwHash           *flatHashU64
	quant            *logQSpec
	cword1Set        map[uint64]bool
	prob8Mode        bool
	sentences        int64
	total            int64
	meta             CWordMeta
	ownWords         map[string][]string
	ownMu            sync.Mutex
	ownCache         map[string]*CWordOwn
	packV2           *PackV2Reader
	col              *keyCollector
	mask             *attrMask
}

func (ng *CWordNGrams) cwTokID(tok string) int {
	if tok == bosTok {
		return ng.packV2.BOS
	}
	if tok == eosTok {
		return ng.packV2.EOS
	}
	return ng.packV2.Vocab.ID(tok)
}

func loadCWordNGrams(dir string) *CWordNGrams {
	ng := &CWordNGrams{
		ownWords: map[string][]string{},
		ownCache: map[string]*CWordOwn{},
	}
	ng.keys = asSlice[uint64](mmapNpy(filepath.Join(dir, "cwordgram_keys.npy")), "<u8")
	ca := mmapNpy(filepath.Join(dir, "cwordgram_counts.npy"))
	var nCounts int
	if ca.descr == "<i8" {
		ng.counts64 = asSlice[int64](ca, "<i8")
		nCounts = len(ng.counts64)
	} else {
		ng.counts = asSlice[int32](ca, "<i4")
		nCounts = len(ng.counts)
	}
	if len(ng.keys) != nCounts {
		panic("cwordgram_keys length mismatch with cwordgram_counts")
	}
	metaPath := filepath.Join(dir, "cword_meta.json")
	if b, err := os.ReadFile(metaPath); err == nil {
		check(json.Unmarshal(b, &ng.meta))
		ng.sentences = ng.meta.Sentences
		ng.total = ng.meta.CWordTotal
	}
	if ng.total == 0 {
		b, err := os.ReadFile(filepath.Join(dir, "cword_total.txt"))
		check(err)
		ng.total, err = strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64)
		check(err)
	}
	ownPath := filepath.Join(dir, "own_cword.jsonl")
	if f, err := os.Open(ownPath); err == nil {
		defer f.Close()
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<26)
		for sc.Scan() {
			var r struct {
				ID     string   `json:"id"`
				CWords []string `json:"cwords"`
			}
			check(json.Unmarshal(sc.Bytes(), &r))
			ng.ownWords[r.ID] = r.CWords
		}
		check(sc.Err())
	}
	return ng
}

func lookupU64[T int32 | int64](keys []uint64, counts []T, key uint64) int64 {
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

func (ng *CWordNGrams) lookupKey(key uint64) int64 {
	if ng.col != nil {
		ng.col.addCword(key)
		return 0
	}
	if ng.mask != nil && ng.mask.cwordOn && key == ng.mask.cwordKey {
		return 0
	}
	var c int64
	if ng.cwHash != nil {
		c = ng.cwHash.lookup(key)
	} else {
		c = lookupCacheOrFallback(
			ng.keys, ng.counts64, ng.counts,
			ng.keysFallback != nil, ng.keysFallback, ng.counts64Fallback, ng.countsFallback,
			ng.quant, ng.cword1Set, key,
		)
	}
	if ng.mask != nil && ng.mask.record && c > 0 && (ng.cword1Set == nil || !ng.cword1Set[key]) {
		ng.mask.hitCword = append(ng.mask.hitCword, key)
	}
	return c
}

func (ng *CWordNGrams) Own(sid string) *CWordOwn {
	if sid == "" {
		return nil
	}
	cws, ok := ng.ownWords[sid]
	if !ok {
		return nil
	}
	ng.ownMu.Lock()
	defer ng.ownMu.Unlock()
	if cached, ok := ng.ownCache[sid]; ok {
		return cached
	}
	hashes := make([]uint64, len(cws))
	for i, w := range cws {
		hashes[i] = tokHash(w)
	}
	keys := appendCwordSentenceHashKeys(hashes, make([]uint64, 0, 3*(len(cws)+1)))
	grams := make(map[uint64]int64, len(keys))
	for _, k := range keys {
		grams[k]++
	}
	o := &CWordOwn{
		grams:     grams,
		sentences: 1,
		tokens:    int64(len(cws) + 1),
	}
	ng.ownCache[sid] = o
	return o
}

func (ng *CWordNGrams) GramCount1(a string, own *CWordOwn) float64 {
	if ng.packV2 != nil {
		return float64(ng.packV2.Cwn1At(ng.cwTokID(a)))
	}
	var c int64
	if a == bosTok {
		c = ng.sentences
		if own != nil {
			c -= own.sentences
		}
	} else {
		k := cwordGramHash1(tokH(a))
		c = ng.lookupKey(k)
		if own != nil {
			c -= own.grams[k]
		}
	}
	if c < 0 {
		c = 0
	}
	return float64(c)
}

func (ng *CWordNGrams) GramCount2Raw(a, b string, own *CWordOwn) float64 {
	if ng.packV2 != nil {
		return float64(ng.packV2.Cwn2(ng.cwTokID(a), ng.cwTokID(b)))
	}
	var c int64
	if a == bosTok && b == bosTok {
		c = ng.sentences
		if own != nil {
			c -= own.sentences
		}
	} else {
		k := cwordGramHash2(tokH(a), tokH(b))
		c = ng.lookupKey(k)
		if own != nil {
			c -= own.grams[k]
		}
	}
	if c < 0 {
		c = 0
	}
	return float64(c)
}

func (ng *CWordNGrams) GramCount2(a, b string, own *CWordOwn) float64 {
	raw := ng.GramCount2Raw(a, b, own)
	if !ng.prob8Mode || ng.col != nil || raw <= 0 || (a == bosTok && b == bosTok) {
		return raw
	}
	p1 := ng.GramCount1(a, own)
	return prob8Reconstruct(raw, p1, p1)
}

func (ng *CWordNGrams) GramCount3(a, b, cTok string, own *CWordOwn) float64 {
	if ng.packV2 != nil {
		return float64(ng.packV2.Cwn3(ng.cwTokID(a), ng.cwTokID(b), ng.cwTokID(cTok)))
	}
	var c int64
	allBOS := a == bosTok && b == bosTok && cTok == bosTok
	if allBOS {
		c = ng.sentences
		if own != nil {
			c -= own.sentences
		}
	} else {
		k := cwordGramHash3(tokH(a), tokH(b), tokH(cTok))
		c = ng.lookupKey(k)
		if own != nil {
			c -= own.grams[k]
		}
	}
	if c < 0 {
		c = 0
	}
	raw := float64(c)
	if !ng.prob8Mode || ng.col != nil || raw <= 0 || allBOS {
		return raw
	}
	exactP2 := ng.GramCount2Raw(a, b, own)
	hatP2 := ng.GramCount2(a, b, own)
	return prob8Reconstruct(raw, exactP2, hatP2)
}

func normCtxTok(s string) string {
	if s == bosTok || s == eosTok {
		return s
	}
	return normWord(s)
}

func (ng *CWordNGrams) totalDen(own *CWordOwn) float64 {
	t := ng.total
	if own != nil {
		t -= own.tokens
	}
	return float64(t)
}

func (ng *CWordNGrams) CWordUniLP(w string, own *CWordOwn) float64 {
	nw := normCtxTok(w)
	if nw != eosTok && !isContentCword(nw) {
		return math.NaN()
	}
	num1 := ng.GramCount1(nw, own)
	t := ng.totalDen(own)
	if num1 > 0 && t > 0 {
		return 2.0*backoff + math.Log(num1/t)
	}
	return floorLP
}

// CWordLogp2: Stupid Backoff による log P(w | p2, p1)。cword_ngram/cword.go の CWordLogp と同一仕様。
func (ng *CWordNGrams) CWordLogp2(p2, p1, w string, own *CWordOwn) float64 {
	nw := normCtxTok(w)
	if nw != eosTok && !isContentCword(nw) {
		return math.NaN()
	}
	np2, np1 := normCtxTok(p2), normCtxTok(p1)
	if (np2 != bosTok && !isContentCword(np2)) || (np1 != bosTok && !isContentCword(np1)) {
		return math.NaN()
	}
	num3 := ng.GramCount3(np2, np1, nw, own)
	den3 := ng.GramCount2(np2, np1, own)
	if num3 > 0 && den3 > 0 {
		if num3 > den3 {
			num3 = den3
		}
		return math.Log(num3 / den3)
	}
	num2 := ng.GramCount2(np1, nw, own)
	den2 := ng.GramCount1(np1, own)
	if num2 > 0 && den2 > 0 {
		if num2 > den2 {
			num2 = den2
		}
		return backoff + math.Log(num2/den2)
	}
	num1 := ng.GramCount1(nw, own)
	t := ng.totalDen(own)
	if num1 > 0 && t > 0 {
		if num1 > t {
			num1 = t
		}
		return 2.0*backoff + math.Log(num1/t)
	}
	return floorLP
}

// Sppmi2: Shrunk 2-gram PPMI: (c12 / (c12 + 2)) * max(0, log(c12 * T / (c1 * c2))).
func (ng *CWordNGrams) Sppmi2(a, b string, own *CWordOwn) float64 {
	c12 := ng.GramCount2(a, b, own)
	if ng.col != nil {
		ng.GramCount1(a, own)
		ng.GramCount1(b, own)
		return 0.0
	}
	if c12 <= 0 {
		return 0.0
	}
	c1 := ng.GramCount1(a, own)
	c2 := ng.GramCount1(b, own)
	t := ng.totalDen(own)
	if c1 <= 0 || c2 <= 0 || t <= 0 {
		return 0.0
	}
	p := math.Log(c12 * t / (c1 * c2))
	if p > 0 {
		return (c12 / (c12 + 2.0)) * p
	}
	return 0.0
}

// Sppmi3: Shrunk 3-gram PPMI: (c123 / (c123 + 2)) * max(0, log(c123 * T / (c12 * c3))).
func (ng *CWordNGrams) Sppmi3(a, b, cTok string, own *CWordOwn) float64 {
	c123 := ng.GramCount3(a, b, cTok, own)
	if ng.col != nil {
		ng.GramCount2(a, b, own)
		ng.GramCount1(cTok, own)
		return 0.0
	}
	if c123 <= 0 {
		return 0.0
	}
	c12 := ng.GramCount2(a, b, own)
	c3 := ng.GramCount1(cTok, own)
	t := ng.totalDen(own)
	if c12 <= 0 || c3 <= 0 || t <= 0 {
		return 0.0
	}
	p := math.Log(c123 * t / (c12 * c3))
	if p > 0 {
		return (c123 / (c123 + 2.0)) * p
	}
	return 0.0
}

// ---------------------------------------------------------------- 左文脈分割 (Viterbi + 英字ランまとめ)

type cwordSegModel struct {
	segCost map[string]float64
	unkCost float64
	st      *Stats
}

func loadCwordSegModel(sDir string) *cwordSegModel {
	f, err := os.Open(filepath.Join(sDir, "unigram.tsv"))
	check(err)
	defer f.Close()
	counts := map[string]int64{}
	var total float64
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	for sc.Scan() {
		line := sc.Text()
		w, cStr, ok := strings.Cut(line, "\t")
		if !ok {
			continue
		}
		c, err := strconv.ParseInt(cStr, 10, 64)
		check(err)
		total += float64(c)
		nw := normWord(w)
		if c > 0 && nw != "<X>" {
			counts[nw] += c
		}
	}
	check(sc.Err())
	segCost := make(map[string]float64, len(counts))
	for w, c := range counts {
		segCost[w] = -math.Log(float64(c) / total)
	}
	return &cwordSegModel{
		segCost: segCost,
		unkCost: -math.Log(0.1 / total),
	}
}

func (m *cwordSegModel) segment(text string) []string {
	nt := normWord(text)
	if nt == "" {
		return nil
	}
	rs := []rune(nt)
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
		maxL := cwordSegMaxLen
		if n-i < maxL {
			maxL = n - i
		}
		for L := 1; L <= maxL; L++ {
			var c float64
			var ok bool
			if m.st != nil && m.st.packV2 != nil {
				c, ok = m.st.segCostOf(string(rs[i : i+L]))
			} else {
				c, ok = m.segCost[string(rs[i:i+L])]
			}
			if !ok {
				if L > 1 {
					continue
				}
				c = m.unkCost
			}
			if best[i]+c < best[i+L] {
				best[i+L] = best[i] + c
				back[i+L] = i
			}
		}
		if isAsciiLatinRune(rs[i]) {
			j := i + 1
			for j < n && (isAsciiLatinRune(rs[j]) || rs[j] == '0') {
				j++
			}
			if j > i+1 {
				if best[i]+m.unkCost < best[j] {
					best[j] = best[i] + m.unkCost
					back[j] = i
				}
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
	return out
}

func (m *cwordSegModel) contentWords(text string) []string {
	seg := m.segment(text)
	var out []string
	for _, w := range seg {
		if isContentCword(w) {
			out = append(out, w)
		}
	}
	return out
}

func (s *segmenter) cwContentWords(text string) []string {
	if s.st == nil || s.st.cwSeg == nil || text == "" {
		return nil
	}
	nt := normWord(text)
	if s.cwCache == nil {
		s.cwCache = map[string][]string{}
	} else if v, ok := s.cwCache[nt]; ok {
		return v
	}
	ws := s.st.cwSeg.contentWords(nt)
	if len(s.cwCache) < cwordMaxCache {
		s.cwCache[nt] = ws
	}
	return ws
}

// ---------------------------------------------------------------- cwn.* 40 列特徴量

func cwordFeatures(f *fctx, cands []Cand, d0 int, col func() []float64) {
	ng := f.st.cwng
	own := f.cwOwn
	K := len(cands)

	emit := func(vals []float64) {
		copy(col(), vals)
	}
	emitPair := func(vals []float64) {
		emit(vals)
		diff := make([]float64, K)
		for k := 0; k < K; k++ {
			diff[k] = vals[k] - vals[d0]
		}
		emit(diff)
	}

	leftCW := slices.Clone(f.leftCWords)
	for _, w := range f.prefix {
		nw := normWord(w)
		if isContentCword(nw) {
			leftCW = append(leftCW, nw)
		}
	}
	p2, p1 := bosTok, bosTok
	if len(leftCW) >= 2 {
		p2, p1 = leftCW[len(leftCW)-2], leftCW[len(leftCW)-1]
	} else if len(leftCW) == 1 {
		p1 = leftCW[0]
	}

	var nearL []string
	seenL := map[string]bool{}
	for i := len(leftCW) - 1; i >= 0; i-- {
		lw := leftCW[i]
		if !seenL[lw] {
			seenL[lw] = true
			nearL = append(nearL, lw)
			if len(nearL) == 8 {
				break
			}
		}
	}

	cw := make([]string, K)
	isCW := make([]bool, K)
	r1 := make([]string, K)
	r2 := make([]string, K)
	r1Eos := make([]string, K)
	r2Eos := make([]string, K)
	nearR := make([][]string, K)
	anyNear := len(nearL) > 0

	for k, c := range cands {
		cw[k] = normWord(c.surf)
		isCW[k] = isContentCword(cw[k])
		seenR := map[string]bool{}
		for _, w := range c.rest {
			rw := normWord(w)
			if !isContentCword(rw) {
				continue
			}
			if r1[k] == "" {
				r1[k] = rw
			} else if r2[k] == "" {
				r2[k] = rw
			}
			if len(nearR[k]) < 8 && !seenR[rw] {
				seenR[rw] = true
				nearR[k] = append(nearR[k], rw)
			}
		}
		if len(nearR[k]) > 0 {
			anyNear = true
		}
		if r1[k] != "" {
			r1Eos[k] = r1[k]
			if r2[k] != "" {
				r2Eos[k] = r2[k]
			} else {
				r2Eos[k] = eosTok
			}
		} else {
			r1Eos[k] = eosTok
		}
	}

	vIsCW := make([]float64, K)
	vLpC := make([]float64, K)
	vLGain := make([]float64, K)
	vLSppmi2 := make([]float64, K)
	vLSppmi3 := make([]float64, K)
	vLogBiLC := make([]float64, K)
	vLogTriLC := make([]float64, K)
	vLpR1Eos := make([]float64, K)
	vRGainEos := make([]float64, K)
	vRSppmi2Eos := make([]float64, K)
	vRSppmiReal := make([]float64, K)
	vBridgeSppmi3 := make([]float64, K)
	vLogBiCR1 := make([]float64, K)
	vChainLpMean := make([]float64, K)
	vCtxPLL := make([]float64, K)
	vBothSppmiSum := make([]float64, K)
	vLrDirSppmiDecay := make([]float64, K)
	vRaltLpMax := make([]float64, K)
	vRaltLpGain := make([]float64, K)
	vRaltSppmiMax := make([]float64, K)
	vRaltSppmiGain := make([]float64, K)

	// (p2, p1, r1Eos) は !isCW や r_gain_eos で複数回参照されるため判断点内でメモ化
	baseR1Cache := map[string]float64{}
	getBaseR1LP := func(target string) float64 {
		if v, ok := baseR1Cache[target]; ok {
			return v
		}
		v := ng.CWordLogp2(p2, p1, target, own)
		baseR1Cache[target] = v
		return v
	}

	for k, c := range cands {
		var lpC, lGain, lSppmi2, lSppmi3 float64
		var lpR1Eos, rGainEos, rSppmi2Eos, bridgeSppmi3 float64

		if isCW[k] {
			vIsCW[k] = 1.0
			lpC = ng.CWordLogp2(p2, p1, cw[k], own)
			lGain = lpC - ng.CWordUniLP(cw[k], own)
			lSppmi2 = ng.Sppmi2(p1, cw[k], own)
			lSppmi3 = ng.Sppmi3(p2, p1, cw[k], own)
			vLogBiLC[k] = math.Log1p(ng.GramCount2(p1, cw[k], own))
			vLogTriLC[k] = math.Log1p(ng.GramCount3(p2, p1, cw[k], own))

			lpR1Eos = ng.CWordLogp2(p1, cw[k], r1Eos[k], own)
			rGainEos = lpR1Eos - getBaseR1LP(r1Eos[k])
			rSppmi2Eos = ng.Sppmi2(cw[k], r1Eos[k], own)
			bridgeSppmi3 = ng.Sppmi3(p1, cw[k], r1Eos[k], own)

			if r1[k] != "" {
				s2 := rSppmi2Eos
				s3 := bridgeSppmi3
				if s3 > s2 {
					vRSppmiReal[k] = s3
				} else {
					vRSppmiReal[k] = s2
				}
				vLogBiCR1[k] = math.Log1p(ng.GramCount2(cw[k], r1[k], own))

				lpR2 := ng.CWordLogp2(cw[k], r1[k], r2Eos[k], own)
				vChainLpMean[k] = (lpC + lpR1Eos + lpR2) / 3.0
				r2g := lpR2 - ng.CWordLogp2(p1, r1[k], r2Eos[k], own)
				vCtxPLL[k] = lGain + rGainEos + r2g
			} else {
				vChainLpMean[k] = (lpC + lpR1Eos) / 2.0
				vCtxPLL[k] = lGain + rGainEos
			}

			vLpC[k] = lpC
			vLGain[k] = lGain
			vLSppmi2[k] = lSppmi2
			vLSppmi3[k] = lSppmi3
			vLpR1Eos[k] = lpR1Eos
			vRGainEos[k] = rGainEos
			vRSppmi2Eos[k] = rSppmi2Eos
			vBridgeSppmi3[k] = bridgeSppmi3
			vBothSppmiSum[k] = max(lSppmi2, lSppmi3) + max(rSppmi2Eos, bridgeSppmi3)
		} else {
			baseR1 := getBaseR1LP(r1Eos[k])
			vLpC[k] = baseR1
			vLpR1Eos[k] = baseR1
			if r1[k] != "" {
				vChainLpMean[k] = (baseR1 + ng.CWordLogp2(p1, r1[k], r2Eos[k], own)) / 2.0
			} else {
				vChainLpMean[k] = baseR1
			}
		}

		// 17) lr_dir_sppmi_decay
		if !anyNear {
			vLrDirSppmiDecay[k] = math.NaN()
		} else if isCW[k] {
			sum := 0.0
			for i, lw := range nearL {
				sum += ng.Sppmi2(lw, cw[k], own) / math.Sqrt(float64(i+1))
			}
			for i, rw := range nearR[k] {
				sum += ng.Sppmi2(cw[k], rw, own) / math.Sqrt(float64(i+1))
			}
			vLrDirSppmiDecay[k] = sum
		}

		// 18) ralt_lp_max, ralt_lp_gain & 19) ralt_sppmi_max, ralt_sppmi_gain
		if len(c.alts) == 0 {
			if isCW[k] {
				vRaltLpMax[k] = (lpC + ng.CWordLogp2(p1, cw[k], eosTok, own)) / 2.0
			} else {
				vRaltLpMax[k] = getBaseR1LP(eosTok)
			}
			vRaltLpGain[k] = 0.0
			vRaltSppmiMax[k] = 0.0
			vRaltSppmiGain[k] = 0.0
		} else {
			alps := make([]float64, len(c.alts))
			var aps []float64
			if isCW[k] {
				aps = make([]float64, len(c.alts))
			}
			for idx, a := range c.alts {
				var acw [2]string
				nacw := 0
				for _, w := range a {
					if w != "" {
						nw := normWord(w)
						if isContentCword(nw) {
							acw[nacw] = nw
							nacw++
						}
					}
				}
				switch {
				case nacw == 2:
					if isCW[k] {
						alps[idx] = (lpC + ng.CWordLogp2(p1, cw[k], acw[0], own) + ng.CWordLogp2(cw[k], acw[0], acw[1], own)) / 3.0
					} else {
						alps[idx] = (getBaseR1LP(acw[0]) + ng.CWordLogp2(p1, acw[0], acw[1], own)) / 2.0
					}
				case nacw == 1 && a[1] == "":
					if isCW[k] {
						alps[idx] = (lpC + ng.CWordLogp2(p1, cw[k], acw[0], own) + ng.CWordLogp2(cw[k], acw[0], eosTok, own)) / 3.0
					} else {
						alps[idx] = (getBaseR1LP(acw[0]) + ng.CWordLogp2(p1, acw[0], eosTok, own)) / 2.0
					}
				case nacw == 1 && a[1] != "":
					if isCW[k] {
						alps[idx] = (lpC + ng.CWordLogp2(p1, cw[k], acw[0], own)) / 2.0
					} else {
						alps[idx] = getBaseR1LP(acw[0])
					}
				case nacw == 0 && a[1] == "":
					if isCW[k] {
						alps[idx] = (lpC + ng.CWordLogp2(p1, cw[k], eosTok, own)) / 2.0
					} else {
						alps[idx] = getBaseR1LP(eosTok)
					}
				default: // nacw == 0 && a[1] != ""
					if isCW[k] {
						alps[idx] = lpC
					} else {
						alps[idx] = getBaseR1LP(r1Eos[k])
					}
				}
				if isCW[k] && nacw > 0 {
					s2 := ng.Sppmi2(cw[k], acw[0], own)
					s3 := ng.Sppmi3(p1, cw[k], acw[0], own)
					if s3 > s2 {
						aps[idx] = s3
					} else {
						aps[idx] = s2
					}
				}
			}
			mxLP := nanMax(alps)
			vRaltLpMax[k] = mxLP
			vRaltLpGain[k] = mxLP - alps[0]
			if isCW[k] {
				mxSP := nanMax(aps)
				vRaltSppmiMax[k] = mxSP
				vRaltSppmiGain[k] = mxSP - aps[0]
			}
		}
	}

	// cwnCols と完全同一順序で 40 列を書き出す
	emitPair(vIsCW)            // 1-2
	emitPair(vLpC)             // 3-4
	emitPair(vLGain)           // 5-6
	emitPair(vLSppmi2)         // 7-8
	emitPair(vLSppmi3)         // 9-10
	emitPair(vLogBiLC)         // 11-12
	emitPair(vLogTriLC)        // 13-14
	emitPair(vLpR1Eos)         // 15-16
	emitPair(vRGainEos)        // 17-18
	emitPair(vRSppmi2Eos)      // 19-20
	emitPair(vRSppmiReal)      // 21-22
	emitPair(vBridgeSppmi3)    // 23-24
	emitPair(vLogBiCR1)        // 25-26
	emitPair(vChainLpMean)     // 27-28
	emitPair(vCtxPLL)          // 29-30
	emitPair(vBothSppmiSum)    // 31-32
	emitPair(vLrDirSppmiDecay) // 33-34
	emitPair(vRaltLpMax)       // 35-36
	emit(vRaltLpGain)          // 37
	emitPair(vRaltSppmiMax)    // 38-39
	emit(vRaltSppmiGain)       // 40
}
