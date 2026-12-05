package main

// quant.go: Step 3 オンザフライ量子化検証 (R1/R5/B3 + 追加検証 log16 / log11 / prob8) と pack.go 共通の量子化仕様。
// - log8 : 0=欠損, 1..15=整数厳密, 16..255 を対数等分割
// - log11: 0=欠損, 1..31=整数厳密, 32..2047 を対数等分割 (21-bit 語 ID + 11-bit = uint32 に無オーバーヘッド収容)
// - log16: 0=欠損, 1..255=整数厳密, 256..65535 を対数等分割 (無劣化基準確認)
// - prob8: N-gram 2-gram 以上は親比 P = c_child / c_parent の log(P) ∈ [-18, 0] を 8-bit 量子化し
//          round(c_parent_hat * P_hat) で復元 (分子・分母の二重丸め排除)。親のない pair は log11。
// - uni / df / 1-gram (char c1, cword c1) は常に非量子化厳密維持。MaxCount は量子化対象 (2-gram 以上) のみから算出。

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"unicode/utf8"
)

type logQSpec struct {
	Mode     string  `json:"mode"`
	ExactMax int64   `json:"exact_max"`
	MaxCode  int     `json:"max_code"`
	MaxCount int64   `json:"max_count"`
	LogMin   float64 `json:"log_min"`
	LogMax   float64 `json:"log_max"`
	LUT      []int64 `json:"-"`
}

// 後方互換エイリアス (pack.go 等から参照)
type log8Spec = logQSpec

func newLog8Spec(maxCount int64) *logQSpec {
	return newLogQSpec("log8", 15, 255, maxCount)
}

func newLog9Spec(maxCount int64) *logQSpec {
	return newLogQSpec("log9", 15, 511, maxCount)
}

func newLog11Spec(maxCount int64) *logQSpec {
	return newLogQSpec("log11", 31, 2047, maxCount)
}

func newLog12Spec(maxCount int64) *logQSpec {
	return newLogQSpec("log12", 31, 4095, maxCount)
}

func newLog16Spec(maxCount int64) *logQSpec {
	return newLogQSpec("log16", 255, 65535, maxCount)
}

func newLogQSpec(mode string, exactMax int64, maxCode int, maxCount int64) *logQSpec {
	minTop := int64(maxCode)
	if maxCount < minTop {
		maxCount = minTop
	}
	s := &logQSpec{
		Mode:     mode,
		ExactMax: exactMax,
		MaxCode:  maxCode,
		MaxCount: maxCount,
		LogMin:   math.Log(float64(exactMax + 1)),
		LogMax:   math.Log(float64(maxCount)),
		LUT:      make([]int64, maxCode+1),
	}
	s.LUT[0] = 0
	for i := int64(1); i <= exactMax; i++ {
		s.LUT[i] = i
	}
	span := s.LogMax - s.LogMin
	steps := float64(maxCode - int(exactMax+1))
	for code := int(exactMax + 1); code <= maxCode; code++ {
		t := float64(code-int(exactMax+1)) / steps
		v := int64(math.Round(math.Exp(s.LogMin + t*span)))
		if v < exactMax+1 {
			v = exactMax + 1
		}
		s.LUT[code] = v
	}
	return s
}

func (s *logQSpec) encodeInt(c int64) int {
	if c <= 0 {
		return 0
	}
	if c <= s.ExactMax {
		return int(c)
	}
	if c >= s.MaxCount {
		return s.MaxCode
	}
	span := s.LogMax - s.LogMin
	if span <= 0 {
		return int(s.ExactMax + 1)
	}
	steps := float64(s.MaxCode - int(s.ExactMax+1))
	code := int(s.ExactMax+1) + int(math.Round(steps*(math.Log(float64(c))-s.LogMin)/span))
	if code < int(s.ExactMax+1) {
		code = int(s.ExactMax + 1)
	}
	if code > s.MaxCode {
		code = s.MaxCode
	}
	return code
}

func (s *logQSpec) encode(c int64) uint8 {
	v := s.encodeInt(c)
	if v > 255 {
		return 255
	}
	return uint8(v)
}

func (s *logQSpec) roundTrip(c int64) int64 {
	if c <= 0 {
		return 0
	}
	return s.LUT[s.encodeInt(c)]
}

// ---------------------------------------------------------------- prob8 (条件付き確率比の 8-bit 対数量子化)

const prob8LogMin = -18.0

var prob8LUT [256]float64

func init() {
	prob8LUT[0] = 0.0
	for code := 1; code <= 255; code++ {
		lp := prob8LogMin + float64(code-1)/254.0*(-prob8LogMin)
		prob8LUT[code] = math.Exp(lp)
	}
}

func encodeProb8(cChild, cParent float64) uint8 {
	if cChild <= 0 {
		return 0
	}
	if cParent < cChild {
		cParent = cChild
	}
	if cParent <= 0 {
		return 255
	}
	lp := math.Log(cChild / cParent)
	if lp <= prob8LogMin {
		return 1
	}
	if lp >= 0.0 {
		return 255
	}
	code := 1 + int(math.Round(254.0*(lp-prob8LogMin)/(-prob8LogMin)))
	if code < 1 {
		code = 1
	} else if code > 255 {
		code = 255
	}
	return uint8(code)
}

func prob8Reconstruct(rawChild, exactParent, hatParent float64) float64 {
	if rawChild <= 0 {
		return 0
	}
	if exactParent < rawChild {
		exactParent = rawChild
	}
	if hatParent <= 0 {
		hatParent = exactParent
	}
	code := encodeProb8(rawChild, exactParent)
	v := math.Round(hatParent * prob8LUT[code])
	if v < 1.0 {
		v = 1.0
	}
	if v > hatParent {
		v = hatParent
	}
	return v
}

// buildChar1KeySet: chars_map.bin + bosChar + eosChar から 1 文字 (c1) の charHash キー集合を作る。
func buildChar1KeySet(td string) map[uint64]bool {
	set := map[uint64]bool{
		charHash([]uint64{bosChar}): true,
		charHash([]uint64{eosChar}): true,
	}
	if b, err := os.ReadFile(filepath.Join(td, "chars_map.bin")); err == nil {
		for i := 0; i+4 <= len(b); i += 4 {
			r := uint64(binary.LittleEndian.Uint32(b[i:]))
			set[charHash([]uint64{r})] = true
		}
	}
	return set
}

// buildCword1KeySet: 語彙中の内容語 + eosHash から 1-gram の cwordGramHash1 キー集合を作る。
func buildCword1KeySet(words []string) map[uint64]bool {
	set := make(map[uint64]bool, len(words)/2)
	set[cwordGramHash1(eosHash)] = true
	for _, w := range words {
		nw := normWord(w)
		if isContentCword(nw) {
			set[cwordGramHash1(tokH(nw))] = true
		}
	}
	return set
}

func makeSpecByMode(mode string, maxCount int64) *logQSpec {
	switch mode {
	case "log8":
		return newLog8Spec(maxCount)
	case "log9":
		return newLog9Spec(maxCount)
	case "log11":
		return newLog11Spec(maxCount)
	case "log12":
		return newLog12Spec(maxCount)
	case "log16":
		return newLog16Spec(maxCount)
	default:
		panic("unsupported log quant mode: " + mode)
	}
}

// maxQuantizedCount: 量子化対象 (unquantSet に含まれない 2-gram 以上) のみから MaxCount を算出する。
func maxQuantizedCount(keys []uint64, c64 []int64, c32 []int32, unquantSet map[uint64]bool) int64 {
	var mx int64
	if c64 != nil {
		for i, c := range c64 {
			if c > mx && (unquantSet == nil || !unquantSet[keys[i]]) {
				mx = c
			}
		}
	} else {
		for i, c := range c32 {
			if int64(c) > mx && (unquantSet == nil || !unquantSet[keys[i]]) {
				mx = int64(c)
			}
		}
	}
	return mx
}

// applyQuantCounts: オンザフライカウント量子化 (log8 | log11 | log16 | prob8) を適用する。
func applyQuantCounts(st *Stats, mode string, maxes map[string]int64) {
	if mode == "" || mode == "none" {
		return
	}

	if mode == "prob8" {
		// N-gram 2-gram 以上は参照時に親比 prob8 で復元、親のない pair は log11 で量子化
		st.prob8Mode = true
		if st.ng != nil {
			st.ng.prob8Mode = true
		}
		if st.cwng != nil {
			st.cwng.prob8Mode = true
		}
		pairMax := maxQuantizedCount(st.pk, st.pc64, st.pc, nil)
		if m, ok := maxes["pair"]; ok && m > pairMax {
			pairMax = m
		}
		st.pairQuant = newLog11Spec(pairMax)
		if st.pc64 != nil {
			for i, c := range st.pc64 {
				if c > 0 {
					st.pc64[i] = st.pairQuant.roundTrip(c)
				}
			}
		}
		fmt.Printf("[quant:counts] applied prob8 (N-grams=prob8 [-18,0], pair=log11 max=%d)\n", st.pairQuant.MaxCount)
		return
	}

	if mode != "log8" && mode != "log9" && mode != "log11" && mode != "log12" && mode != "log16" {
		panic("unsupported -quant-counts: " + mode)
	}

	// 1-gram 集合を先に構築し、量子化対象 (2-gram 以上) のみから MaxCount を算出する
	var char1 map[uint64]bool
	if st.ng != nil {
		char1 = buildChar1KeySet(tablesDir())
		for _, w := range st.words {
			for _, r := range w {
				char1[charHash([]uint64{uint64(r)})] = true
			}
		}
		st.ng.char1Set = char1
	}
	var cw1 map[uint64]bool
	if st.cwng != nil {
		cw1 = buildCword1KeySet(st.words)
		st.cwng.cword1Set = cw1
	}

	biMax := maxQuantizedCount(st.bk, st.bc64, st.bc, nil)
	if m, ok := maxes["bigram"]; ok && m > biMax {
		biMax = m
	}
	pairMax := maxQuantizedCount(st.pk, st.pc64, st.pc, nil)
	if m, ok := maxes["pair"]; ok && m > pairMax {
		pairMax = m
	}
	st.biQuant = makeSpecByMode(mode, biMax)
	st.pairQuant = makeSpecByMode(mode, pairMax)
	if st.bc64 != nil {
		for i, c := range st.bc64 {
			if c > 0 {
				st.bc64[i] = st.biQuant.roundTrip(c)
			}
		}
	}
	if st.pc64 != nil {
		for i, c := range st.pc64 {
			if c > 0 {
				st.pc64[i] = st.pairQuant.roundTrip(c)
			}
		}
	}
	var wordMax, charMax, cwMax int64
	if st.ng != nil {
		wordMax = maxQuantizedCount(st.ng.wk, st.ng.wc64, st.ng.wc, nil)
		if m, ok := maxes["wordgram"]; ok && m > wordMax {
			wordMax = m
		}
		charMax = maxQuantizedCount(st.ng.ck, st.ng.cc64, st.ng.cc, char1)
		st.ng.wordQuant = makeSpecByMode(mode, wordMax)
		st.ng.charQuant = makeSpecByMode(mode, charMax)
		if st.ng.wc64 != nil {
			for i, c := range st.ng.wc64 {
				if c > 0 {
					st.ng.wc64[i] = st.ng.wordQuant.roundTrip(c)
				}
			}
		}
		if st.ng.cc64 != nil {
			for i, c := range st.ng.cc64 {
				if c > 0 && !char1[st.ng.ck[i]] {
					st.ng.cc64[i] = st.ng.charQuant.roundTrip(c)
				}
			}
		}
	}
	if st.cwng != nil {
		cwMax = maxQuantizedCount(st.cwng.keys, st.cwng.counts64, st.cwng.counts, cw1)
		st.cwng.quant = makeSpecByMode(mode, cwMax)
		if st.cwng.counts64 != nil {
			for i, c := range st.cwng.counts64 {
				if c > 0 && !cw1[st.cwng.keys[i]] {
					st.cwng.counts64[i] = st.cwng.quant.roundTrip(c)
				}
			}
		}
	}
	fmt.Printf("[quant:counts] applied %s (2+gram max: bi=%d pair=%d word=%d char=%d cword=%d)\n",
		mode, biMax, pairMax, wordMax, charMax, cwMax)
}

// NF4 (QLoRA / Dettmers 2023) 16 値正規分布量子化レベルと中間しきい値
var nf4Levels = [16]float32{
	-1.0,
	-0.6961928009986877,
	-0.5250730514526367,
	-0.39491748809814453,
	-0.28444138169288635,
	-0.18477343022823334,
	-0.09105003625154495,
	0.0,
	0.07958029955625534,
	0.16093020141124725,
	0.24611230194568634,
	0.33791524171829224,
	0.44070982933044434,
	0.5626170039176941,
	0.7229568362236023,
	1.0,
}

var nf4Mids [15]float32

func init() {
	for i := 0; i < 15; i++ {
		nf4Mids[i] = 0.5 * (nf4Levels[i] + nf4Levels[i+1])
	}
}

func nf4Encode(x float32) uint8 {
	lo, hi := 0, 15
	for lo < hi {
		m := (lo + hi) >> 1
		if x > nf4Mids[m] {
			lo = m + 1
		} else {
			hi = m
		}
	}
	return uint8(lo)
}

// quantizeVectors: Vectors.mat を行 absmax スケール付きでインプレース量子化復元する (get / getRaw 両方に効く)。
func quantizeVectors(v *Vectors, mode string) {
	if v == nil || mode == "" || mode == "none" {
		return
	}
	if mode != "int8" && mode != "nf4" {
		panic("unsupported -quant-w2v: " + mode)
	}
	dim := v.dim
	nRows := len(v.mat) / dim
	for r := 0; r < nRows; r++ {
		row := v.mat[r*dim : (r+1)*dim]
		var amax float32
		for _, x := range row {
			ax := float32(math.Abs(float64(x)))
			if ax > amax {
				amax = ax
			}
		}
		if !(amax > 0) {
			continue
		}
		if mode == "int8" {
			inv := float32(127.0) / amax
			scale := amax / float32(127.0)
			for i, x := range row {
				q := math.Round(float64(x * inv))
				if q < -127 {
					q = -127
				} else if q > 127 {
					q = 127
				}
				row[i] = float32(q) * scale
			}
		} else {
			inv := float32(1.0) / amax
			for i, x := range row {
				q := nf4Encode(x * inv)
				row[i] = nf4Levels[q] * amax
			}
		}
	}
	v.rebuildUnit()
}

func isChar1Rune(s string) bool {
	return utf8.RuneCountInString(s) == 1
}
