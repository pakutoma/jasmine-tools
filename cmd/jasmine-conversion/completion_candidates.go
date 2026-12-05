package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode/utf16"
	"unicode/utf8"
)

// completionCandidate matches CompletionRanking.Candidate JSON serialization used by
// training/completion/*.py and CompletionCandidates.java.
type completionCandidate struct {
	Surface            string    `json:"surface"`
	Readings           []string  `json:"readings"`
	Reading            *string   `json:"reading,omitempty"`
	HistoryReading     *string   `json:"historyReading,omitempty"`
	Exact              int       `json:"exact"`
	Completion         int       `json:"completion"`
	HistoryRank        int       `json:"historyRank,omitempty"`
	ExactCost          *int      `json:"exactCost,omitempty"`
	Cost               *int      `json:"cost,omitempty"`
	BaseDecisionMargin *float64  `json:"baseDecisionMargin,omitempty"`
	Context            []float64 `json:"context,omitempty"`
}

type completionRule struct {
	Insertion        float64   `json:"insertion"`
	SourceRank       float64   `json:"source_rank"`
	InputBonus       float64   `json:"input_bonus"`
	LengthCost       float64   `json:"length_cost"`
	Logarithmic      bool      `json:"logarithmic"`
	HistoryInsertion float64   `json:"history_insertion"`
	HistoryRecency   float64   `json:"history_recency"`
	HistoryLength    float64   `json:"history_length"`
	Weights          []float64 `json:"weights,omitempty"`
}

func defaultCompletionRule() completionRule {
	return completionRule{
		Insertion:        0.8,
		SourceRank:       1.0,
		InputBonus:       0.25,
		LengthCost:       0.5,
		Logarithmic:      false,
		HistoryInsertion: 0.0,
		HistoryRecency:   0.25,
		HistoryLength:    0.5,
	}
}

func (r *completionRule) score(c *completionCandidate, n int, allowCompletion, historyActive bool) float64 {
	sc := math.Inf(1)
	if c.Exact != 0 {
		sc = float64(c.Exact)
	}
	if allowCompletion && c.Completion != 0 && c.Reading != nil {
		extra := float64(utf8.RuneCountInString(*c.Reading) - n)
		if r.Logarithmic {
			extra = math.Log1p(extra)
		}
		bonusLen := n - 3
		if bonusLen > 5 {
			bonusLen = 5
		}
		raw := r.Insertion + r.SourceRank*float64(c.Completion-1) + r.LengthCost*extra - r.InputBonus*float64(bonusLen)
		if raw < sc {
			sc = raw
		}
	}
	if historyActive && c.HistoryReading != nil {
		hist := r.HistoryInsertion + r.HistoryRecency*math.Log(float64(c.HistoryRank)) + r.HistoryLength*float64(utf8.RuneCountInString(*c.HistoryReading)-n)
		if hist < sc {
			sc = hist
		}
	}
	return -sc
}

type completionReleaseSpec struct {
	Method      string         `json:"method"`
	Variant     string         `json:"variant,omitempty"`
	Minimum     int            `json:"minimum"`
	Bias        float64        `json:"bias"`
	Reserve     bool           `json:"reserve"`
	Rule        completionRule `json:"rule"`
	Weights     []float64      `json:"weights,omitempty"`
	Model       string         `json:"model,omitempty"`
	ModelSHA256 string         `json:"model_sha256,omitempty"`
}

var completionFeatureNames = []string{
	"exact_rank", "completion_rank", "input_length", "completion_length", "is_exact", "is_completion",
	"log_uni", "log_word2", "log_word3", "log_char2", "log_char3", "log_char4", "left_length", "pool_size",
	"exact_cost_gap", "completion_cost_gap", "previous_rank", "rank_change", "new_surface", "became_exact",
	"history_rank", "history_length", "history_exact", "exact_cost", "dictionary_cost", "exact_cost_per_kana",
	"dictionary_cost_per_kana", "second_minus_first_exact_cost", "first_minus_second_rule_score",
	"base_decision_margin", "surface_length", "han_fraction", "hiragana_fraction", "katakana_fraction",
	"latin_digit_fraction", "full_reading_length", "typed_fraction", "exact_count", "completion_count",
	"exact_and_completion", "log_bigram_minus_unigram", "log_trigram_minus_bigram", "word_bigram_seen",
	"word_trigram_seen", "has_left", "sentence_start",
}

type completionContext struct {
	st    *Stats
	older int
	prev  int
	chars []int
}

func newCompletionContext(st *Stats, seg *segmenter, left string, characterCounts bool) *completionContext {
	words := seg.segment(left)
	prev, older := st.BOS, st.BOS
	if len(words) >= 1 {
		prev = st.idOf(words[len(words)-1])
	}
	if len(words) >= 2 {
		older = st.idOf(words[len(words)-2])
	}
	var chars []int
	if characterCounts {
		runes := []rune(left)
		start := len(runes) - 3
		if start < 0 {
			start = 0
		}
		tail := runes[start:]
		chars = make([]int, len(tail)+1)
		for i, r := range tail {
			chars[i] = packCharID(st.packV2, r)
		}
	}
	return &completionContext{st: st, older: older, prev: prev, chars: chars}
}

func packCharID(r *PackV2Reader, ch rune) int {
	if r == nil || !r.HasChr {
		return -1
	}
	if id, ok := r.CharMap[uint32(ch)]; ok {
		return id
	}
	return -1
}

func (ctx *completionContext) features(surface string) []float64 {
	id := ctx.st.idOf(surface)
	var uni, bi, tri int64
	if id >= 0 {
		uni = ctx.st.uni[id]
		if ctx.st.packV2 != nil {
			bi = ctx.st.packV2.Bigram(ctx.prev, id)
			tri = ctx.st.packV2.Trigram(ctx.older, ctx.prev, id)
		}
	}
	f := []float64{
		math.Log1p(float64(uni)),
		math.Log1p(float64(bi)),
		math.Log1p(float64(tri)),
		0, 0, 0,
	}
	if ctx.chars == nil || surface == "" {
		return f
	}
	firstRune, _ := utf8.DecodeRuneInString(surface)
	ctx.chars[len(ctx.chars)-1] = packCharID(ctx.st.packV2, firstRune)
	maxN := len(ctx.chars)
	if maxN > 4 {
		maxN = 4
	}
	for n := 2; n <= maxN; n++ {
		cnt := ctx.st.packV2.CharCount(ctx.chars[len(ctx.chars)-n:])
		f[n+1] = math.Log1p(float64(cnt))
	}
	return f
}

type completionRanked struct {
	candidate *completionCandidate
	score     float64
}

type completionRanker struct {
	rule            completionRule
	model           *lgbModel
	st              *Stats
	seg             *segmenter
	variant         string
	exactBias       float64
	protect         bool
	minimum         int
	columns         []int
	expanded        bool
	useStats        bool
	usePrev         bool
	traceMargin     bool
	useCharCounts   bool
	useSurfaceShape bool
	lastInput       string
	lastLeft        string
	hasLast         bool
	context         *completionContext
	previousRanks   map[string][3]int
	lastRanks       map[string][3]int
}

func fileSHA256Hex(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func safeRelativeModelPath(dir, rel string) (string, error) {
	if rel == "" || filepath.IsAbs(rel) {
		return "", fmt.Errorf("invalid model path: %q", rel)
	}
	cleanDir, err := filepath.Abs(dir)
	if err != nil {
		return "", err
	}
	if realDir, err := filepath.EvalSymlinks(cleanDir); err == nil {
		cleanDir = realDir
	}
	joined := filepath.Clean(filepath.Join(cleanDir, rel))
	within, err := filepath.Rel(cleanDir, joined)
	if err != nil || within == ".." || strings.HasPrefix(within, ".."+string(os.PathSeparator)) {
		return "", fmt.Errorf("model path escapes release directory: %q", rel)
	}
	realJoined, err := filepath.EvalSymlinks(joined)
	if err != nil {
		return "", err
	}
	withinReal, err := filepath.Rel(cleanDir, realJoined)
	if err != nil || withinReal == ".." || strings.HasPrefix(withinReal, ".."+string(os.PathSeparator)) {
		return "", fmt.Errorf("resolved model path escapes release directory: %q", rel)
	}
	return realJoined, nil
}

func openCompletionRelease(selectionPath string, st *Stats, seg *segmenter) (*completionRanker, error) {
	raw, err := os.ReadFile(selectionPath)
	if err != nil {
		return nil, err
	}
	spec := completionReleaseSpec{Rule: defaultCompletionRule()}
	if err := json.Unmarshal(raw, &spec); err != nil {
		return nil, err
	}
	return newCompletionRankerFromSpec(spec, filepath.Dir(selectionPath), st, seg)
}

func newCompletionRankerFromSpec(spec completionReleaseSpec, dir string, st *Stats, seg *segmenter) (*completionRanker, error) {
	switch spec.Method {
	case "A", "B", "B+", "C", "D0", "D1":
	default:
		return nil, fmt.Errorf("unsupported completion ranking method: %q", spec.Method)
	}
	rule := spec.Rule
	if spec.Method == "B+" {
		if len(spec.Weights) > 0 {
			rule.Weights = spec.Weights
		}
		if len(rule.Weights) != 9 {
			return nil, fmt.Errorf("expected 9 additive B+ weights, got %d", len(rule.Weights))
		}
	}
	var model *lgbModel
	if spec.Method != "A" && spec.Method != "B" && spec.Method != "B+" {
		modelPath, err := safeRelativeModelPath(dir, spec.Model)
		if err != nil {
			return nil, err
		}
		actual, err := fileSHA256Hex(modelPath)
		if err != nil {
			return nil, err
		}
		if !strings.EqualFold(actual, spec.ModelSHA256) {
			return nil, fmt.Errorf("completion model digest differs from release selection: got %s want %s", actual, spec.ModelSHA256)
		}
		model = loadLGBM(modelPath)
	}
	return newCompletionRanker(rule, spec.Method, model, st, seg, spec.Bias, spec.Reserve, spec.Minimum)
}

func newCompletionRanker(rule completionRule, variant string, model *lgbModel, st *Stats, seg *segmenter, exactBias float64, protect bool, minimum int) (*completionRanker, error) {
	var names []string
	if model != nil {
		names = model.featureNames
	}
	columns := make([]int, len(names))
	extra := false
	stats := variant == "B+"
	prev := false
	shape := false
	charCounts := variant == "B+" && (rule.Weights[3] != 0 || rule.Weights[4] != 0 || rule.Weights[5] != 0)
	traceMargin := false
	seen := make(map[string]bool, len(names))
	for i, name := range names {
		if seen[name] {
			return nil, fmt.Errorf("duplicate feature %q", name)
		}
		seen[name] = true
		j := slices.Index(completionFeatureNames, name)
		if j < 0 {
			return nil, fmt.Errorf("unexpected feature %q", name)
		}
		columns[i] = j
		if j >= 23 {
			extra = true
		}
		if (j >= 6 && j <= 11) || (j >= 40 && j <= 43) {
			stats = true
		}
		if j >= 9 && j <= 11 {
			charCounts = true
		}
		if j >= 30 && j <= 34 {
			shape = true
		}
		if j >= 16 && j <= 19 {
			prev = true
		}
		if name == "base_decision_margin" {
			traceMargin = true
		}
	}
	if prev && variant != "D1" {
		return nil, fmt.Errorf("previous-key features require D1")
	}
	return &completionRanker{
		rule:            rule,
		model:           model,
		st:              st,
		seg:             seg,
		variant:         variant,
		exactBias:       exactBias,
		protect:         protect,
		minimum:         minimum,
		columns:         columns,
		expanded:        extra,
		useStats:        stats,
		usePrev:         prev,
		traceMargin:     traceMargin,
		useCharCounts:   charCounts,
		useSurfaceShape: shape,
	}, nil
}

func (r *completionRanker) reset() {
	r.previousRanks = nil
	r.lastRanks = nil
	r.lastInput = ""
	r.lastLeft = ""
	r.hasLast = false
	r.context = nil
}

func withinRune(cp, low, high rune) bool { return cp >= low && cp <= high }

func fillSurfaceShapeFeatures(x []float64, surface string) {
	size := utf8.RuneCountInString(surface)
	x[30] = float64(size)
	x[31], x[32], x[33], x[34] = 0, 0, 0, 0
	for _, c := range surface {
		switch {
		case withinRune(c, 0x3400, 0x4dbf) || withinRune(c, 0x4e00, 0x9fff) || withinRune(c, 0xf900, 0xfaff) || withinRune(c, 0x20000, 0x2fa1f) || withinRune(c, 0x30000, 0x323af):
			x[31]++
		case withinRune(c, 0x3040, 0x309f):
			x[32]++
		case withinRune(c, 0x30a0, 0x30ff) || withinRune(c, 0xff66, 0xff9f):
			x[33]++
		case withinRune(c, 'a', 'z') || withinRune(c, 'A', 'Z') || withinRune(c, '0', '9') || withinRune(c, 0xff10, 0xff19) || withinRune(c, 0xff21, 0xff3a) || withinRune(c, 0xff41, 0xff5a):
			x[34]++
		}
	}
	denom := float64(max(1, size))
	for j := 31; j <= 34; j++ {
		x[j] /= denom
	}
}

func exactPriority(c *completionCandidate, text string) uint64 {
	if c.Exact > 0 {
		return uint64(c.Exact)
	}
	if c.HistoryRank > 0 && c.HistoryReading != nil && *c.HistoryReading == text {
		return (1 << 32) + uint64(c.HistoryRank)
	}
	return math.MaxUint64
}

func lastRune(s string) rune {
	r, _ := utf8.DecodeLastRuneInString(s)
	return r
}

func trimLastRune(s string) string {
	_, sz := utf8.DecodeLastRuneInString(s)
	return s[:len(s)-sz]
}

func (r *completionRanker) rank(left, text string, observed []*completionCandidate) []completionRanked {
	if text == "" {
		r.reset()
		return nil
	}
	if !r.hasLast || text != r.lastInput || left != r.lastLeft {
		if r.hasLast && left == r.lastLeft && trimLastRune(text) == r.lastInput {
			r.previousRanks = r.lastRanks
		} else {
			r.reset()
		}
		r.lastInput = text
		r.lastLeft = left
		r.hasLast = true
	}
	n := utf8.RuneCountInString(text)
	allow := n >= r.minimum
	if r.useStats && r.context == nil && r.st != nil {
		r.context = newCompletionContext(r.st, r.seg, left, r.useCharCounts)
	}
	pool := make([]*completionCandidate, 0, len(observed))
	minExact, minCost := math.MaxInt, math.MaxInt
	exactCount, completionCount := 0, 0
	var first, second *completionCandidate
	for _, c := range observed {
		histExact := c.HistoryRank > 0 && (allow || (c.HistoryReading != nil && *c.HistoryReading == text))
		if c.Exact == 0 && !(allow && c.Completion != 0) && !histExact {
			continue
		}
		if r.variant == "A" && c.Exact == 0 {
			continue
		}
		pool = append(pool, c)
		if c.Exact > 0 {
			if c.ExactCost != nil && *c.ExactCost < minExact {
				minExact = *c.ExactCost
			}
			exactCount++
			if first == nil || c.Exact < first.Exact {
				second = first
				first = c
			} else if second == nil || c.Exact < second.Exact {
				second = c
			}
		}
		if allow && c.Completion > 0 {
			if c.Cost != nil && *c.Cost < minCost {
				minCost = *c.Cost
			}
			completionCount++
		}
	}
	baseline := make([]completionRanked, len(pool))
	for i, c := range pool {
		hist := c.HistoryRank > 0 && (allow || (c.HistoryReading != nil && *c.HistoryReading == text))
		sc := r.rule.score(c, n, allow, hist)
		if r.variant == "A" {
			sc = -float64(c.Exact)
		}
		baseline[i] = completionRanked{candidate: c, score: sc}
	}
	sortDesc := func(rows []completionRanked) {
		sort.SliceStable(rows, func(i, j int) bool {
			return rows[i].score > rows[j].score
		})
	}
	sortDesc(baseline)
	result := baseline
	ctxFeatures := func(c *completionCandidate) []float64 {
		if len(c.Context) >= 6 {
			return c.Context
		}
		return r.context.features(c.Surface)
	}
	if r.variant == "B+" {
		result = make([]completionRanked, len(pool))
		for i, c := range pool {
			hist := c.HistoryRank > 0 && (allow || (c.HistoryReading != nil && *c.HistoryReading == text))
			f := ctxFeatures(c)
			sc := r.rule.score(c, n, allow, hist)
			for j := 0; j < 6; j++ {
				sc += r.rule.Weights[j] * float64(float32(f[j]))
			}
			if c.Exact > 0 && c.ExactCost != nil {
				sc += r.rule.Weights[6]*float64(float32(*c.ExactCost-minExact)/1000.0) + r.rule.Weights[8]
			}
			if allow && c.Completion > 0 && c.Cost != nil {
				sc += r.rule.Weights[7] * float64(float32(*c.Cost-minCost)/1000.0)
			}
			result[i] = completionRanked{candidate: c, score: sc}
		}
		sortDesc(result)
	} else if r.model != nil {
		var current map[string][3]int
		if r.usePrev {
			current = make(map[string][3]int, len(baseline))
			for i, row := range baseline {
				comp := 0
				if allow {
					comp = row.candidate.Completion
				}
				current[row.candidate.Surface] = [3]int{i + 1, comp, row.candidate.Exact}
			}
		}
		result = make([]completionRanked, len(pool))
		scoreGap := math.NaN()
		if r.expanded && second != nil {
			h1 := first.HistoryRank > 0 && (allow || (first.HistoryReading != nil && *first.HistoryReading == text))
			h2 := second.HistoryRank > 0 && (allow || (second.HistoryReading != nil && *second.HistoryReading == text))
			scoreGap = r.rule.score(first, n, allow, h1) - r.rule.score(second, n, allow, h2)
		}
		xLen := 23
		if r.expanded {
			xLen = len(completionFeatureNames)
		}
		x := make([]float64, xLen)
		selected := make([]float32, len(r.columns))
		leftLen := float64(utf8.RuneCountInString(left))
		sentStart := 0.0
		if left == "" || strings.ContainsRune("。！？!?\n", lastRune(left)) {
			sentStart = 1.0
		}
		hasLeft := 0.0
		if left != "" {
			hasLeft = 1.0
		}
		for idx, c := range pool {
			e := c.Exact
			p := 0
			if allow {
				p = c.Completion
			}
			if e == 0 {
				x[0] = math.NaN()
			} else {
				x[0] = float64(e)
			}
			if p == 0 {
				x[1] = math.NaN()
			} else {
				x[1] = float64(p)
			}
			x[2] = float64(n)
			if p == 0 || c.Reading == nil {
				x[3] = 0
			} else {
				x[3] = float64(utf8.RuneCountInString(*c.Reading) - n)
			}
			if e > 0 {
				x[4] = 1
			} else {
				x[4] = 0
			}
			if p > 0 {
				x[5] = 1
			} else {
				x[5] = 0
			}
			if r.useStats {
				copy(x[6:12], ctxFeatures(c))
			}
			x[12] = leftLen
			x[13] = float64(len(pool))
			if e == 0 || c.ExactCost == nil {
				x[14] = math.NaN()
			} else {
				x[14] = float64(*c.ExactCost - minExact)
			}
			if p == 0 || c.Cost == nil {
				x[15] = math.NaN()
			} else {
				x[15] = float64(*c.Cost - minCost)
			}
			if r.usePrev {
				if prev, ok := r.previousRanks[c.Surface]; ok {
					x[16] = float64(prev[0])
					x[17] = float64(prev[0] - current[c.Surface][0])
					x[18] = 0
					if prev[1] > 0 && prev[2] == 0 && e > 0 {
						x[19] = 1
					} else {
						x[19] = 0
					}
				} else {
					x[16] = math.NaN()
					x[17] = math.NaN()
					x[18] = 1
					x[19] = 0
				}
			}
			hist := c.HistoryRank > 0 && (allow || (c.HistoryReading != nil && *c.HistoryReading == text))
			if hist && c.HistoryReading != nil {
				x[20] = float64(c.HistoryRank)
				x[21] = float64(utf8.RuneCountInString(*c.HistoryReading) - n)
				if x[21] == 0 {
					x[22] = 1
				} else {
					x[22] = 0
				}
			} else {
				x[20] = math.NaN()
				x[21] = 0
				x[22] = 0
			}
			if r.expanded {
				full := n
				if p != 0 && c.Reading != nil {
					full = utf8.RuneCountInString(*c.Reading)
				}
				if e == 0 || c.ExactCost == nil {
					x[23] = math.NaN()
				} else {
					x[23] = float64(*c.ExactCost)
				}
				if p == 0 || c.Cost == nil {
					x[24] = math.NaN()
				} else {
					x[24] = float64(*c.Cost)
				}
				x[25] = x[23] / float64(n)
				x[26] = x[24] / float64(full)
				if second == nil || first == nil || first.ExactCost == nil || second.ExactCost == nil {
					x[27] = math.NaN()
				} else {
					x[27] = float64(*second.ExactCost - *first.ExactCost)
				}
				x[28] = scoreGap
				if first != nil && first.BaseDecisionMargin != nil {
					x[29] = *first.BaseDecisionMargin
				} else {
					x[29] = math.NaN()
				}
				if r.useSurfaceShape {
					fillSurfaceShapeFeatures(x, c.Surface)
				}
				x[35] = float64(full)
				x[36] = float64(n) / float64(full)
				x[37] = float64(exactCount)
				x[38] = float64(completionCount)
				if e > 0 && p > 0 {
					x[39] = 1
				} else {
					x[39] = 0
				}
				x[40] = x[7] - x[6]
				x[41] = x[8] - x[7]
				if x[7] > 0 {
					x[42] = 1
				} else {
					x[42] = 0
				}
				if x[8] > 0 {
					x[43] = 1
				} else {
					x[43] = 0
				}
				x[44] = hasLeft
				x[45] = sentStart
			}
			for i, col := range r.columns {
				selected[i] = float32(x[col])
			}
			sc := r.model.predict(selected)
			if e > 0 {
				sc += r.exactBias
			}
			result[idx] = completionRanked{candidate: c, score: sc}
		}
		sortDesc(result)
		if r.usePrev {
			r.lastRanks = current
		}
	}
	if r.protect && len(result) > 3 {
		anyExact := false
		for i := 0; i < 3; i++ {
			if exactPriority(result[i].candidate, text) < math.MaxUint64 {
				anyExact = true
				break
			}
		}
		if !anyExact {
			best := -1
			bestPrio := uint64(math.MaxUint64)
			for i := 3; i < len(result); i++ {
				prio := exactPriority(result[i].candidate, text)
				if prio < bestPrio {
					best = i
					bestPrio = prio
				}
			}
			if best >= 0 {
				chosen := result[best]
				copy(result[3:best+1], result[2:best])
				result[2] = chosen
			}
		}
	}
	return result
}

type nbestConversionPath struct {
	surface string
	words   []latticeWord
}

type oneEditAlt struct {
	j         int
	altWordID int
	margin    float64
	laGap     int64
}

// buildDraftItemFromReplay builds a draftItem matching JasmineConversionDraftConverter's
// backward Viterbi over UTF-16 word positions.
func buildDraftItemFromReplay(id, left, reading string, rwords []replayWord, conn *matrix) *draftItem {
	n := len(utf16.Encode([]rune(reading)))
	words := make([]latticeWord, len(rwords))
	byEnd := make([][]int, n+1)
	for i, rw := range rwords {
		words[i] = latticeWord{
			surf:  rw.Surface,
			start: rw.Start,
			len:   rw.Length,
			lid:   rw.LeftID,
			rid:   rw.RightID,
			cost:  rw.Cost,
			g:     backwardInf,
			next:  -1,
		}
		end := rw.Start + rw.Length
		if rw.Start >= 0 && rw.Length > 0 && end <= n {
			byEnd[end] = append(byEnd[end], i)
		}
	}
	byStartAll := make([][]int, n+1)
	for i := range words {
		if words[i].start >= 0 && words[i].start <= n {
			byStartAll[words[i].start] = append(byStartAll[words[i].start], i)
		}
	}
	for _, i := range byEnd[n] {
		words[i].g = int64(conn.m[words[i].rid*conn.size+0])
		words[i].next = -1
	}
	for pos := n - 1; pos >= 0; pos-- {
		for _, i := range byEnd[pos] {
			best := int64(backwardInf)
			bestNext := -1
			rid := words[i].rid
			for _, j := range byStartAll[pos] {
				if words[j].g == backwardInf {
					continue
				}
				c := int64(conn.m[rid*conn.size+words[j].lid]) + int64(words[j].cost) + words[j].g
				if c < best {
					best = c
					bestNext = j
				}
			}
			words[i].g = best
			words[i].next = bestNext
		}
	}
	byStart := map[int][]int{}
	for i := range words {
		if words[i].g != backwardInf {
			byStart[words[i].start] = append(byStart[words[i].start], i)
		}
	}
	return &draftItem{
		ID:      id,
		Left:    left,
		Reading: reading,
		Words:   words,
		byStart: byStart,
		conn:    conn,
	}
}

// convertNBest mirrors JasmineConversionDraftConverter.convertNBest (nBest=4, tau=0.0)
// and optionally returns the minimum local winner/runner-up tree-score margin on the greedy path.
func (d *itemDecisions) convertNBest(variant string, nBest int, traceMargin bool) ([]nbestConversionPath, *float64) {
	if nBest <= 0 {
		return nil, nil
	}
	it := d.it
	path := it.d0()
	if len(path) == 0 {
		return nil, nil
	}
	n := len(utf16.Encode([]rune(it.Reading)))
	var oneEditAlts []oneEditAlt
	minMargin := math.Inf(1)

	for j := 0; j < len(path); j++ {
		hf := d.features(path[:j])
		if hf.X == nil {
			continue
		}
		s := d.score(variant, hf)
		if traceMargin && len(s) >= 2 {
			best1, best2 := math.Inf(-1), math.Inf(-1)
			for _, v := range s {
				if v > best1 {
					best2 = best1
					best1 = v
				} else if v > best2 {
					best2 = v
				}
			}
			if diff := best1 - best2; diff < minMargin {
				minMargin = diff
			}
		}
		best := 0
		bestScore := math.Inf(-1)
		for k, sc := range s {
			if sc > bestScore {
				bestScore = sc
				best = k
			}
		}
		chosen := hf.d0
		if best != hf.d0 && bestScore-s[hf.d0] > 0.0 {
			chosen = best
		}
		chosenScore := s[chosen]
		if nBest > 1 {
			prev := -1
			if j > 0 {
				prev = path[j-1]
			}
			d0La := it.la(prev, hf.idx[hf.d0])
			for k := range s {
				if k == chosen {
					continue
				}
				oneEditAlts = append(oneEditAlts, oneEditAlt{
					j:         j,
					altWordID: hf.idx[k],
					margin:    chosenScore - s[k],
					laGap:     it.la(prev, hf.idx[k]) - d0La,
				})
			}
		}
		if chosen != hf.d0 {
			path = append(slices.Clone(path[:j]), it.follow(hf.idx[best])...)
		}
	}

	var marginPtr *float64
	if traceMargin && !math.IsInf(minMargin, 0) && !math.IsNaN(minMargin) {
		v := minMargin
		marginPtr = &v
	}

	makePath := func(ids []int) nbestConversionPath {
		ws := make([]latticeWord, len(ids))
		var sb strings.Builder
		for i, id := range ids {
			ws[i] = it.Words[id]
			sb.WriteString(ws[i].surf)
		}
		return nbestConversionPath{surface: sb.String(), words: ws}
	}

	results := make([]nbestConversionPath, 0, nBest)
	seen := make(map[string]bool, nBest*2)
	top1 := makePath(path)
	seen[top1.surface] = true
	results = append(results, top1)

	if len(oneEditAlts) > 0 && len(results) < nBest {
		pathIndexByStart := make([]int, n+1)
		for i := range pathIndexByStart {
			pathIndexByStart[i] = -1
		}
		for m, id := range path {
			sp := it.Words[id].start
			if sp >= 0 && sp <= n {
				pathIndexByStart[sp] = m
			}
		}
		sort.SliceStable(oneEditAlts, func(a, b int) bool {
			if oneEditAlts[a].margin != oneEditAlts[b].margin {
				return oneEditAlts[a].margin < oneEditAlts[b].margin
			}
			return oneEditAlts[a].laGap < oneEditAlts[b].laGap
		})
		for _, alt := range oneEditAlts {
			if len(results) >= nBest {
				break
			}
			altPath := make([]int, 0, len(path)+2)
			altPath = append(altPath, path[:alt.j]...)
			for cur := alt.altWordID; cur >= 0; {
				altPath = append(altPath, cur)
				w := it.Words[cur]
				endPos := w.start + w.len
				if endPos >= 0 && endPos < n {
					m := pathIndexByStart[endPos]
					if m > alt.j && w.rid == it.Words[path[m-1]].rid {
						altPath = append(altPath, path[m:]...)
						break
					}
				}
				cur = w.next
			}
			cand := makePath(altPath)
			if !seen[cand.surface] {
				seen[cand.surface] = true
				results = append(results, cand)
			}
		}
	}
	return results, marginPtr
}

func buildCandidatePool(exact []nbestConversionPath, hits []completionEntry, conn *matrix) []*completionCandidate {
	pool := make([]*completionCandidate, 0, len(exact)+len(hits))
	bySurface := make(map[string]*completionCandidate, len(exact)+len(hits))
	for _, p := range exact {
		if _, exists := bySurface[p.surface]; exists {
			continue
		}
		previous := 0
		cost := 0
		for _, w := range p.words {
			cost += int(conn.m[previous*conn.size+w.lid]) + w.cost
			previous = w.rid
		}
		cost += int(conn.m[previous*conn.size+0])
		ec := cost
		c := &completionCandidate{
			Surface:   p.surface,
			Readings:  []string{},
			Exact:     len(pool) + 1,
			ExactCost: &ec,
		}
		bySurface[p.surface] = c
		pool = append(pool, c)
	}
	rank := 0
	for _, hit := range hits {
		c, ok := bySurface[hit.Surface]
		if !ok {
			c = &completionCandidate{Surface: hit.Surface, Readings: []string{}}
			bySurface[hit.Surface] = c
			pool = append(pool, c)
		}
		c.Readings = append(c.Readings, hit.Reading)
		if c.Completion == 0 {
			rank++
			c.Completion = rank
			hc := hit.Cost
			hr := hit.Reading
			c.Cost = &hc
			c.Reading = &hr
		}
	}
	return pool
}

type poolStepOut struct {
	Input         string                 `json:"input"`
	Candidates    []*completionCandidate `json:"candidates"`
	GeneratedPair bool                   `json:"generated_pair"`
	CappedPair    bool                   `json:"capped_pair"`
}

type poolTargetOut struct {
	ID         string        `json:"id"`
	Start      int           `json:"start"`
	End        int           `json:"end"`
	Kind       string        `json:"kind"`
	Left       string        `json:"left"`
	Reading    string        `json:"reading"`
	Surface    string        `json:"surface"`
	InDict     bool          `json:"in_dict"`
	Probe      string        `json:"probe,omitempty"`
	SeenBefore *bool         `json:"seenBefore,omitempty"`
	Steps      []poolStepOut `json:"steps"`
}

type suggestStepOut struct {
	Input      string   `json:"input"`
	Candidates []string `json:"candidates"`
}

type suggestTargetOut struct {
	ID    string           `json:"id"`
	Steps []suggestStepOut `json:"steps"`
}

type historyEntry struct {
	reading string
	surface string
}

type docHistoryLRU struct {
	doc     string
	entries []historyEntry // oldest -> newest (max 64)
}

func (h *docHistoryLRU) resetIfDocChanged(id string) {
	doc := id
	if idx := strings.LastIndexByte(id, ':'); idx >= 0 {
		doc = id[:idx]
	}
	if doc != h.doc {
		h.doc = doc
		h.entries = h.entries[:0]
	}
}

func (h *docHistoryLRU) contains(e historyEntry) bool {
	return slices.Contains(h.entries, e)
}

func (h *docHistoryLRU) touch(e historyEntry) {
	if idx := slices.Index(h.entries, e); idx >= 0 {
		h.entries = append(h.entries[:idx], h.entries[idx+1:]...)
	}
	h.entries = append(h.entries, e)
	if len(h.entries) > 64 {
		h.entries = h.entries[len(h.entries)-64:]
	}
}

func applyHistoryToTarget(t *poolTargetOut, hist *docHistoryLRU, st *Stats, seg *segmenter) {
	hist.resetIfDocChanged(t.ID)
	committed := historyEntry{reading: t.Reading, surface: t.Surface}
	seen := hist.contains(committed)
	t.SeenBefore = &seen
	ctx := newCompletionContext(st, seg, t.Left, true)
	for si := range t.Steps {
		step := &t.Steps[si]
		input := step.Input
		bySurface := make(map[string]*completionCandidate, len(step.Candidates))
		for _, c := range step.Candidates {
			bySurface[c.Surface] = c
		}
		matched := 0
		for i := len(hist.entries) - 1; i >= 0 && matched < 4; i-- {
			entry := hist.entries[i]
			recencyRank := len(hist.entries) - i
			if !strings.HasPrefix(entry.reading, input) || (len(utf16.Encode([]rune(input))) < 2 && entry.reading != input) {
				continue
			}
			c := bySurface[entry.surface]
			if c != nil && c.HistoryRank > 0 {
				continue
			}
			if c == nil {
				c = &completionCandidate{
					Surface:  entry.surface,
					Readings: []string{},
					Context:  ctx.features(entry.surface),
				}
				step.Candidates = append(step.Candidates, c)
				bySurface[entry.surface] = c
			}
			hr := entry.reading
			c.HistoryRank = recencyRank
			c.HistoryReading = &hr
			matched++
		}
	}
	hist.touch(committed)
}

func cmdCompletionCandidates(args []string) {
	fs := flag.NewFlagSet("completion-candidates", flag.ExitOnError)
	packedDir := fs.String("packed-dir", "", "Pack v2 statistics directory")
	modelPath := fs.String("model", "", "base converter LightGBM model.txt (default: <packed-dir>/model.txt)")
	connPath := fs.String("conn", "", "connection.bin with adjacent connection.json")
	inPath := fs.String("in", "", "input JSONL (completion-replay lattices, or cold pool for -history)")
	outPath := fs.String("out", "", "output JSONL")
	confidence := fs.Bool("confidence", false, "record baseDecisionMargin on exact rank 1")
	historyMode := fs.Bool("history", false, "augment a cold word pool with 64-entry same-document LRU history")
	releasePath := fs.String("release", "", "rank observed lattices with a release selection.json")
	threads := fs.Int("threads", runtime.NumCPU(), "worker threads for parallel lattice processing")
	check(fs.Parse(args))

	if *packedDir == "" || *inPath == "" || *outPath == "" {
		panic("completion-candidates requires -packed-dir, -in, and -out")
	}
	if !*historyMode && *connPath == "" {
		panic("completion-candidates requires -conn unless -history is set")
	}
	if *confidence && (*historyMode || *releasePath != "") {
		panic("-confidence requires cold candidate pool generation")
	}
	if *historyMode && *releasePath != "" {
		panic("-history cannot be combined with -release")
	}
	if _, err := os.Stat(*outPath); err == nil {
		panic("output already exists: " + *outPath)
	} else if !os.IsNotExist(err) {
		check(err)
	}

	var conn *matrix
	if *connPath != "" {
		conn = loadMatrixFrom(*connPath)
	}
	st := loadStatsFromPackV2WithConn(*packedDir, conn)

	output, err := os.CreateTemp(filepath.Dir(*outPath), ".completion-pool-*.partial")
	check(err)
	defer os.Remove(output.Name())
	defer output.Close()
	writer := bufio.NewWriterSize(output, 1<<20)
	enc := json.NewEncoder(writer)
	enc.SetEscapeHTML(false)

	if *historyMode {
		f, err := os.Open(*inPath)
		check(err)
		defer f.Close()
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 65536), 1<<26)
		seg := &segmenter{st: st, cache: map[string][]string{}}
		hist := &docHistoryLRU{}
		written := 0
		for sc.Scan() {
			var t poolTargetOut
			check(json.Unmarshal(sc.Bytes(), &t))
			if t.Kind != "word" {
				continue
			}
			applyHistoryToTarget(&t, hist, st, seg)
			check(enc.Encode(&t))
			written++
		}
		check(sc.Err())
		check(writer.Flush())
		check(output.Close())
		check(publishReplay(output.Name(), *outPath))
		fmt.Fprintf(os.Stderr, "history_targets=%d\n", written)
		return
	}

	mp := *modelPath
	if mp == "" {
		mp = filepath.Join(*packedDir, "model.txt")
	}
	baseModel := loadLGBM(mp)
	const vkey = "model"
	models := map[string]*lgbModel{vkey: baseModel}
	cols := map[string][]int{vkey: modelCols(st, baseModel, vkey)}

	var releaseSpec *completionReleaseSpec
	var releaseDir string
	if *releasePath != "" {
		raw, err := os.ReadFile(*releasePath)
		check(err)
		spec := completionReleaseSpec{Rule: defaultCompletionRule()}
		check(json.Unmarshal(raw, &spec))
		releaseSpec = &spec
		releaseDir = filepath.Dir(*releasePath)
		// Validate release config eagerly before starting workers.
		_, err = newCompletionRankerFromSpec(spec, releaseDir, st, &segmenter{st: st, cache: map[string][]string{}})
		check(err)
	}

	nWorkers := *threads
	if nWorkers < 1 {
		nWorkers = 1
	}

	processTargetLine := func(raw []byte, seg *segmenter, ranker *completionRanker) ([]byte, int64, int64, int64, int64) {
		var t replayTarget
		check(json.Unmarshal(raw, &t))
		t0 := time.Now()
		var ctx *completionContext
		if ranker == nil {
			ctx = newCompletionContext(st, seg, t.Left, true)
		} else {
			ranker.reset()
		}
		featNs := time.Since(t0).Nanoseconds()

		if ranker != nil {
			out := suggestTargetOut{ID: t.ID, Steps: make([]suggestStepOut, len(t.Steps))}
			for si, step := range t.Steps {
				it := buildDraftItemFromReplay(t.ID, t.Left, step.Input, step.Words, conn)
				dec := newItemDecisions(st, it, "", seg, models, cols)
				paths, margin := dec.convertNBest(vkey, 4, ranker.traceMargin)
				pool := buildCandidatePool(paths, step.Completions, conn)
				if margin != nil && len(pool) > 0 && pool[0].Exact == 1 {
					pool[0].BaseDecisionMargin = margin
				}
				ranked := ranker.rank(t.Left, step.Input, pool)
				shown := make([]string, len(ranked))
				for ri, r := range ranked {
					shown[ri] = r.candidate.Surface
				}
				out.Steps[si] = suggestStepOut{Input: step.Input, Candidates: shown}
			}
			var buf strings.Builder
			e := json.NewEncoder(&buf)
			e.SetEscapeHTML(false)
			check(e.Encode(&out))
			return []byte(buf.String()), 0, 0, 0, featNs
		}

		var localGroups, localRows, localExactNs int64
		out := poolTargetOut{
			ID:      t.ID,
			Start:   t.Start,
			End:     t.End,
			Kind:    t.Kind,
			Left:    t.Left,
			Reading: t.Reading,
			Surface: t.Surface,
			InDict:  t.InDict,
			Probe:   t.Probe,
			Steps:   make([]poolStepOut, len(t.Steps)),
		}
		for si, step := range t.Steps {
			t1 := time.Now()
			it := buildDraftItemFromReplay(t.ID, t.Left, step.Input, step.Words, conn)
			dec := newItemDecisions(st, it, "", seg, models, cols)
			paths, margin := dec.convertNBest(vkey, 4, *confidence)
			localExactNs += time.Since(t1).Nanoseconds()

			t2 := time.Now()
			pool := buildCandidatePool(paths, step.Completions, conn)
			if margin != nil && len(pool) > 0 && pool[0].Exact == 1 {
				pool[0].BaseDecisionMargin = margin
			}
			for _, c := range pool {
				c.Context = ctx.features(c.Surface)
			}
			featNs += time.Since(t2).Nanoseconds()
			out.Steps[si] = poolStepOut{
				Input:         step.Input,
				Candidates:    pool,
				GeneratedPair: step.GeneratedPair,
				CappedPair:    step.CappedPair,
			}
			localGroups++
			localRows += int64(len(pool))
		}
		var buf strings.Builder
		e := json.NewEncoder(&buf)
		e.SetEscapeHTML(false)
		check(e.Encode(&out))
		return []byte(buf.String()), localGroups, localRows, localExactNs, featNs
	}

	var groupsTotal, rowsTotal int64
	var exactNsTotal, featNsTotal int64

	// Stream input in bounded batches so memory stays O(batchSize) instead of O(fileSize),
	// while preserving exact input order in the output JSONL.
	batchSize := max(nWorkers*4, 32)
	batch := make([][]byte, 0, batchSize)

	flushBatch := func() {
		if len(batch) == 0 {
			return
		}
		results := make([][]byte, len(batch))
		workers := min(nWorkers, len(batch))
		if workers == 1 {
			seg := &segmenter{st: st, cache: map[string][]string{}}
			var ranker *completionRanker
			if releaseSpec != nil {
				var err error
				ranker, err = newCompletionRankerFromSpec(*releaseSpec, releaseDir, st, seg)
				check(err)
			}
			for i, line := range batch {
				res, g, r, en, fn := processTargetLine(line, seg, ranker)
				results[i] = res
				groupsTotal += g
				rowsTotal += r
				exactNsTotal += en
				featNsTotal += fn
			}
		} else {
			var mu sync.Mutex
			nextIdx := make(chan int, len(batch))
			for i := range batch {
				nextIdx <- i
			}
			close(nextIdx)
			var wg sync.WaitGroup
			for w := 0; w < workers; w++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					seg := &segmenter{st: st, cache: map[string][]string{}}
					var ranker *completionRanker
					if releaseSpec != nil {
						var err error
						ranker, err = newCompletionRankerFromSpec(*releaseSpec, releaseDir, st, seg)
						check(err)
					}
					var lg, lr, lenNs, lfnNs int64
					for i := range nextIdx {
						res, g, r, en, fn := processTargetLine(batch[i], seg, ranker)
						results[i] = res
						lg += g
						lr += r
						lenNs += en
						lfnNs += fn
					}
					mu.Lock()
					groupsTotal += lg
					rowsTotal += lr
					exactNsTotal += lenNs
					featNsTotal += lfnNs
					mu.Unlock()
				}()
			}
			wg.Wait()
		}
		for _, line := range results {
			_, err := writer.Write(line)
			check(err)
		}
		batch = batch[:0]
	}

	inFile, err := os.Open(*inPath)
	check(err)
	defer inFile.Close()
	sc := bufio.NewScanner(inFile)
	sc.Buffer(make([]byte, 1<<20), 1<<28)
	for sc.Scan() {
		batch = append(batch, slices.Clone(sc.Bytes()))
		if len(batch) >= batchSize {
			flushBatch()
		}
	}
	check(sc.Err())
	flushBatch()

	check(writer.Flush())
	check(output.Close())
	check(publishReplay(output.Name(), *outPath))
	fmt.Fprintf(os.Stderr, "groups=%d rows=%d nbest_s=%.3f features_s=%.3f\n",
		groupsTotal, rowsTotal, float64(exactNsTotal)*1e-9, float64(featNsTotal)*1e-9)
}

func cmdCompletionSuggest(args []string) {
	fs := flag.NewFlagSet("completion-suggest", flag.ExitOnError)
	reading := fs.String("reading", "", "observed hiragana reading")
	left := fs.String("left", "", "already committed left context")
	assets := fs.String("assets", "", "dictionary assets directory")
	packedDir := fs.String("packed-dir", "", "Pack v2 statistics directory")
	modelPath := fs.String("model", "", "base converter LightGBM model.txt (default: <packed-dir>/model.txt)")
	connPath := fs.String("conn", "", "connection.bin with adjacent connection.json")
	releasePath := fs.String("release", "", "release selection.json")
	outPath := fs.String("out", "", "optional output JSON file (default: stdout)")
	minInput := fs.Int("min-input", 3, "first prefix to collect completions")
	capN := fs.Int("completion-cap", 16, "maximum unique surface/reading completions per prefix")
	look := fs.Int("lookahead", 3, "maximum additional UTF-16 units")
	check(fs.Parse(args))

	if *reading == "" || *assets == "" || *packedDir == "" || *connPath == "" || *releasePath == "" {
		panic("completion-suggest requires -reading, -assets, -packed-dir, -conn, and -release")
	}
	// Keep stdout strictly valid JSON by routing loader status messages to stderr.
	origStdout := os.Stdout
	os.Stdout = os.Stderr
	lb, err := loadLatticeBuilderFromAssets(*assets)
	check(err)
	conn := loadMatrixFrom(*connPath)
	st := loadStatsFromPackV2WithConn(*packedDir, conn)
	mp := *modelPath
	if mp == "" {
		mp = filepath.Join(*packedDir, "model.txt")
	}
	baseModel := loadLGBM(mp)
	os.Stdout = origStdout
	const vkey = "model"
	models := map[string]*lgbModel{vkey: baseModel}
	cols := map[string][]int{vkey: modelCols(st, baseModel, vkey)}
	seg := &segmenter{st: st, cache: map[string][]string{}}
	ranker, err := openCompletionRelease(*releasePath, st, seg)
	check(err)

	g := replayGenerator{lb: lb, minInput: *minInput, lookahead: *look, cap: *capN}
	target := replayTarget{ID: "query", Left: *left, Reading: *reading, End: runeLen(*reading), Kind: "query"}
	g.fillSteps(&target)

	var final []string
	for _, step := range target.Steps {
		it := buildDraftItemFromReplay(target.ID, target.Left, step.Input, step.Words, conn)
		dec := newItemDecisions(st, it, "", seg, models, cols)
		paths, margin := dec.convertNBest(vkey, 4, ranker.traceMargin)
		pool := buildCandidatePool(paths, step.Completions, conn)
		if margin != nil && len(pool) > 0 && pool[0].Exact == 1 {
			pool[0].BaseDecisionMargin = margin
		}
		ranked := ranker.rank(target.Left, step.Input, pool)
		final = make([]string, len(ranked))
		for i, r := range ranked {
			final[i] = r.candidate.Surface
		}
	}
	var outWriter io.Writer = origStdout
	if *outPath != "" {
		f, err := os.Create(*outPath)
		check(err)
		defer f.Close()
		outWriter = f
	}
	enc := json.NewEncoder(outWriter)
	enc.SetEscapeHTML(false)
	check(enc.Encode(final))
}
