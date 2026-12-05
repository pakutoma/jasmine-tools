package main

// dump-samples: 学習・検証ソース JSONL (<set>_src.jsonl) からラティス構築・正解経路アライン・領域切り出しを行い、
// <set>_regions.jsonl / <set>_decisions.jsonl / <set>_summary.txt を生成するサブコマンド
// (旧 Jasmine JasmineConversionSampleTest + KkcGoldAlignTest + NaturalRegions の Go 再実装)。

import (
	"bufio"
	"bytes"
	"crypto/md5"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	alignSplitOver       = 128
	alignMaxKana         = 2048
	alignMaxWords        = 20000
	alignMaxStates       = 200000
	alignWildcardCost    = 10000
	alignNumeralCost     = 1000
	alignWildcardPerChar = 300

	kindDictionary = 0
	kindNumeral    = 1
	kindWildcard   = 2

	naturalStartRate = 0.104
	naturalBlankRate = 0.104
	naturalWordRate  = 0.1
	naturalLongRate  = 0.1
)

var (
	alignSplitChars = map[rune]struct{}{
		'。': {}, '、': {}, '！': {}, '？': {}, '!': {}, '?': {},
		'「': {}, '」': {}, '『': {}, '』': {}, '（': {}, '）': {}, '(': {}, ')': {}, '…': {},
	}
	kanjiDigits  = []rune("〇一二三四五六七八九")
	numeralChars = map[rune]struct{}{
		'〇': {}, '一': {}, '二': {}, '三': {}, '四': {}, '五': {}, '六': {}, '七': {}, '八': {}, '九': {},
		'十': {}, '百': {}, '千': {}, '万': {}, '億': {}, '兆': {},
	}
	readingLengthWeights = []int{
		4278, 2992, 3979, 4843, 3244, 2731, 2165, 1864, 1460, 1156, 877, 662, 509, 370, 300, 237,
		169, 134, 101, 71, 53, 39, 42, 23, 23, 14, 8, 10, 9, 3, 4, 17,
	}
	readingLengthCum []int
)

func init() {
	readingLengthCum = make([]int, len(readingLengthWeights))
	acc := 0
	for i, w := range readingLengthWeights {
		acc += w
		readingLengthCum[i] = acc
	}
}

// splitMix64 mirrors java.util.SplittableRandom (SplitMix64 PRNG).
type splitMix64 struct {
	seed uint64
}

func newJavaSplittableRandom(seedTag, sid string, k int) *splitMix64 {
	sum := md5.Sum([]byte(fmt.Sprintf("%s:%s#%d", seedTag, sid, k)))
	s := binary.BigEndian.Uint64(sum[:8])
	return &splitMix64{seed: s}
}

func (r *splitMix64) nextSeed() uint64 {
	r.seed += 0x9e3779b97f4a7c15
	return r.seed
}

func splitMix64Mix64(z uint64) uint64 {
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

func splitMix64Mix32(z uint64) int32 {
	z = (z ^ (z >> 33)) * 0x62a9d9ed799705f5
	return int32(((z ^ (z >> 28)) * 0xcb24d0a5c88c35b3) >> 32)
}

func (r *splitMix64) nextInt(bound int) int {
	b := int32(bound)
	m := b - 1
	raw := splitMix64Mix32(r.nextSeed())
	if (b & m) == 0 {
		return int(raw & m)
	}
	u := int32(uint32(raw) >> 1)
	for {
		res := u % b
		if u-res+m >= 0 {
			return int(res)
		}
		u = int32(uint32(splitMix64Mix32(r.nextSeed())) >> 1)
	}
}

func (r *splitMix64) nextDouble() float64 {
	return float64(splitMix64Mix64(r.nextSeed())>>11) * (1.0 / float64(uint64(1)<<53))
}

func sampleNaturalLength(r *splitMix64) int {
	u := r.nextInt(readingLengthCum[len(readingLengthCum)-1])
	for i, c := range readingLengthCum {
		if u < c {
			return i + 1
		}
	}
	return len(readingLengthCum)
}

func isJapaneseAlignChar(r rune) bool {
	return (r >= 'ぁ' && r <= 'ゖ') || (r >= 'ァ' && r <= 'ヺ') ||
		r == 'ー' || r == '々' || r == '〆' || r == 'ヶ' || (r >= 0x4E00 && r <= 0x9FFF)
}

func isHiraganaOnlyWord(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if r < 'ぁ' || r > 'ゟ' {
			return false
		}
	}
	return true
}

func isNaturalContentWord(s string) bool {
	runeCnt := 0
	hasKata := false
	for _, r := range s {
		if r >= '一' && r <= '鿿' {
			return true
		}
		if r >= '゠' && r <= 'ヿ' {
			hasKata = true
		}
		runeCnt++
	}
	return runeCnt >= 2 && hasKata
}

func kanjiDigitIndex(r rune) int {
	for i, d := range kanjiDigits {
		if d == r {
			return i
		}
	}
	return -1
}

func allKanjiDigits(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if kanjiDigitIndex(r) < 0 {
			return false
		}
	}
	return true
}

func isNumeralSurface(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if _, ok := numeralChars[r]; !ok {
			return false
		}
	}
	return true
}

func kanjiToArabicAlign(text string) (string, bool) {
	if text == "" {
		return "", false
	}
	if allKanjiDigits(text) {
		var sb strings.Builder
		for _, r := range text {
			sb.WriteByte(byte('0' + kanjiDigitIndex(r)))
		}
		return sb.String(), true
	}
	if strings.ContainsRune(text, '〇') {
		return "", false
	}
	var total, section int64
	current := int64(-1)
	for _, ch := range text {
		if d := kanjiDigitIndex(ch); d >= 0 {
			if current >= 0 {
				return "", false
			}
			current = int64(d)
		} else if ch == '十' || ch == '百' || ch == '千' {
			var m int64 = 1000
			if ch == '十' {
				m = 10
			} else if ch == '百' {
				m = 100
			}
			c := current
			if c < 0 {
				c = 1
			}
			section += c * m
			current = -1
		} else {
			var m int64 = 1_000_000_000_000
			if ch == '万' {
				m = 10_000
			} else if ch == '億' {
				m = 100_000_000
			}
			v := section
			if current >= 0 {
				v += current
			}
			if v == 0 {
				return "", false
			}
			total += v * m
			section = 0
			current = -1
		}
	}
	res := total + section
	if current >= 0 {
		res += current
	}
	return strconv.FormatInt(res, 10), true
}

func syntheticNumeralWords(words []rawLatticeWord) []rawLatticeWord {
	byStart := make(map[int][]rawLatticeWord)
	for _, w := range words {
		byStart[w.start] = append(byStart[w.start], w)
	}
	type outKey struct {
		start, end int
		text       string
	}
	type seenKey struct {
		last    rawLatticeWord
		text    string
		decimal string
	}
	out := make(map[outKey]rawLatticeWord)
	var seen map[seenKey]int

	emit := func(start, end int, text string, first, last rawLatticeWord) {
		k := outKey{start: start, end: end, text: text}
		if _, exists := out[k]; !exists {
			out[k] = rawLatticeWord{
				start: start, len: end - start, surf: text,
				lid: first.lid, rid: last.rid, cost: alignNumeralCost, kind: kindNumeral,
			}
		}
	}

	var extend func(first, last rawLatticeWord, text string, depth int, decimal string)
	extend = func(first, last rawLatticeWord, text string, depth int, decimal string) {
		sk := seenKey{last: last, text: text, decimal: decimal}
		if prev, ok := seen[sk]; ok && prev <= depth {
			return
		}
		seen[sk] = depth
		val, ok := kanjiToArabicAlign(text)
		if ok {
			if decimal == "" {
				emit(first.start, last.end(), val, first, last)
			} else {
				emit(first.start, last.end(), decimal+"."+val, first, last)
			}
		}
		if depth >= 8 {
			return
		}
		for _, w := range byStart[last.end()] {
			if isNumeralSurface(w.surf) {
				extend(first, w, text+w.surf, depth+1, decimal)
			} else if w.surf == "点" && decimal == "" && ok && isNumeralSurface(text) {
				for _, d := range byStart[w.end()] {
					if isNumeralSurface(d.surf) && allKanjiDigits(d.surf) {
						extend(first, d, d.surf, depth+2, val)
					}
				}
			}
		}
	}

	for _, w := range words {
		if isNumeralSurface(w.surf) {
			seen = make(map[seenKey]int)
			extend(w, w, w.surf, 1, "")
		}
	}
	res := make([]rawLatticeWord, 0, len(out))
	for _, w := range out {
		res = append(res, w)
	}
	sort.Slice(res, func(i, j int) bool {
		a, b := res[i], res[j]
		if a.start != b.start {
			return a.start < b.start
		}
		if a.len != b.len {
			return a.len < b.len
		}
		if a.surf != b.surf {
			return a.surf < b.surf
		}
		if a.lid != b.lid {
			return a.lid < b.lid
		}
		if a.rid != b.rid {
			return a.rid < b.rid
		}
		return a.cost < b.cost
	})
	return res
}

func splitAtPunctuationAlign(raw, kana string) ([][2]string, bool) {
	rawR := []rune(raw)
	kanaR := []rune(kana)
	var rp, kp []int
	for i, r := range rawR {
		if _, ok := alignSplitChars[r]; ok {
			rp = append(rp, i)
		}
	}
	for i, r := range kanaR {
		if _, ok := alignSplitChars[r]; ok {
			kp = append(kp, i)
		}
	}
	if len(rp) == 0 || len(rp) != len(kp) {
		return nil, false
	}
	for i := range rp {
		if rawR[rp[i]] != kanaR[kp[i]] {
			return nil, false
		}
	}
	var out [][2]string
	r0, k0 := 0, 0
	for i := range rp {
		out = append(out, [2]string{string(rawR[r0 : rp[i]+1]), string(kanaR[k0 : kp[i]+1])})
		r0, k0 = rp[i]+1, kp[i]+1
	}
	if r0 < len(rawR) || k0 < len(kanaR) {
		if r0 >= len(rawR) || k0 >= len(kanaR) {
			return nil, false
		}
		out = append(out, [2]string{string(rawR[r0:]), string(kanaR[k0:])})
	}
	return out, true
}

func goldPathAlign(readingLen int, baseWords []rawLatticeWord, rawInput string, conn *matrix) []rawLatticeWord {
	raw := halfDigits(rawInput)
	rawRunes := []rune(raw)
	rawLen := len(rawRunes)

	type latKey struct {
		start, len int
		surf       string
	}
	inLattice := make(map[latKey]struct{}, len(baseWords))
	for _, w := range baseWords {
		inLattice[latKey{w.start, w.len, w.surf}] = struct{}{}
	}
	words := make([]rawLatticeWord, len(baseWords))
	copy(words, baseWords)
	for _, nw := range syntheticNumeralWords(baseWords) {
		if _, ok := inLattice[latKey{nw.start, nw.len, nw.surf}]; !ok {
			words = append(words, nw)
		}
	}

	byStart := make([][]int, readingLen+1)
	wordRunes := make([][]rune, len(words))
	for i, w := range words {
		byStart[w.start] = append(byStart[w.start], i)
		wordRunes[i] = []rune(w.surf)
	}

	type state struct {
		word   int
		rawEnd int
	}
	type entry struct {
		cost int64
		prev state
		hasP bool
	}
	best := make(map[state]entry)
	frontier := make([][]state, readingLen+1)
	bos := state{word: -1, rawEnd: 0}
	best[bos] = entry{cost: 0}
	frontier[0] = append(frontier[0], bos)

	relax := func(from, to state, cost int64, at int) bool {
		old, exists := best[to]
		if !exists && len(best) >= alignMaxStates {
			return false
		}
		if !exists || old.cost > cost {
			if !exists {
				frontier[at] = append(frontier[at], to)
			}
			best[to] = entry{cost: cost, prev: from, hasP: true}
		}
		return true
	}

	size := conn.size
	mat := conn.m

	for pos := 0; pos <= readingLen; pos++ {
		for idx := 0; idx < len(frontier[pos]); idx++ {
			s := frontier[pos][idx]
			pc := best[s].cost
			prid := 0
			prevKind := kindDictionary
			if s.word >= 0 {
				prid = words[s.word].rid
				prevKind = words[s.word].kind
			}
			if pos < readingLen {
				for _, i := range byStart[pos] {
					wr := wordRunes[i]
					if !runesHasPrefix(rawRunes, s.rawEnd, wr) {
						continue
					}
					w := words[i]
					c := pc + int64(mat[prid*size+w.lid]) + int64(w.cost)
					if !relax(s, state{word: i, rawEnd: s.rawEnd + len(wr)}, c, w.end()) {
						return nil
					}
				}
			}
			if s.rawEnd < rawLen && !isJapaneseAlignChar(rawRunes[s.rawEnd]) && prevKind != kindWildcard {
				e := s.rawEnd
				for e < rawLen && !isJapaneseAlignChar(rawRunes[e]) {
					e++
				}
				runLen := e - s.rawEnd
				runStr := string(rawRunes[s.rawEnd:e])
				maxK := 4*runLen + 8
				if readingLen-pos < maxK {
					maxK = readingLen - pos
				}
				for k := 0; k <= maxK; k++ {
					w := rawLatticeWord{
						start: pos, len: k, surf: runStr,
						lid: 0, rid: 0, cost: alignWildcardCost + alignWildcardPerChar*k,
						kind: kindWildcard,
					}
					wi := len(words)
					words = append(words, w)
					wordRunes = append(wordRunes, rawRunes[s.rawEnd:e])
					if !relax(s, state{word: wi, rawEnd: e}, pc+int64(w.cost), pos+k) {
						return nil
					}
				}
			}
		}
	}

	var bestEnd state
	foundEnd := false
	endCost := int64(math.MaxInt64)
	for _, s := range frontier[readingLen] {
		if s.rawEnd != rawLen || s.word < 0 {
			continue
		}
		c := best[s].cost + int64(mat[words[s.word].rid*size+0])
		if c < endCost {
			endCost = c
			bestEnd = s
			foundEnd = true
		}
	}
	if !foundEnd {
		return nil
	}
	var path []rawLatticeWord
	cur := bestEnd
	for cur.word >= 0 {
		path = append(path, words[cur.word])
		e := best[cur]
		if !e.hasP {
			break
		}
		cur = e.prev
	}
	for i, j := 0, len(path)-1; i < j; i, j = i+1, j-1 {
		path[i], path[j] = path[j], path[i]
	}
	return path
}

func alignSentence(lb *latticeBuilder, conn *matrix, raw, kana string) []rawLatticeWord {
	kanaLen := len([]rune(kana))
	if kanaLen == 0 || raw == "" || kanaLen > alignMaxKana {
		return nil
	}
	if kanaLen > alignSplitOver {
		if parts, ok := splitAtPunctuationAlign(raw, kana); ok {
			var out []rawLatticeWord
			offset := 0
			for _, part := range parts {
				r, k := part[0], part[1]
				kLen := len([]rune(k))
				lat := lb.build(k)
				if len(lat) > alignMaxWords {
					return nil
				}
				g := goldPathAlign(kLen, lat, r, conn)
				if g == nil {
					return nil
				}
				for _, w := range g {
					w.start += offset
					out = append(out, w)
				}
				offset += kLen
			}
			return out
		}
	}
	lat := lb.build(kana)
	if len(lat) > alignMaxWords {
		return nil
	}
	return goldPathAlign(kanaLen, lat, raw, conn)
}

type sampleRegionSpec struct {
	index     int
	variant   string
	s, e      int
	target    string
	heldout   bool
	blankLeft bool
}

func naturalRegionSpecs(sid string, gold []rawLatticeWord, nRegions int, mix string) []sampleRegionSpec {
	if len(gold) == 0 {
		return nil
	}
	type regionKey struct {
		s, e      int
		blankLeft bool
	}
	var contentIdx []int
	for i, w := range gold {
		if isNaturalContentWord(w.surf) {
			contentIdx = append(contentIdx, i)
		}
	}
	seen := make(map[regionKey]struct{})
	var specs []sampleRegionSpec
	for k := 0; k < nRegions; k++ {
		r := newJavaSplittableRandom("train", sid, k)
		var s, e int
		var kind string
		isLong := false
		if mix == "M2" && len(contentIdx) > 0 && r.nextDouble() < naturalWordRate {
			s = contentIdx[r.nextInt(len(contentIdx))]
			e = s
			for e+1 < len(gold) && isHiraganaOnlyWord(gold[e+1].surf) {
				e++
			}
			kind = "word"
		} else {
			u := r.nextDouble()
			if u < naturalStartRate {
				kind = "start"
			} else if u < naturalStartRate+naturalBlankRate {
				kind = "blank"
			} else {
				kind = "left"
			}
			if kind == "start" {
				s = 0
			} else {
				s = r.nextInt(len(gold))
			}
			target := sampleNaturalLength(r)
			e = s
			best := math.MaxInt
			acc := 0
			for j := s; j < len(gold); j++ {
				acc += gold[j].len
				diff := acc - target
				if diff < 0 {
					diff = -diff
				}
				if diff < best {
					best = diff
					e = j
				}
				if acc >= target {
					break
				}
			}
			if mix == "M1L" && r.nextDouble() < naturalLongRate {
				e = len(gold) - 1
				isLong = true
			}
		}
		blankLeft := kind != "left"
		rk := regionKey{s: s, e: e, blankLeft: blankLeft}
		if _, dup := seen[rk]; dup {
			continue
		}
		seen[rk] = struct{}{}
		variant := kind
		if isLong {
			variant += "_long"
		}
		specs = append(specs, sampleRegionSpec{
			index: len(specs), variant: variant, s: s, e: e, blankLeft: blankLeft,
		})
	}
	return specs
}

func targetRegionSpecs(norm string, gold []rawLatticeWord, targets []string, heldout []bool) []sampleRegionSpec {
	normRunes := []rune(norm)
	offsets := make([]int, len(gold)+1)
	for i, w := range gold {
		offsets[i+1] = offsets[i] + len([]rune(w.surf))
	}
	var out []sampleRegionSpec
	last := len(gold) - 1
	for ti, target := range targets {
		tRunes := []rune(target)
		at := -1
		for i := 0; i+len(tRunes) <= len(normRunes); i++ {
			if runesHasPrefix(normRunes, i, tRunes) {
				at = i
				break
			}
		}
		if at < 0 {
			continue
		}
		i0, i1 := -1, -1
		for i := 0; i < len(gold); i++ {
			if i0 < 0 && offsets[i+1] > at {
				i0 = i
			}
			if i1 < 0 && offsets[i+1] >= at+len(tRunes) {
				i1 = i
				break
			}
		}
		if i0 < 0 || i1 < 0 {
			continue
		}
		type vr struct {
			name string
			s, e int
		}
		pNext2 := i1 + 2
		if pNext2 > last {
			pNext2 = last
		}
		aStart := i0 - 2
		if aStart < 0 {
			aStart = 0
		}
		aEnd := i1 + 1
		if aEnd > last {
			aEnd = last
		}
		variants := []vr{
			{"tight", i0, i1},
			{"from_start", 0, i1},
			{"plus_next2", i0, pNext2},
			{"around", aStart, aEnd},
		}
		seen := make(map[[2]int]struct{})
		ho := false
		if ti < len(heldout) {
			ho = heldout[ti]
		}
		for _, v := range variants {
			rk := [2]int{v.s, v.e}
			if _, ok := seen[rk]; ok {
				continue
			}
			seen[rk] = struct{}{}
			out = append(out, sampleRegionSpec{
				index: ti, variant: v.name, s: v.s, e: v.e, target: target, heldout: ho,
			})
		}
	}
	return out
}

type sampleSrcRow struct {
	ID      string   `json:"id"`
	Norm    string   `json:"norm"`
	Kana    string   `json:"kana"`
	Targets []string `json:"targets"`
	Heldout []bool   `json:"heldout"`
}

type sampleSentenceResult struct {
	regions         string
	decisions       string
	aligned         int
	regionCount     int
	regionFailed    int
	regionSynthetic int
	decisionCount   int
	d0Wrong         int
	goldOutside     int
}

func writeWordArrayJSON(sb *strings.Builder, w rawLatticeWord, withLA bool, la int64) {
	sb.WriteByte('[')
	writeJSONString(sb, w.surf)
	sb.WriteByte(',')
	sb.WriteString(strconv.Itoa(w.start))
	sb.WriteByte(',')
	sb.WriteString(strconv.Itoa(w.len))
	sb.WriteByte(',')
	sb.WriteString(strconv.Itoa(w.lid))
	sb.WriteByte(',')
	sb.WriteString(strconv.Itoa(w.rid))
	sb.WriteByte(',')
	sb.WriteString(strconv.Itoa(w.cost))
	if withLA {
		sb.WriteByte(',')
		sb.WriteString(strconv.FormatInt(la, 10))
	}
	sb.WriteByte(']')
}

func writeWordsListJSON(sb *strings.Builder, ws []rawLatticeWord) {
	sb.WriteByte('[')
	for i, w := range ws {
		if i > 0 {
			sb.WriteByte(',')
		}
		writeWordArrayJSON(sb, w, false, 0)
	}
	sb.WriteByte(']')
}

func writeRightContextJSON(
	sb *strings.Builder,
	words []rawLatticeWord,
	next []int,
	byStart map[int][]int,
	i int,
	laFn func(int) int64,
) {
	sb.WriteString("[[")
	first := true
	for cur := next[i]; cur >= 0; cur = next[cur] {
		if !first {
			sb.WriteByte(',')
		}
		first = false
		writeJSONString(sb, words[cur].surf)
	}
	sb.WriteString("],[")

	nextCands := append([]int(nil), byStart[words[i].end()]...)
	laMap := make(map[int]int64, len(nextCands))
	for _, a := range nextCands {
		laMap[a] = laFn(a)
	}
	sort.SliceStable(nextCands, func(a, b int) bool { return laMap[nextCands[a]] < laMap[nextCands[b]] })

	seenPair := make(map[[2]string]struct{})
	emitted := 0
	for _, a := range nextCands {
		a1 := words[a].surf
		a2 := ""
		if next[a] >= 0 {
			a2 = words[next[a]].surf
		}
		pair := [2]string{a1, a2}
		if _, dup := seenPair[pair]; dup {
			continue
		}
		seenPair[pair] = struct{}{}
		if emitted > 0 {
			sb.WriteByte(',')
		}
		sb.WriteByte('[')
		writeJSONString(sb, a1)
		sb.WriteByte(',')
		writeJSONString(sb, a2)
		sb.WriteByte(']')
		emitted++
		if emitted >= rightAlternatives {
			break
		}
	}
	sb.WriteString("]]")
}

func buildSampleForSentence(
	lb *latticeBuilder,
	conn *matrix,
	row sampleSrcRow,
	regionMode, regionMix string,
	nNaturalRegions int,
) sampleSentenceResult {
	var out sampleSentenceResult
	if row.Kana == "" || row.Norm == "" {
		return out
	}
	gold := alignSentence(lb, conn, row.Norm, row.Kana)
	if gold == nil {
		return out
	}
	out.aligned = 1

	var specs []sampleRegionSpec
	if regionMode == "natural" {
		specs = naturalRegionSpecs(row.ID, gold, nNaturalRegions, regionMix)
	} else {
		specs = targetRegionSpecs(row.Norm, gold, row.Targets, row.Heldout)
	}

	kanaRunes := []rune(row.Kana)
	size := conn.size
	mat := conn.m

	var regSB, decSB strings.Builder
	for _, spec := range specs {
		hasSynthetic := false
		for i := spec.s; i <= spec.e; i++ {
			if gold[i].kind != kindDictionary {
				hasSynthetic = true
				break
			}
		}
		if hasSynthetic {
			out.regionSynthetic++
			continue
		}
		a := gold[spec.s].start
		b := gold[spec.e].end()
		left := ""
		if !spec.blankLeft {
			var lbSB strings.Builder
			for i := 0; i < spec.s; i++ {
				lbSB.WriteString(gold[i].surf)
			}
			left = lbSB.String()
		}
		x := string(kanaRunes[a:b])
		right := string(kanaRunes[b:])
		var gsSB strings.Builder
		for i := spec.s; i <= spec.e; i++ {
			gsSB.WriteString(gold[i].surf)
		}
		goldSurface := gsSB.String()

		xLen := b - a
		words := lb.build(x)
		regionGold := goldPathAlign(xLen, words, goldSurface, conn)
		if regionGold == nil {
			out.regionFailed++
			continue
		}
		bw := backwardLattice(xLen, words, conn)
		byStart := make(map[int][]int)
		for i := range words {
			if bw.g[i] != backwardInf {
				byStart[words[i].start] = append(byStart[words[i].start], i)
			}
		}
		laFn := func(prev *rawLatticeWord, i int) int64 {
			prid := 0
			if prev != nil {
				prid = prev.rid
			}
			return int64(mat[prid*size+words[i].lid]) + int64(words[i].cost) + bw.g[i]
		}

		var d0 []rawLatticeWord
		if starts := byStart[0]; len(starts) > 0 {
			bestIdx := starts[0]
			bestLA := laFn(nil, bestIdx)
			for _, idx := range starts[1:] {
				if v := laFn(nil, idx); v < bestLA {
					bestLA = v
					bestIdx = idx
				}
			}
			for cur := bestIdx; cur >= 0; cur = bw.next[cur] {
				d0 = append(d0, words[cur])
			}
		}
		var d0SB strings.Builder
		for _, w := range d0 {
			d0SB.WriteString(w.surf)
		}

		out.regionCount++
		rid := fmt.Sprintf("%s#%d#%s", row.ID, spec.index, spec.variant)
		regSB.WriteString(`{"region":`)
		writeJSONString(&regSB, rid)
		regSB.WriteString(`,"id":`)
		writeJSONString(&regSB, row.ID)
		regSB.WriteString(`,"target":`)
		writeJSONString(&regSB, spec.target)
		regSB.WriteString(`,"heldout":`)
		if spec.heldout {
			regSB.WriteString("true")
		} else {
			regSB.WriteString("false")
		}
		regSB.WriteString(`,"variant":`)
		writeJSONString(&regSB, spec.variant)
		regSB.WriteString(`,"left":`)
		writeJSONString(&regSB, left)
		regSB.WriteString(`,"x":`)
		writeJSONString(&regSB, x)
		regSB.WriteString(`,"right":`)
		writeJSONString(&regSB, right)
		regSB.WriteString(`,"gold":`)
		writeJSONString(&regSB, goldSurface)
		regSB.WriteString(`,"d0":`)
		writeJSONString(&regSB, d0SB.String())
		regSB.WriteString(`,"gold_words":`)
		writeWordsListJSON(&regSB, regionGold)
		regSB.WriteString(`,"d0_words":`)
		writeWordsListJSON(&regSB, d0)
		regSB.WriteString("}\n")

		for j := range regionGold {
			gWord := regionGold[j]
			var prev *rawLatticeWord
			if j > 0 {
				p := regionGold[j-1]
				prev = &p
			}
			// Deduplicate identical rawLatticeWord structs preserving order
			rawCands := byStart[gWord.start]
			seenW := make(map[rawLatticeWord]struct{}, len(rawCands))
			cands := make([]int, 0, len(rawCands))
			for _, ci := range rawCands {
				if _, dup := seenW[words[ci]]; !dup {
					seenW[words[ci]] = struct{}{}
					cands = append(cands, ci)
				}
			}
			gi := -1
			for _, ci := range cands {
				if words[ci] == gWord {
					gi = ci
					break
				}
			}
			if gi < 0 {
				continue
			}
			laMap := make(map[int]int64, len(cands))
			for _, ci := range cands {
				laMap[ci] = laFn(prev, ci)
			}
			sorted := append([]int(nil), cands...)
			sort.SliceStable(sorted, func(a, b int) bool { return laMap[sorted[a]] < laMap[sorted[b]] })
			di := sorted[0]
			kept := sorted
			if len(kept) > maxCandidates {
				kept = kept[:maxCandidates]
			}
			goldPos, d0Pos := -1, -1
			for k, ci := range kept {
				if ci == gi {
					goldPos = k
				}
				if ci == di {
					d0Pos = k
				}
			}
			if goldPos < 0 {
				out.goldOutside++
				continue
			}
			out.decisionCount++
			if di != gi {
				out.d0Wrong++
			}
			decSB.WriteString(`{"region":`)
			writeJSONString(&decSB, rid)
			decSB.WriteString(`,"j":`)
			decSB.WriteString(strconv.Itoa(j))
			decSB.WriteString(`,"n_candidates":`)
			decSB.WriteString(strconv.Itoa(len(cands)))
			decSB.WriteString(`,"gold":`)
			decSB.WriteString(strconv.Itoa(goldPos))
			decSB.WriteString(`,"d0":`)
			decSB.WriteString(strconv.Itoa(d0Pos))
			decSB.WriteString(`,"prev":`)
			if prev == nil {
				decSB.WriteString("null")
			} else {
				writeWordArrayJSON(&decSB, *prev, false, 0)
			}
			decSB.WriteString(`,"cands":[`)
			for k, ci := range kept {
				if k > 0 {
					decSB.WriteByte(',')
				}
				w := words[ci]
				n1 := bw.next[ci]
				n2 := -1
				if n1 >= 0 {
					n2 = bw.next[n1]
				}
				decSB.WriteByte('[')
				writeJSONString(&decSB, w.surf)
				decSB.WriteByte(',')
				decSB.WriteString(strconv.Itoa(w.start))
				decSB.WriteByte(',')
				decSB.WriteString(strconv.Itoa(w.len))
				decSB.WriteByte(',')
				decSB.WriteString(strconv.Itoa(w.lid))
				decSB.WriteByte(',')
				decSB.WriteString(strconv.Itoa(w.rid))
				decSB.WriteByte(',')
				decSB.WriteString(strconv.Itoa(w.cost))
				decSB.WriteByte(',')
				decSB.WriteString(strconv.FormatInt(laMap[ci], 10))
				decSB.WriteByte(',')
				if n1 >= 0 {
					writeJSONString(&decSB, words[n1].surf)
				} else {
					decSB.WriteString(`""`)
				}
				decSB.WriteByte(',')
				if n2 >= 0 {
					writeJSONString(&decSB, words[n2].surf)
				} else {
					decSB.WriteString(`""`)
				}
				decSB.WriteByte(',')
				wCopy := w
				writeRightContextJSON(&decSB, words, bw.next, byStart, ci, func(nxt int) int64 {
					return laFn(&wCopy, nxt)
				})
				decSB.WriteByte(',')
				if n1 >= 0 {
					decSB.WriteString(strconv.Itoa(words[n1].lid))
				} else {
					decSB.WriteString("-1")
				}
				decSB.WriteByte(']')
			}
			decSB.WriteString("]}\n")
		}
	}
	out.regions = regSB.String()
	out.decisions = decSB.String()
	return out
}

const dumpSamplesChunkSize = 4000

func runDumpSamples(
	lb *latticeBuilder,
	conn *matrix,
	srcPath, outDir, setName, regionMode, regionMix string,
	nNaturalRegions, maxSentences, threads int,
) (string, error) {
	if threads <= 0 {
		threads = 1
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return "", err
	}
	srcFile, err := os.Open(srcPath)
	if err != nil {
		return "", err
	}
	defer srcFile.Close()

	regFile, err := os.Create(filepath.Join(outDir, setName+"_regions.jsonl"))
	if err != nil {
		return "", err
	}
	decFile, err := os.Create(filepath.Join(outDir, setName+"_decisions.jsonl"))
	if err != nil {
		_ = regFile.Close()
		return "", err
	}
	regW := bufio.NewWriterSize(regFile, 1<<20)
	decW := bufio.NewWriterSize(decFile, 1<<20)
	cleanupFiles := func() {
		_ = regFile.Close()
		_ = decFile.Close()
	}

	var sentences, aligned, regions, regionFailed, regionSynthetic, decisions, d0Wrong, goldOutside int
	processChunk := func(chunk []sampleSrcRow) error {
		if len(chunk) == 0 {
			return nil
		}
		results := make([]sampleSentenceResult, len(chunk))
		workers := threads
		if workers > len(chunk) {
			workers = len(chunk)
		}
		jobs := make(chan int, len(chunk))
		for i := range chunk {
			jobs <- i
		}
		close(jobs)

		var wg sync.WaitGroup
		for t := 0; t < workers; t++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for i := range jobs {
					results[i] = buildSampleForSentence(lb, conn, chunk[i], regionMode, regionMix, nNaturalRegions)
				}
			}()
		}
		wg.Wait()

		for _, r := range results {
			sentences++
			aligned += r.aligned
			regions += r.regionCount
			regionFailed += r.regionFailed
			regionSynthetic += r.regionSynthetic
			decisions += r.decisionCount
			d0Wrong += r.d0Wrong
			goldOutside += r.goldOutside
			if _, err := regW.WriteString(r.regions); err != nil {
				return err
			}
			if _, err := decW.WriteString(r.decisions); err != nil {
				return err
			}
		}
		return nil
	}

	sc := bufio.NewScanner(srcFile)
	sc.Buffer(make([]byte, 1<<20), 1<<28)
	chunk := make([]sampleSrcRow, 0, dumpSamplesChunkSize)
	readCount := 0
	for sc.Scan() {
		if maxSentences > 0 && readCount >= maxSentences {
			break
		}
		b := bytes.TrimSpace(sc.Bytes())
		if len(b) == 0 {
			continue
		}
		var r sampleSrcRow
		if err := json.Unmarshal(b, &r); err != nil {
			cleanupFiles()
			return "", fmt.Errorf("parse %s line %d: %w", srcPath, readCount+1, err)
		}
		chunk = append(chunk, r)
		readCount++
		if len(chunk) >= dumpSamplesChunkSize {
			if err := processChunk(chunk); err != nil {
				cleanupFiles()
				return "", err
			}
			chunk = chunk[:0]
		}
	}
	if err := sc.Err(); err != nil {
		cleanupFiles()
		return "", err
	}
	if err := processChunk(chunk); err != nil {
		cleanupFiles()
		return "", err
	}

	if err := regW.Flush(); err != nil {
		cleanupFiles()
		return "", err
	}
	if err := decW.Flush(); err != nil {
		cleanupFiles()
		return "", err
	}
	if err := regFile.Close(); err != nil {
		_ = decFile.Close()
		return "", err
	}
	if err := decFile.Close(); err != nil {
		return "", err
	}

	summary := fmt.Sprintf("set=%s sentences=%d aligned=%d regions=%d region_failed=%d region_synthetic=%d decisions=%d d0_wrong=%d gold_outside_top=%d",
		setName, sentences, aligned, regions, regionFailed, regionSynthetic, decisions, d0Wrong, goldOutside)
	if err := os.WriteFile(filepath.Join(outDir, setName+"_summary.txt"), []byte(summary+"\n"), 0o644); err != nil {
		return "", err
	}
	return summary, nil
}

func cmdDumpSamples(args []string) {
	fs := flag.NewFlagSet("dump-samples", flag.ExitOnError)
	assetsDir := fs.String("assets", "", "Jasmine Android assets ディレクトリ (system/sudachi/neologd/symbol_lattice を直接読み込み)")
	sysPath := fs.String("sys", "", "mozc_system.tsv のパス (-assets 未指定時に必須)")
	extPaths := fs.String("ext", "", "拡張辞書 TSV のパス (任意、カンマ区切りで複数可)")
	symbolPath := fs.String("symbol", "", "symbol.tsv のパス (任意)")
	idDefPath := fs.String("id-def", "", "id.def のパス (-symbol 指定時に必須)")
	connPath := fs.String("conn", "", "connection.bin のパス (必須)")
	srcPath := fs.String("src", "", "入力 <set>_src.jsonl のパス (必須)")
	outDir := fs.String("out-dir", "", "出力ディレクトリ (必須)")
	setName := fs.String("set", "train", "出力セット名 (既定 train)")
	regionMode := fs.String("region-mode", "natural", "領域切り出しモード: natural または targets")
	regionMix := fs.String("region-mix", "M1", "natural モードの混合方式: M1 / M2 / M1L")
	nNatural := fs.Int("natural-regions", 5, "natural モードで 1 文あたりに切る最大領域数")
	maxSentences := fs.Int("max-sentences", 0, "処理する最大文数 (0 で全件)")
	threads := fs.Int("threads", runtime.NumCPU(), "並列数")
	check(fs.Parse(args))

	if (*assetsDir == "" && *sysPath == "") || *connPath == "" || *srcPath == "" || *outDir == "" {
		fmt.Fprintln(os.Stderr, "usage: dump-samples (-assets <jasmine/app/src/main/assets> | -sys <mozc_system.tsv> [-ext <ext.tsv>] [-symbol <symbol.tsv> -id-def <id.def>]) -conn <connection.bin> -src <src.jsonl> -out-dir <dir>")
		os.Exit(2)
	}

	t0 := time.Now()
	conn := loadMatrixFrom(*connPath)
	var lb *latticeBuilder
	var err error
	if *assetsDir != "" {
		lb, err = loadLatticeBuilderFromAssets(*assetsDir)
	} else {
		lb, err = loadLatticeBuilder(*sysPath, *extPaths, *symbolPath, *idDefPath)
	}
	check(err)
	summary, err := runDumpSamples(lb, conn, *srcPath, *outDir, *setName, *regionMode, *regionMix, *nNatural, *maxSentences, *threads)
	check(err)
	fmt.Printf("%s [%.2fs]\n", summary, time.Since(t0).Seconds())
}
