package main

import (
	"math/big"
	"sort"
	"strconv"
	"strings"
)

const (
	numberPosArabic = 2044 // 名詞,数,アラビア数字
	numberPosKanji  = 2046 // 名詞,数,漢数字

	numberWeakCost             = 4000
	numberPlainArabicMaxDigits = 6
)

type numberWord struct {
	end     int // rune index (exclusive)
	surface string
	pos     int
	cost    int
}

type digitToken struct {
	reading         []rune
	value           int
	kanji           string
	unitOffset      int
	terminalOnly    bool
	weakSingleChar  bool
	allowedBigUnits map[string]struct{}
}

type bigUnitSpec struct {
	reading      []rune
	readingStr   string
	kanji        string
	exponent     int
	terminalOnly bool
}

// 数詞の読みと先頭が重なる一般語・助数詞の除外語（STOP ワード）リスト。
//
// Note: 以下の除外語（STOP ワード）リストは Mozc (`prediction/number_decoder.cc`) から移植した。
// 除外語の単語列そのものに著作権が成立するものではないが、出典への倫理的な帰属表示として明記する。
var numberStopWords = []string{
	"にぎり", "にち", "にん",
	"しーしー", "しーと", "しーべると", "しあい", "しき", "しつ", "しな", "しゃ",
	"しゅ", "しょう", "しょく", "しりんぐ", "しん",
	"よう",
	"ごう",
	"くだり", "くち", "くみ", "くらす", "くろーな",
	"せんち", "せんと",
	"おくたーぶ",
	"ちょうめ",
}

var (
	numberStopByFirst map[rune][][]rune
	numberPlaceTables [4][]digitToken
	numberBigUnits    []bigUnitSpec
	numberFirstChars  map[rune]struct{}
	runeNi            = []rune("に")
	runeNichi         = []rune("にち")
	runeNichou        = []rune("にちょう")
	runeNichan        = []rune("にちゃん")
	runeChou          = []rune("ちょう")
	runeChoume        = []rune("ちょうめ")
	runeChan          = []rune("ちゃん")
	runeZero          = []rune("ぜろ")
)

func init() {
	numberStopByFirst = make(map[rune][][]rune)
	for _, w := range numberStopWords {
		rs := []rune(w)
		numberStopByFirst[rs[0]] = append(numberStopByFirst[rs[0]], rs)
	}

	makeSet := func(ss ...string) map[string]struct{} {
		m := make(map[string]struct{}, len(ss))
		for _, s := range ss {
			m[s] = struct{}{}
		}
		return m
	}

	thousands := []digitToken{
		{reading: []rune("いちせん"), value: 1000, kanji: "一千", unitOffset: 2},
		{reading: []rune("いっせん"), value: 1000, kanji: "一千", unitOffset: 2},
		{reading: []rune("きゅうせん"), value: 9000, kanji: "九千", unitOffset: 3},
		{reading: []rune("きゅーせん"), value: 9000, kanji: "九千", unitOffset: 3},
		{reading: []rune("よんせん"), value: 4000, kanji: "四千", unitOffset: 2},
		{reading: []rune("ろくせん"), value: 6000, kanji: "六千", unitOffset: 2},
		{reading: []rune("ななせん"), value: 7000, kanji: "七千", unitOffset: 2},
		{reading: []rune("はちせん"), value: 8000, kanji: "八千", unitOffset: 2},
		{reading: []rune("はっせん"), value: 8000, kanji: "八千", unitOffset: 2},
		{reading: []rune("さんぜん"), value: 3000, kanji: "三千", unitOffset: 2},
		{reading: []rune("にせん"), value: 2000, kanji: "二千", unitOffset: 1},
		{reading: []rune("ごせん"), value: 5000, kanji: "五千", unitOffset: 1},
		{reading: []rune("せん"), value: 1000, kanji: "千"},
	}

	hundreds := []digitToken{
		{reading: []rune("いちひゃく"), value: 100, kanji: "一百", unitOffset: 2},
		{reading: []rune("いちひゃっ"), value: 100, kanji: "一百", unitOffset: 2, terminalOnly: true},
		{reading: []rune("きゅうひゃく"), value: 900, kanji: "九百", unitOffset: 3},
		{reading: []rune("きゅーひゃく"), value: 900, kanji: "九百", unitOffset: 3},
		{reading: []rune("きゅうひゃっ"), value: 900, kanji: "九百", unitOffset: 3, terminalOnly: true},
		{reading: []rune("きゅーひゃっ"), value: 900, kanji: "九百", unitOffset: 3, terminalOnly: true},
		{reading: []rune("さんびゃく"), value: 300, kanji: "三百", unitOffset: 2},
		{reading: []rune("さんびゃっ"), value: 300, kanji: "三百", unitOffset: 2, terminalOnly: true},
		{reading: []rune("よんひゃく"), value: 400, kanji: "四百", unitOffset: 2},
		{reading: []rune("よんひゃっ"), value: 400, kanji: "四百", unitOffset: 2, terminalOnly: true},
		{reading: []rune("ろくひゃく"), value: 600, kanji: "六百", unitOffset: 2},
		{reading: []rune("ろくひゃっ"), value: 600, kanji: "六百", unitOffset: 2, terminalOnly: true},
		{reading: []rune("ろっぴゃく"), value: 600, kanji: "六百", unitOffset: 2},
		{reading: []rune("ろっぴゃっ"), value: 600, kanji: "六百", unitOffset: 2, terminalOnly: true},
		{reading: []rune("ななひゃく"), value: 700, kanji: "七百", unitOffset: 2},
		{reading: []rune("ななひゃっ"), value: 700, kanji: "七百", unitOffset: 2, terminalOnly: true},
		{reading: []rune("はちひゃく"), value: 800, kanji: "八百", unitOffset: 2},
		{reading: []rune("はちひゃっ"), value: 800, kanji: "八百", unitOffset: 2, terminalOnly: true},
		{reading: []rune("はっぴゃく"), value: 800, kanji: "八百", unitOffset: 2},
		{reading: []rune("はっぴゃっ"), value: 800, kanji: "八百", unitOffset: 2, terminalOnly: true},
		{reading: []rune("にひゃく"), value: 200, kanji: "二百", unitOffset: 1},
		{reading: []rune("にひゃっ"), value: 200, kanji: "二百", unitOffset: 1, terminalOnly: true},
		{reading: []rune("ごひゃく"), value: 500, kanji: "五百", unitOffset: 1},
		{reading: []rune("ごひゃっ"), value: 500, kanji: "五百", unitOffset: 1, terminalOnly: true},
		{reading: []rune("ひゃく"), value: 100, kanji: "百"},
		{reading: []rune("ひゃっ"), value: 100, kanji: "百", terminalOnly: true},
	}

	var tens []digitToken
	addTen := func(prefix string, value int, kanji string) {
		offset := len([]rune(prefix))
		tens = append(tens,
			digitToken{reading: []rune(prefix + "じゅう"), value: value, kanji: kanji, unitOffset: offset},
			digitToken{reading: []rune(prefix + "じゅー"), value: value, kanji: kanji, unitOffset: offset},
			digitToken{reading: []rune(prefix + "じゅっ"), value: value, kanji: kanji, unitOffset: offset, terminalOnly: true},
		)
	}
	addTen("いち", 10, "一十")
	addTen("きゅう", 90, "九十")
	addTen("きゅー", 90, "九十")
	addTen("さん", 30, "三十")
	addTen("よん", 40, "四十")
	addTen("ろく", 60, "六十")
	addTen("なな", 70, "七十")
	addTen("はち", 80, "八十")
	addTen("に", 20, "二十")
	tens = append(tens, digitToken{reading: []rune("しじゅう"), value: 40, kanji: "四十", unitOffset: 1})
	addTen("ご", 50, "五十")
	addTen("", 10, "十")

	ones := []digitToken{
		{reading: []rune("きゅう"), value: 9, kanji: "九"},
		{reading: []rune("きゅー"), value: 9, kanji: "九"},
		{reading: []rune("いち"), value: 1, kanji: "一"},
		{reading: []rune("いっ"), value: 1, kanji: "一", allowedBigUnits: makeSet("ちょう", "けい")},
		{reading: []rune("さん"), value: 3, kanji: "三"},
		{reading: []rune("よん"), value: 4, kanji: "四"},
		{reading: []rune("ろく"), value: 6, kanji: "六"},
		{reading: []rune("ろっ"), value: 6, kanji: "六", allowedBigUnits: makeSet("けい")},
		{reading: []rune("なな"), value: 7, kanji: "七"},
		{reading: []rune("しち"), value: 7, kanji: "七", terminalOnly: true},
		{reading: []rune("はち"), value: 8, kanji: "八"},
		{reading: []rune("はっ"), value: 8, kanji: "八", allowedBigUnits: makeSet("ちょう", "けい")},
		{reading: []rune("に"), value: 2, kanji: "二"},
		{reading: []rune("ご"), value: 5, kanji: "五"},
		{reading: []rune("し"), value: 4, kanji: "四", terminalOnly: true, weakSingleChar: true},
		{reading: []rune("よ"), value: 4, kanji: "四", terminalOnly: true, weakSingleChar: true},
		{reading: []rune("く"), value: 9, kanji: "九", terminalOnly: true, weakSingleChar: true},
	}

	numberPlaceTables = [4][]digitToken{thousands, hundreds, tens, ones}

	numberBigUnits = []bigUnitSpec{
		{reading: []rune("ちょう"), readingStr: "ちょう", kanji: "兆", exponent: 12},
		{reading: []rune("まん"), readingStr: "まん", kanji: "万", exponent: 4},
		{reading: []rune("おく"), readingStr: "おく", kanji: "億", exponent: 8},
		{reading: []rune("おっ"), readingStr: "おっ", kanji: "億", exponent: 8, terminalOnly: true},
		{reading: []rune("けい"), readingStr: "けい", kanji: "京", exponent: 16},
		{reading: []rune("がい"), readingStr: "がい", kanji: "垓", exponent: 20},
	}

	numberFirstChars = map[rune]struct{}{'ぜ': {}}
	for _, tbl := range numberPlaceTables {
		for _, tok := range tbl {
			numberFirstChars[tok.reading[0]] = struct{}{}
		}
	}
}

func runesHasPrefix(s []rune, pos int, prefix []rune) bool {
	if pos+len(prefix) > len(s) {
		return false
	}
	for i, r := range prefix {
		if s[pos+i] != r {
			return false
		}
	}
	return true
}

func runesEqual(a, b []rune) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func startsWithNumberStopWord(s []rune, pos int) bool {
	if pos >= len(s) {
		return false
	}
	cands := numberStopByFirst[s[pos]]
	for _, w := range cands {
		if !runesHasPrefix(s, pos, w) {
			continue
		}
		if runesEqual(w, runeNichi) && (runesHasPrefix(s, pos, runeNichou) || runesHasPrefix(s, pos, runeNichan)) {
			continue
		}
		return true
	}
	return false
}

type smallNumberBlock struct {
	end                    int
	value                  int
	kanji                  string
	terminalOnly           bool
	endsWithGemination     bool
	isWeakSingleChar       bool
	allowedBigUnits        map[string]struct{}
	suppressStandaloneEmit bool
}

func collectSmallNumberBlocks(s []rune, from int) []smallNumberBlock {
	var results []smallNumberBlock
	var dfs func(pos, placeIdx, valueAcc int, kanjiAcc string, tokenCount int)
	dfs = func(pos, placeIdx, valueAcc int, kanjiAcc string, tokenCount int) {
		if placeIdx >= len(numberPlaceTables) || pos >= len(s) {
			return
		}
		if startsWithNumberStopWord(s, pos) {
			return
		}
		tbl := numberPlaceTables[placeIdx]
		for _, tok := range tbl {
			if !runesHasPrefix(s, pos, tok.reading) {
				continue
			}
			if tok.unitOffset > 0 && startsWithNumberStopWord(s, pos+tok.unitOffset) {
				continue
			}
			nextPos := pos + len(tok.reading)
			nextVal := valueAcc + tok.value
			nextKanji := kanjiAcc + tok.kanji
			nextCount := tokenCount + 1
			endsGem := tok.reading[len(tok.reading)-1] == 'っ'
			singleWeak := nextCount == 1 && tok.weakSingleChar
			isNiChou := runesEqual(tok.reading, runeNi) &&
				runesHasPrefix(s, nextPos, runeChou) &&
				!runesHasPrefix(s, nextPos, runeChoume)
			isNiChoumeOrChan := runesEqual(tok.reading, runeNi) &&
				(runesHasPrefix(s, nextPos, runeChoume) || runesHasPrefix(s, nextPos, runeChan))

			results = append(results, smallNumberBlock{
				end:                    nextPos,
				value:                  nextVal,
				kanji:                  nextKanji,
				terminalOnly:           tok.terminalOnly || isNiChoumeOrChan,
				endsWithGemination:     endsGem,
				isWeakSingleChar:       singleWeak,
				allowedBigUnits:        tok.allowedBigUnits,
				suppressStandaloneEmit: isNiChou,
			})
			if !tok.terminalOnly && !endsGem && !isNiChou && !isNiChoumeOrChan {
				dfs(nextPos, placeIdx+1, nextVal, nextKanji, nextCount)
			}
			break
		}
		dfs(pos, placeIdx+1, valueAcc, kanjiAcc, tokenCount)
	}
	dfs(from, 0, 0, "", 0)
	return results
}

func bigTenPow(exp int) *big.Int {
	return new(big.Int).Exp(big.NewInt(10), big.NewInt(int64(exp)), nil)
}

// numberWordsFrom mirrors Jasmine's NumberNodes.wordsFrom(s, start) on rune slices.
func numberWordsFrom(s []rune, start int) []numberWord {
	if start >= len(s) {
		return nil
	}
	if _, ok := numberFirstChars[s[start]]; !ok {
		return nil
	}
	if startsWithNumberStopWord(s, start) {
		return nil
	}

	type emitKey struct {
		end     int
		surface string
		pos     int
	}
	var out []numberWord
	seen := make(map[emitKey]struct{})

	emit := func(end int, mixedArabic string, plainValue *big.Int, kanji string, weak bool) {
		plain := plainValue.String()
		digitCount := len(plain)
		cost := 1000 * (1 + digitCount)
		if weak && cost < numberWeakCost {
			cost = numberWeakCost
		}
		addWord := func(surface string, pos int) {
			k := emitKey{end: end, surface: surface, pos: pos}
			if _, ok := seen[k]; !ok {
				seen[k] = struct{}{}
				out = append(out, numberWord{end: end, surface: surface, pos: pos, cost: cost})
			}
		}
		addWord(mixedArabic, numberPosArabic)
		if plain != mixedArabic && digitCount <= numberPlainArabicMaxDigits {
			addWord(plain, numberPosArabic)
		}
		addWord(kanji, numberPosKanji)
	}

	if runesHasPrefix(s, start, runeZero) {
		emit(start+2, "0", big.NewInt(0), "〇", false)
		return out
	}

	var parseBlocks func(pos, maxBigExpExclusive int, mixedPrefix string, valuePrefix *big.Int, kanjiPrefix string)
	parseBlocks = func(pos, maxBigExpExclusive int, mixedPrefix string, valuePrefix *big.Int, kanjiPrefix string) {
		blocks := collectSmallNumberBlocks(s, pos)
		for _, block := range blocks {
			valStr := strconv.Itoa(block.value)
			nextMixed := mixedPrefix + valStr
			nextValue := new(big.Int).Add(valuePrefix, big.NewInt(int64(block.value)))
			nextKanji := kanjiPrefix + block.kanji
			isWeak := (mixedPrefix == "" && block.isWeakSingleChar) || block.endsWithGemination
			if !block.suppressStandaloneEmit {
				emit(block.end, nextMixed, nextValue, nextKanji, isWeak)
			}
			if block.terminalOnly || block.end >= len(s) {
				continue
			}
			if startsWithNumberStopWord(s, block.end) {
				continue
			}
			for _, unit := range numberBigUnits {
				if unit.exponent >= maxBigExpExclusive {
					continue
				}
				if !runesHasPrefix(s, block.end, unit.reading) {
					continue
				}
				if block.allowedBigUnits != nil {
					if _, ok := block.allowedBigUnits[unit.readingStr]; !ok {
						continue
					}
				}
				unitEnd := block.end + len(unit.reading)
				unitMixed := mixedPrefix + valStr + unit.kanji
				term := new(big.Int).Mul(big.NewInt(int64(block.value)), bigTenPow(unit.exponent))
				unitValue := new(big.Int).Add(valuePrefix, term)
				unitKanji := kanjiPrefix + block.kanji + unit.kanji
				unitWeak := strings.HasSuffix(unit.readingStr, "っ")
				emit(unitEnd, unitMixed, unitValue, unitKanji, unitWeak)
				if !unit.terminalOnly && unitEnd < len(s) {
					parseBlocks(unitEnd, unit.exponent, unitMixed, unitValue, unitKanji)
				}
			}
		}
	}

	parseBlocks(start, 1<<30, "", big.NewInt(0), "")
	sort.SliceStable(out, func(i, j int) bool { return out[i].end < out[j].end })
	return out
}
