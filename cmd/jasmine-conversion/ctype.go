package main

import (
	"strings"
	"unicode/utf8"
)

const (
	scriptNone = iota
	scriptKanji
	scriptHira
	scriptKata
	scriptLatin
	scriptDigit
	scriptSym
)

var ctypeCols = []string{
	// 1) 既存 charKind フラグの対 D0 差分 (3 列)
	"ctype.d_kanji", "ctype.d_kata", "ctype.d_hira",
	// 2) 候補内の細分化文字種フラグ + d_* (12 列)
	"ctype.all_kanji", "ctype.d_all_kanji",
	"ctype.kanji_hira", "ctype.d_kanji_hira",
	"ctype.has_kata", "ctype.d_has_kata",
	"ctype.has_latin", "ctype.d_has_latin",
	"ctype.has_digit", "ctype.d_has_digit",
	"ctype.has_sym", "ctype.d_has_sym",
	// 3) 候補内の文字種構成比率・混在度 + d_* (8 列)
	"ctype.kanji_ratio", "ctype.d_kanji_ratio",
	"ctype.hira_ratio", "ctype.d_hira_ratio",
	"ctype.kata_ratio", "ctype.d_kata_ratio",
	"ctype.n_scripts", "ctype.d_n_scripts",
	// 4) 案 B 左右境界の文字種連続・遷移フラグ + d_* (22 列)
	"ctype.l_same_script", "ctype.d_l_same_script",
	"ctype.l_kanji_kanji", "ctype.d_l_kanji_kanji",
	"ctype.l_hira_hira", "ctype.d_l_hira_hira",
	"ctype.l_kata_kata", "ctype.d_l_kata_kata",
	"ctype.l_hira_kanji", "ctype.d_l_hira_kanji",
	"ctype.r_same_script", "ctype.d_r_same_script",
	"ctype.r_kanji_kanji", "ctype.d_r_kanji_kanji",
	"ctype.r_hira_hira", "ctype.d_r_hira_hira",
	"ctype.r_kata_kata", "ctype.d_r_kata_kata",
	"ctype.r_kanji_hira", "ctype.d_r_kanji_hira",
	"ctype.alnum_split", "ctype.d_alnum_split",
}

func runeScript(r rune) int {
	switch {
	case (r >= 0x4E00 && r <= 0x9FFF) || (r >= 0x3400 && r <= 0x4DBF) || (r >= 0xF900 && r <= 0xFAFF) ||
		r == '々' || r == '〆' || r == '〇':
		return scriptKanji
	case r >= 0x3040 && r <= 0x309F:
		return scriptHira
	case (r >= 0x30A0 && r <= 0x30FF && r != '・') || (r >= 0xFF66 && r <= 0xFF9F):
		return scriptKata
	case (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z') || (r >= 'Ａ' && r <= 'Ｚ') || (r >= 'ａ' && r <= 'ｚ'):
		return scriptLatin
	case (r >= '0' && r <= '9') || (r >= '０' && r <= '９'):
		return scriptDigit
	default:
		return scriptSym
	}
}

func boolFloat(b bool) float64 {
	if b {
		return 1.0
	}
	return 0.0
}

// ctypeFeatures: 候補内の細分化文字種・構成比および左右境界の文字種遷移特徴量 (45 列、欠損なし)。
func ctypeFeatures(f *fctx, cands []Cand, d0 int, col func() []float64) {
	K := len(cands)
	emitDiff := func(vals []float64) {
		out := col()
		base := vals[d0]
		for k := 0; k < K; k++ {
			out[k] = vals[k] - base
		}
	}
	emitPair := func(vals []float64) {
		copy(col(), vals)
		emitDiff(vals)
	}

	leftRaw := f.left + strings.Join(f.prefix, "")
	prevLastScript := scriptNone
	if leftRaw != "" {
		lr, _ := utf8.DecodeLastRuneInString(leftRaw)
		prevLastScript = runeScript(lr)
	}

	ckKanji, ckKata, ckHira := make([]float64, K), make([]float64, K), make([]float64, K)
	allKanji, kanjiHira := make([]float64, K), make([]float64, K)
	hasKata, hasLatin, hasDigit, hasSym := make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K)
	kanjiRatio, hiraRatio, kataRatio, nScripts := make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K)

	lSame, lKanjiKanji, lHiraHira, lKataKata, lHiraKanji := make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K)
	rSame, rKanjiKanji, rHiraHira, rKataKata, rKanjiHira := make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K)
	alnumSplit := make([]float64, K)

	for k, c := range cands {
		ckKanji[k], ckKata[k], ckHira[k] = charKind(c.surf)

		var nRunes, nKanji, nHira, nKata, nLatin, nDigit, nSym int
		var seen [7]bool
		cfScript, clScript := scriptNone, scriptNone
		for _, r := range c.surf {
			sc := runeScript(r)
			if nRunes == 0 {
				cfScript = sc
			}
			clScript = sc
			nRunes++
			seen[sc] = true
			switch sc {
			case scriptKanji:
				nKanji++
			case scriptHira:
				nHira++
			case scriptKata:
				nKata++
			case scriptLatin:
				nLatin++
			case scriptDigit:
				nDigit++
			case scriptSym:
				nSym++
			}
		}

		if nRunes > 0 {
			denom := float64(nRunes)
			allKanji[k] = boolFloat(nKanji == nRunes)
			kanjiHira[k] = boolFloat(nKanji > 0 && nHira > 0 && (nKanji+nHira) == nRunes)
			hasKata[k] = boolFloat(nKata > 0)
			hasLatin[k] = boolFloat(nLatin > 0)
			hasDigit[k] = boolFloat(nDigit > 0)
			hasSym[k] = boolFloat(nSym > 0)
			kanjiRatio[k] = float64(nKanji) / denom
			hiraRatio[k] = float64(nHira) / denom
			kataRatio[k] = float64(nKata) / denom
			ns := 0
			for sc := scriptKanji; sc <= scriptSym; sc++ {
				if seen[sc] {
					ns++
				}
			}
			nScripts[k] = float64(ns)
		}

		nxtFirstScript := scriptNone
		if c.next1 != "" {
			nf, _ := utf8.DecodeRuneInString(c.next1)
			nxtFirstScript = runeScript(nf)
		}

		lSame[k] = boolFloat(prevLastScript > scriptNone && prevLastScript == cfScript)
		lKanjiKanji[k] = boolFloat(prevLastScript == scriptKanji && cfScript == scriptKanji)
		lHiraHira[k] = boolFloat(prevLastScript == scriptHira && cfScript == scriptHira)
		lKataKata[k] = boolFloat(prevLastScript == scriptKata && cfScript == scriptKata)
		lHiraKanji[k] = boolFloat(prevLastScript == scriptHira && cfScript == scriptKanji)

		rSame[k] = boolFloat(nxtFirstScript > scriptNone && clScript > scriptNone && clScript == nxtFirstScript)
		rKanjiKanji[k] = boolFloat(clScript == scriptKanji && nxtFirstScript == scriptKanji)
		rHiraHira[k] = boolFloat(clScript == scriptHira && nxtFirstScript == scriptHira)
		rKataKata[k] = boolFloat(clScript == scriptKata && nxtFirstScript == scriptKata)
		rKanjiHira[k] = boolFloat(clScript == scriptKanji && nxtFirstScript == scriptHira)

		leftAlnum := prevLastScript == cfScript && (cfScript == scriptLatin || cfScript == scriptDigit)
		rightAlnum := clScript == nxtFirstScript && (clScript == scriptLatin || clScript == scriptDigit)
		alnumSplit[k] = boolFloat(leftAlnum || rightAlnum)
	}

	emitDiff(ckKanji)
	emitDiff(ckKata)
	emitDiff(ckHira)

	emitPair(allKanji)
	emitPair(kanjiHira)
	emitPair(hasKata)
	emitPair(hasLatin)
	emitPair(hasDigit)
	emitPair(hasSym)

	emitPair(kanjiRatio)
	emitPair(hiraRatio)
	emitPair(kataRatio)
	emitPair(nScripts)

	emitPair(lSame)
	emitPair(lKanjiKanji)
	emitPair(lHiraHira)
	emitPair(lKataKata)
	emitPair(lHiraKanji)

	emitPair(rSame)
	emitPair(rKanjiKanji)
	emitPair(rHiraHira)
	emitPair(rKataKata)
	emitPair(rKanjiHira)

	emitPair(alnumSplit)
}
