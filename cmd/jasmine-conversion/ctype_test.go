package main

import (
	"math"
	"strings"
	"testing"
)

func TestCtypeRuneScript(t *testing.T) {
	cases := []struct {
		r    rune
		want int
	}{
		{'漢', scriptKanji},
		{'々', scriptKanji},
		{'〆', scriptKanji},
		{'〇', scriptKanji},
		{'あ', scriptHira},
		{'ん', scriptHira},
		{'ア', scriptKata},
		{'ー', scriptKata},
		{'ｶ', scriptKata},
		{'・', scriptSym},
		{'A', scriptLatin},
		{'z', scriptLatin},
		{'Ａ', scriptLatin},
		{'ｚ', scriptLatin},
		{'0', scriptDigit},
		{'９', scriptDigit},
		{'、', scriptSym},
		{'!', scriptSym},
	}
	for _, tc := range cases {
		if got := runeScript(tc.r); got != tc.want {
			t.Errorf("runeScript(%q) = %d, want %d", tc.r, got, tc.want)
		}
	}
}

func TestCtypeFeatures(t *testing.T) {
	if len(ctypeCols) != 45 {
		t.Fatalf("len(ctypeCols) = %d, want 45", len(ctypeCols))
	}
	colIdx := map[string]int{}
	for i, n := range ctypeCols {
		colIdx[n] = i
	}
	if len(colIdx) != 45 {
		t.Fatalf("duplicate names in ctypeCols")
	}

	cands := []Cand{
		{surf: "行う", next1: "た"},
		{surf: "人々", next1: ""},
		{surf: "コピ", next1: "ペ"},
		{surf: "12", next1: "34"},
		{surf: "カタカナ・語", next1: "ABC"},
	}
	f := &fctx{
		left:   "これは",
		prefix: []string{"正しく"},
	}
	K := len(cands)
	d0 := 0
	var cols [][]float64
	col := func() []float64 {
		c := make([]float64, K)
		cols = append(cols, c)
		return c
	}
	ctypeFeatures(f, cands, d0, col)
	if len(cols) != 45 {
		t.Fatalf("emitted %d columns, want 45", len(cols))
	}

	for j, name := range ctypeCols {
		for k := 0; k < K; k++ {
			v := cols[j][k]
			if math.IsNaN(v) || math.IsInf(v, 0) {
				t.Errorf("col %s cand %d is invalid: %v", name, k, v)
			}
		}
		if strings.HasPrefix(name, "ctype.d_") && cols[j][d0] != 0.0 {
			t.Errorf("diff col %s at d0 = %v, want 0.0", name, cols[j][d0])
		}
	}

	checkVal := func(name string, k int, want float64) {
		t.Helper()
		got := cols[colIdx[name]][k]
		if math.Abs(got-want) > 1e-12 {
			t.Errorf("%s[k=%d] = %v, want %v", name, k, got, want)
		}
	}

	// cand 0: "行う" (kanji+hira), left ends in "く" (hira), next1 "た" (hira)
	checkVal("ctype.all_kanji", 0, 0)
	checkVal("ctype.kanji_hira", 0, 1)
	checkVal("ctype.kanji_ratio", 0, 0.5)
	checkVal("ctype.hira_ratio", 0, 0.5)
	checkVal("ctype.n_scripts", 0, 2)
	checkVal("ctype.l_hira_kanji", 0, 1)
	checkVal("ctype.l_same_script", 0, 0)
	checkVal("ctype.r_hira_hira", 0, 1)
	checkVal("ctype.r_same_script", 0, 1)

	// cand 1: "人々" (all_kanji with '々'), next1 "" (EOS -> r_same_script=0)
	checkVal("ctype.all_kanji", 1, 1)
	checkVal("ctype.d_all_kanji", 1, 1)
	checkVal("ctype.n_scripts", 1, 1)
	checkVal("ctype.r_same_script", 1, 0)

	// cand 2: "コピ", next1 "ペ" (kata-kata split)
	checkVal("ctype.has_kata", 2, 1)
	checkVal("ctype.kata_ratio", 2, 1.0)
	checkVal("ctype.r_kata_kata", 2, 1)
	checkVal("ctype.r_same_script", 2, 1)

	// cand 3: "12", next1 "34" (digit split)
	checkVal("ctype.has_digit", 3, 1)
	checkVal("ctype.alnum_split", 3, 1)

	// cand 4: "カタカナ・語", next1 "ABC" (kata + sym + kanji, 6 runes: 4 kata, 1 sym, 1 kanji)
	checkVal("ctype.has_kata", 4, 1)
	checkVal("ctype.has_sym", 4, 1)
	checkVal("ctype.n_scripts", 4, 3)
	checkVal("ctype.kata_ratio", 4, 4.0/6.0)
	checkVal("ctype.r_same_script", 4, 0)
}
