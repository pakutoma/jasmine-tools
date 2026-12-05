package main

// features: 判断の点の特徴量 (tools/kkc_draft.py の build_decision_set と decision_features、kkc_draft_ngram.py の ngram_features)。
// 左右文脈の対称化 + 代替候補 ralt を分離保持した 105 列 (vec あり、conn 4 列含む) / vec なし 90 列。
// 出力は Python と同じ feat_<name>_<k>.npz (k は判断の点を頭から順に分けた番号。Python の load_features がつなぐ)。

import (
	"archive/zip"
	"bufio"
	"crypto/md5"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

type Cand struct {
	surf             string
	start, len       int
	lid, rid, cost   int
	la               int64
	next1, next2     string
	rest             []string    // 右の文脈: Mozc の続きの語 (文末まで)
	alts             [][2]string // 右の文脈: 後ろに来る語の上位 rightAlternatives 通りと、その次の語
	next1Lid         int         // 続きの 1 語目の品詞 (lid)。なければ -1 (文末)
}

const rightAlternatives = 5 // JasmineConversionSampleTest.RIGHT_ALTERNATIVES と同じ

func (c *Cand) UnmarshalJSON(b []byte) error {
	var a []any
	if err := json.Unmarshal(b, &a); err != nil {
		return err
	}
	c.surf = a[0].(string)
	c.start, c.len = int(a[1].(float64)), int(a[2].(float64))
	c.lid, c.rid, c.cost = int(a[3].(float64)), int(a[4].(float64)), int(a[5].(float64))
	c.la = int64(a[6].(float64))
	c.next1, c.next2 = a[7].(string), a[8].(string)
	c.next1Lid = -1
	if len(a) > 10 { // 続きの 1 語目の品詞 (10/30 から JasmineConversionSampleTest が書く)
		c.next1Lid = int(a[10].(float64))
	}
	if len(a) > 9 { // 右の文脈 (10/29 から JasmineConversionSampleTest が書く)
		r := a[9].([]any)
		for _, x := range r[0].([]any) {
			c.rest = append(c.rest, x.(string))
		}
		for _, x := range r[1].([]any) {
			p := x.([]any)
			c.alts = append(c.alts, [2]string{p[0].(string), p[1].(string)})
		}
	}
	return nil
}

func outDir() string {
	d := filepath.Join(kkcDir(), "draft")
	if corpusName() != defaultCorpus {
		d = filepath.Join(d, corpusName())
	}
	if w, c := envInt("KKC_WORD_N", 3), envInt("KKC_CHAR_N", 4); w != 3 || c != 4 {
		d = filepath.Join(d, fmt.Sprintf("ngram_w%dc%d", w, c))
	}
	return d
}

func charKind(w string) (kanji, kata, hira float64) {
	kata, hira = 1, 1
	for _, r := range w {
		if r >= '一' && r <= '鿿' {
			kanji = 1
		}
		if !(r >= '゠' && r <= 'ヿ') {
			kata = 0
		}
		if !(r >= '぀' && r <= 'ゟ') {
			hira = 0
		}
	}
	return
}

func nanMax(xs []float64) float64 {
	m := math.NaN()
	for _, x := range xs {
		if !math.IsNaN(x) && (math.IsNaN(m) || x > m) {
			m = x
		}
	}
	return m
}

func nanMean(xs []float64) float64 {
	s, n := 0.0, 0
	for _, x := range xs {
		if !math.IsNaN(x) {
			s += x
			n++
		}
	}
	if n == 0 {
		return math.NaN()
	}
	return s / float64(n)
}

func meanOf(xs []float64) float64 {
	if len(xs) == 0 {
		return math.NaN()
	}
	s := 0.0
	for _, x := range xs {
		s += x
	}
	return s / float64(len(xs))
}

func featureCount(st *Stats) int {
	n := 13 + 8 + 10 + 4 + 4 + 15 + 12 + 11 + 9 + 4 // mozc 13・local 8・cooc 10・lnear 4・right 4・ngram 15・cngram 12・rfar 11・ralt 9・conn 4 (= 90)
	if st.vec != nil {
		n += 12 + 3 // vec_w2v 12 + ralt.cos_* 3 (= 105)
	}
	n += 1 + 12 + 20 // lag.la_no_wcost 1 + lr PMI 12 + cbnd 20 (= 123)
	if st.vec != nil {
		n += 8 // lr cos 8 (= 146)
	}
	n += 63 // 欠損緩和・集約改善 63 列 (= 186)
	if st.vec != nil {
		n += 7 // 欠損緩和 w2v 7 列 (= 216)
	}
	if st.cwng != nil {
		n += len(cwnCols) // tables_cword 内容語 n-gram 40 列 (= 256)
	}
	n += len(ctypeCols) // 文字種・境界遷移特徴量 ctype.* 45 列 (= 301)
	if st.vec != nil && st.vecOut != nil {
		n += len(w2v2Cols) // 2-vector W2V 追加 +81 列 (= 382)
	}
	return n
}

// fctx: 1 つの判断の点を作るのに要るもの。
type fctx struct {
	st         *Stats
	own        *Own
	ngOwn      *ngOwn
	cwOwn      *CWordOwn
	ctx        []string // 左文脈の内容語
	prefixCtx  []string // 範囲の中で確定した内容語 (直前の語を含む)
	prev       *string  // 前の語の表記 (範囲の頭なら nil)
	prevRid    int      // 前の語の右の品詞 (rid、範囲の頭なら文頭の 0)
	regStart   bool
	left       string
	leftWords  []string // 左文脈を区切った語 (全部)
	prefix     []string // 範囲の中で確定した語の表記
	leftCWords []string // cword 用の左文脈内容語
}

// decisionFeatures: 候補ごとの特徴量の行 (列は featureCount) と、D0 (la の最小) の番号。
func decisionFeatures(f *fctx, cands []Cand) ([]float32, int) {
	return decisionFeaturesPlan(f, cands, nil)
}

func decisionFeaturesPlan(f *fctx, cands []Cand, plan *featPlan) ([]float32, int) {
	st := f.st
	K := len(cands)
	cols := featureCount(st)
	F := make([][]float64, 0, cols)
	col := func() []float64 { c := make([]float64, K); F = append(F, c); return c }
	skip := func(n int) {
		for i := 0; i < n; i++ {
			F = append(F, nil)
		}
	}

	d0 := 0
	for k := range cands {
		if cands[k].la < cands[d0].la {
			d0 = k
		}
	}
	order := make([]int, K)
	for k := range order {
		order[k] = k
	}
	slices.SortStableFunc(order, func(a, b int) int {
		switch {
		case cands[a].la < cands[b].la:
			return -1
		case cands[a].la > cands[b].la:
			return 1
		}
		return 0
	})
	rank := make([]float64, K)
	for r, k := range order {
		rank[k] = float64(r)
	}
	ctxAll := slices.Clone(f.ctx)
	for _, w := range f.prefixCtx {
		if !slices.Contains(f.ctx, w) {
			ctxAll = append(ctxAll, w)
		}
	}
	if len(ctxAll) > maxContext {
		ctxAll = ctxAll[len(ctxAll)-maxContext:]
	}
	// mozc
	c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13 := col(), col(), col(), col(), col(), col(), col(), col(), col(), col(), col(), col(), col()
	for k, c := range cands {
		c1[k] = float64(c.la - cands[d0].la)
		c2[k] = rank[k]
		if k == d0 {
			c3[k] = 1
		}
		c4[k] = float64(c.cost)
		c5[k] = float64(c.len)
		c6[k] = float64(runeLen(c.surf))
		if c.len == cands[d0].len {
			c7[k] = 1
		}
		if f.regStart {
			c8[k] = 1
		}
		c9[k] = float64(K)
		c10[k] = float64(len(ctxAll))
		c11[k], c12[k], c13[k] = charKind(c.surf)
	}
	// local
	cid := make([]int, K)
	n1 := make([]int, K)
	for k, c := range cands {
		cid[k] = st.idOf(c.surf)
		if c.next1 == "" {
			n1[k] = st.EOS
		} else {
			n1[k] = st.idOf(c.next1)
		}
	}
	prevID := st.BOS
	if f.prev != nil {
		prevID = st.idOf(*f.prev)
	}
	uni, df, bp, bn := make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K)
	N := st.N
	own := f.own
	if own.active {
		N--
	}
	for k := range cands {
		i := cid[k]
		if i >= 0 {
			uni[k] = float64(st.uni[i])
			df[k] = float64(st.df[i])
		}
		b1, b2 := st.bigram(prevID, i), st.bigram(i, n1[k])
		if own.active && i >= 0 {
			uni[k] -= float64(own.uni[i])
			if own.df[i] {
				df[k]--
			}
			b1 -= own.bigram[[2]int{prevID, i}]
			b2 -= own.bigram[[2]int{i, n1[k]}]
		}
		uni[k], df[k] = max(uni[k], 0), max(df[k], 0)
		bp[k], bn[k] = float64(max(b1, 0)), float64(max(b2, 0))
	}
	lu, ld, lbp, lbn := col(), col(), col(), col()
	for k := range cands {
		lu[k], ld[k], lbp[k], lbn[k] = math.Log1p(uni[k]), math.Log1p(df[k]), math.Log1p(bp[k]), math.Log1p(bn[k])
	}
	d1, d_df, d2, d3 := col(), col(), col(), col()
	for k := range cands {
		d1[k], d_df[k], d2[k], d3[k] = lu[k]-lu[d0], ld[k]-ld[d0], lbp[k]-lbp[d0], lbn[k]-lbn[d0]
	}
	// cooc: 候補 × 左文脈の内容語の PMI (最大 maxContext 語)
	if plan != nil && !plan.needCooc {
		skip(10)
	} else {
	A := len(ctxAll)
	aid := make([]int, A)
	dfa := make([]float64, A)
	for x, w := range ctxAll {
		aid[x] = st.idOf(w)
		if aid[x] >= 0 {
			dfa[x] = float64(st.df[aid[x]])
			if own.active && own.df[aid[x]] {
				dfa[x]--
			}
		}
		dfa[x] = max(dfa[x], 0)
	}
	pmax, pmean, pmax2, npairs, lnmax := col(), col(), col(), col(), col()
	row := make([]float64, A)
	row2 := make([]float64, A)
	for k := range cands {
		i := cid[k]
		var nmax float64
		cnt := 0.0
		for x := 0; x < A; x++ {
			a := aid[x]
			n := float64(st.pair(i, a))
			if own.active && i >= 0 && a >= 0 && i != a && own.pairs[[2]int{min(i, a), max(i, a)}] {
				n--
			}
			n = max(n, 0)
			p := math.NaN()
			if n > 0 && df[k] > 0 && dfa[x] > 0 {
				p = math.Log(n * float64(N) / (df[k] * dfa[x]))
			}
			row[x] = p
			row2[x] = math.NaN()
			if n >= 2 {
				row2[x] = p
			}
			if n > 0 {
				cnt++
			}
			nmax = max(nmax, n)
		}
		if A == 0 {
			pmax[k], pmean[k], pmax2[k] = math.NaN(), math.NaN(), math.NaN()
		} else {
			pmax[k], pmean[k], pmax2[k] = nanMax(row), nanMean(row), nanMax(row2)
			lnmax[k] = math.Log1p(nmax)
		}
		npairs[k] = cnt
	}
	e1, e_mean, e_max2, e2, e_lnmax := col(), col(), col(), col(), col()
	for k := range cands {
		e1[k], e_mean[k], e_max2[k], e2[k], e_lnmax[k] = pmax[k]-pmax[d0], pmean[k]-pmean[d0], pmax2[k]-pmax2[d0], npairs[k]-npairs[d0], lnmax[k]-lnmax[d0]
	}
	}
	// lnear: 左文脈の直近 2 語 (leftWords + prefix の末尾最大 2 語のうち内容語) との共起 (right.* の左鏡像)
	var leftChain []string
	for _, w := range f.leftWords {
		if w != "" {
			leftChain = append(leftChain, w)
		}
	}
	for _, w := range f.prefix {
		if w != "" {
			leftChain = append(leftChain, w)
		}
	}
	nearLeft := leftChain
	if len(nearLeft) > 2 {
		nearLeft = nearLeft[len(nearLeft)-2:]
	}
	if plan != nil && !plan.needLnear {
		skip(4)
	} else {
	lp, ln, dlp_n, dln_n := col(), col(), col(), col()
	for k := range cands {
		lp[k] = math.NaN()
		var ps []float64
		any := false
		for _, w := range nearLeft {
			if !isContent(w) {
				continue
			}
			any = true
			p, n := f.pmi(cid[k], df[k], float64(N), w)
			ps = append(ps, p)
			if n > 0 {
				ln[k]++
			}
		}
		if any {
			lp[k] = nanMax(ps)
		}
	}
	for k := range cands {
		dlp_n[k], dln_n[k] = lp[k]-lp[d0], ln[k]-ln[d0]
	}
	}
	// right: Mozc が続ける 2 語 (内容語だけ) との共起
	if plan != nil && !plan.needRight {
		skip(4)
	} else {
	rp, rn, drp, drn := col(), col(), col(), col()
	for k, c := range cands {
		rp[k] = math.NaN()
		var ps []float64
		any := false
		for _, w := range []string{c.next1, c.next2} {
			if w == "" || !isContent(w) {
				continue
			}
			any = true
			p, n := f.pmi(cid[k], df[k], float64(N), w)
			ps = append(ps, p)
			if n > 0 {
				rn[k]++
			}
		}
		if any {
			rp[k] = nanMax(ps)
		}
	}
	for k := range cands {
		drp[k], drn[k] = rp[k]-rp[d0], rn[k]-rn[d0]
	}
	}
	// 右の遠距離内容語 (各候補の c.rest から先頭最大 maxContext 語。rfar と vec_w2v で共有する)
	rctx := make([][]string, K)
	for k, c := range cands {
		for _, w := range c.rest {
			if !isContent(w) {
				continue
			}
			rctx[k] = append(rctx[k], w)
			if len(rctx[k]) == maxContext {
				break
			}
		}
	}
	// word2vec: 候補と左右の遠距離内容語 (最大 32 語)・左右の直近 2 語 (内容語フィルタなし) の近さ
	var cv [][]float32
	if v := st.vec; v != nil {
		needCV := plan == nil || plan.needW2VIn || plan.needRalt || plan.needLrCos || plan.needMitW2V || plan.needW2VIO
		if needCV {
			cv = make([][]float32, K)
			for k, c := range cands {
				cv[k] = v.get(c.surf)
			}
		}
		if plan != nil && !plan.needW2VIn {
			skip(12)
		} else {
		var xv [][]float32
		for _, w := range ctxAll {
			if r := v.get(w); r != nil {
				xv = append(xv, r)
			}
		}
		m := meanUnit32(xv, v.dim)
		var pv [][]float32
		for _, w := range nearLeft {
			if r := v.get(w); r != nil {
				pv = append(pv, r)
			}
		}
		pm := meanUnit32(pv, v.dim)
		cmean, cmax, rmean, rmax, cprev, cnext := col(), col(), col(), col(), col(), col()
		for k, c := range cands {
			cmean[k], cmax[k], rmean[k], rmax[k], cprev[k], cnext[k] = math.NaN(), math.NaN(), math.NaN(), math.NaN(), math.NaN(), math.NaN()
			if cv[k] != nil && m != nil {
				cmean[k] = float64(dot32(cv[k], m))
				best := float32(math.Inf(-1))
				for _, x := range xv {
					best = max(best, dot32(cv[k], x))
				}
				cmax[k] = float64(best)
			}
			var rv [][]float32
			for _, w := range rctx[k] {
				if r := v.get(w); r != nil {
					rv = append(rv, r)
				}
			}
			if rm := meanUnit32(rv, v.dim); cv[k] != nil && rm != nil {
				rmean[k] = float64(dot32(cv[k], rm))
				best := float32(math.Inf(-1))
				for _, x := range rv {
					best = max(best, dot32(cv[k], x))
				}
				rmax[k] = float64(best)
			}
			if len(nearLeft) > 0 && pm != nil && cv[k] != nil {
				cprev[k] = float64(dot32(cv[k], pm))
			}
			var nv [][]float32
			hasNext := false
			for _, w := range []string{c.next1, c.next2} {
				if w != "" {
					hasNext = true
					if r := v.get(w); r != nil {
						nv = append(nv, r)
					}
				}
			}
			if hasNext && len(nv) > 0 && cv[k] != nil {
				cnext[k] = float64(dot32(cv[k], meanUnit32(nv, v.dim)))
			}
		}
		dcmean, dcmax, drmean, drmax, dcprev, dcnext := col(), col(), col(), col(), col(), col()
		for k := range cands {
			dcmean[k], dcmax[k] = cmean[k]-cmean[d0], cmax[k]-cmax[d0]
			drmean[k], drmax[k] = rmean[k]-rmean[d0], rmax[k]-rmax[d0]
			dcprev[k], dcnext[k] = cprev[k]-cprev[d0], cnext[k]-cnext[d0]
		}
		}
	}
	// n-gram
	ngramFeaturesPlan(f, cands, cid, d0, col, skip, plan)
	rightFeaturesPlan(f, cands, cid, df, float64(N), d0, rctx, cv, col, skip, plan)
	if plan != nil && !plan.needConn {
		skip(4)
	} else {
		connFeatures(f, cands, d0, col)
	}
	extraAblFeaturesPlan(f, cands, cid, df, float64(N), d0, cv, col, skip, plan)
	mitFeaturesPlan(f, cands, cid, df, float64(N), d0, ctxAll, nearLeft, rctx, cv, col, skip, plan)
	if st.cwng != nil {
		if plan != nil && !plan.needCWN {
			skip(len(cwnCols))
		} else {
			cwordFeatures(f, cands, d0, col)
		}
	}
	if plan != nil && !plan.needCtype {
		skip(len(ctypeCols))
	} else {
		ctypeFeatures(f, cands, d0, col)
	}
	if st.vec != nil && st.vecOut != nil {
		w2v2FeaturesPlan(f, cands, d0, ctxAll, nearLeft, rctx, cv, col, skip, plan)
	}
	if len(F) != cols {
		panic(fmt.Sprintf("feature columns %d, want %d", len(F), cols))
	}
	if plan == nil {
		out := make([]float32, K*cols)
		for j, c := range F {
			for k := range c {
				out[k*cols+j] = float32(c[k])
			}
		}
		return out, d0
	}
	outCols := plan.outCols
	out := make([]float32, K*outCols)
	for j, srcIdx := range plan.selIdx {
		c := F[srcIdx]
		for k := 0; k < K; k++ {
			out[k*outCols+j] = float32(c[k])
		}
	}
	return out, d0
}

func ngramFeaturesPlan(f *fctx, cands []Cand, cid []int, d0 int, col func() []float64, skip func(int), plan *featPlan) {
	needNgram, needCngram := true, true
	if plan != nil {
		needNgram, needCngram = plan.needNgram, plan.needCngram
		if !needNgram && !needCngram {
			skip(27)
			return
		}
	}
	ng := f.st.ng
	st := f.st
	K := len(cands)
	if !needNgram {
		skip(15)
	} else {
	WN := ng.wordN
	chain := make([]int, 0, WN-1+len(f.leftWords)+len(f.prefix))
	for i := 0; i < WN-1; i++ {
		chain = append(chain, st.BOS)
	}
	for _, w := range f.leftWords {
		chain = append(chain, st.idOf(w))
	}
	for _, w := range f.prefix {
		chain = append(chain, st.idOf(w))
	}
	t := len(chain)
	lpc, lpn1, lpn2, lpmean, nterms, tri, tri1, tri2 := make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K)
	hasN1, hasN2 := make([]bool, K), make([]bool, K)
	for k, c := range cands {
		n1, n2 := -2, -2
		if c.next1 != "" {
			n1 = st.idOf(c.next1)
			hasN1[k] = true
		}
		if c.next2 != "" {
			n2 = st.idOf(c.next2)
			hasN2[k] = true
		}
		n1c, n2c := n1, n2
		if n1c == -2 {
			n1c = -1
		}
		if n2c == -2 {
			n2c = -1
		}
		seq := append(slices.Clone(chain), cid[k], n1c, n2c)
		lpc[k], tri[k] = ng.wordLogp(seq[t-WN+1:t], cid[k], f.ngOwn)
		lpn1[k], tri1[k] = ng.wordLogp(seq[t+1-WN+1:t+1], n1c, f.ngOwn)
		lpn2[k], tri2[k] = ng.wordLogp(seq[t+2-WN+1:t+2], n2c, f.ngOwn)
		if n1 == -2 {
			lpn1[k] = math.NaN()
		}
		if n2 == -2 {
			lpn2[k] = math.NaN()
		}
		terms := []float64{lpc[k], lpn1[k], lpn2[k]}
		lpmean[k] = nanMean(terms)
		for _, x := range terms {
			if !math.IsNaN(x) {
				nterms[k]++
			}
		}
	}
	h := []([]float64){lpc, lpn1, lpn2, lpmean}
	for _, x := range h {
		copy(col(), x)
	}
	dlpm, dlpc, dlpn1, dlpn2 := col(), col(), col(), col()
	ltc, ltn1, ltn2 := col(), col(), col()
	dltc, dltn1, dltn2 := col(), col(), col()
	nt := col()
	for k := range cands {
		dlpm[k] = lpmean[k] - lpmean[d0]
		dlpc[k] = lpc[k] - lpc[d0]
		dlpn1[k] = lpn1[k] - lpn1[d0]
		dlpn2[k] = lpn2[k] - lpn2[d0]
		ltc[k] = math.Log1p(max(tri[k], 0))
		if hasN1[k] {
			ltn1[k] = math.Log1p(max(tri1[k], 0))
		} else {
			ltn1[k] = math.NaN()
		}
		if hasN2[k] {
			ltn2[k] = math.Log1p(max(tri2[k], 0))
		} else {
			ltn2[k] = math.NaN()
		}
		nt[k] = nterms[k]
	}
	for k := range cands {
		dltc[k] = ltc[k] - ltc[d0]
		dltn1[k] = ltn1[k] - ltn1[d0]
		dltn2[k] = ltn2[k] - ltn2[d0]
	}
	}
	if !needCngram {
		skip(12)
		return
	}
	context := f.left
	for _, w := range f.prefix {
		context += w
	}
	windows := make([]string, K)
	for k, c := range cands {
		windows[k] = c.surf + c.next1 + c.next2
	}
	clp := ng.charLogp(context, windows, f.ngOwn)
	first, wordMean, nextFirst, nextMean, winMean, winSum := col(), col(), col(), col(), col(), col()
	for k, c := range cands {
		x := clp[k]
		sl := runeLen(c.surf)
		first[k] = math.NaN()
		if len(x) > 0 {
			first[k] = x[0]
		}
		wordMean[k] = math.NaN()
		if c.surf != "" {
			wordMean[k] = meanOf(x[:min(sl, len(x))])
		}
		nextFirst[k], nextMean[k] = math.NaN(), math.NaN()
		if len(x) > sl {
			nextFirst[k] = x[sl]
			nextMean[k] = meanOf(x[sl:])
		}
		winMean[k] = meanOf(x)
		for _, v := range x {
			winSum[k] += v
		}
	}
	dfirst, dwordMean, dnextFirst, dnextMean, dwinMean, dwinSum := col(), col(), col(), col(), col(), col()
	for k := range cands {
		dfirst[k] = first[k] - first[d0]
		dwordMean[k] = wordMean[k] - wordMean[d0]
		dnextFirst[k] = nextFirst[k] - nextFirst[d0]
		dnextMean[k] = nextMean[k] - nextMean[d0]
		dwinMean[k] = winMean[k] - winMean[d0]
		dwinSum[k] = winSum[k] - winSum[d0]
	}
}

// ---------------------------------------------------------------- 判断の点を読んで特徴量を書く

type region struct {
	Region    string  `json:"region"`
	ID        string  `json:"id"`
	Heldout   bool    `json:"heldout"`
	Left      string  `json:"left"`
	GoldWords [][]any `json:"gold_words"`
}

type decision struct {
	Region string  `json:"region"`
	J      int     `json:"j"`
	Gold   int     `json:"gold"`
	Prev   []any   `json:"prev"`
	Cands  []Cand  `json:"cands"`
}

func isValid(sentenceID string) bool {
	h := md5.Sum([]byte(sentenceID))
	r := 0
	for _, b := range h {
		r = (r*256 + int(b)) % 10
	}
	return r == 0
}

type featResult struct {
	X       []float32
	K, d0   int
	gold, j int
	heldout int
	region  string
}

func cmdFeatures(args []string) {
	fs := flag.NewFlagSet("features", flag.ExitOnError)
	out := fs.String("out", outDir(), "出力のフォルダ")
	packedDir := fs.String("packed-dir", "", "read feature statistics directly from a deployed v2 pack")
	packedConn := fs.String("conn", "", "connection.bin used with -packed-dir")
	samples := fs.String("samples", filepath.Join(kkcDir(), "samples"), "samples のフォルダ")
	threads := fs.Int("threads", runtime.NumCPU(), "並べる数")
	perFile := fs.Int("per-file", 200_000, "1 つの npz に入れる判断の点の数")
	appendCword := fs.String("append-cword", "", "既存の feat_<name>_<k>.npz に cwn.* 40列を高速追記する元フォルダ")
	appendCtype := fs.String("append-ctype", "", "既存の feat_<name>_<k>.npz に ctype.* 45列をテーブル読み込みなしで高速追記する元フォルダ")
	verifyFullN := fs.Int("verify-full-n", 0, "検証用: フル loadStats() 計算と -out 側 part0 先頭 N 判断点をビット一致確認する")
	prefetch := fs.Bool("prefetch", false, "事前クエリ収集＋シーケンシャル1パスmerge joinでミニキャッシュを構築してから特徴抽出する")
	saveCache := fs.String("save-cache", "", "-prefetch で構築したミニキャッシュを保存するフォルダ")
	loadCache := fs.String("load-cache", "", "保存済みミニキャッシュを読み込んで高速抽出するフォルダ")
	logHits := fs.String("log-hits", "", "-prefetch Pass 1 時に train 限定の重み付き参照ログ (Step 4 メタ GBDT 用) を出力するフォルダ")
	quantCounts := fs.String("quant-counts", "", "オンザフライカウント量子化検証: log8 | log11 | log16 | prob8")
	quantW2V := fs.String("quant-w2v", "", "オンザフライ W2V 量子化検証: int8 | nf4")
	filterScores := fs.String("filter-scores", "", "Step 6 ミニキャッシュ有効スコアフォルダ (prune-info-curves 出力)")
	filterThresh := fs.String("filter-thresh", "", "Step 6 テーブル別しきい値 JSON (例 {\"wng\":1500,\"cwn\":1400,\"pmi\":1300,\"chr\":7000,\"w2v\":38000})")
	samplesBin := fs.String("samples-bin", "", "pack-samples が出力した事前分割済みサンプルバイナリ")
	w2vCache := fs.String("w2v-cache", "", "pack-w2v-cache が出力した w2v ミニキャッシュ (in+out)")
	w2vSymSign := fs.String("w2v-sym-sign", "", "w2v_sym1 符号ベクトル float32[dim] パス (vec_in 量子化後に sign 掛けで vec_out を生成)")
	colsFile := fs.String("cols-file", "", "抽出する列リスト JSON (指定列のみ計算・出力)")
	outRaw := fs.Bool("out-raw", false, ".npz ではなくフラット X_<name>.f32 + meta.json を直接書き出す")
	batchFile := fs.String("batch-file", "", "常駐バッチモード: JSONL ファイルから複数試行を連続抽出")
	batchStdin := fs.Bool("batch-stdin", false, "常駐バッチモード: 標準入力から JSONL 1行ずつ連続抽出")
	check(fs.Parse(args))
	names := fs.Args()
	if len(names) == 0 {
		names = []string{"train", "valid", "eval"}
	}
	t0 := time.Now()
	if *verifyFullN > 0 {
		st := loadStats()
		if len(featureNames(st)) != featureCount(st) {
			panic(fmt.Sprintf("featureNames=%d != featureCount=%d", len(featureNames(st)), featureCount(st)))
		}
		verifyFullParity(st, *samples, names[0], *out, *verifyFullN)
		return
	}
	if *appendCtype != "" {
		fmt.Printf("ctype-only mode cols=+%d (no corpus tables required)\n", len(ctypeCols))
		check(os.MkdirAll(*out, 0o755))
		for _, name := range names {
			buildCtypeAppendSet(*samples, *appendCtype, name, *out, *threads)
		}
		return
	}
	if *appendCword != "" {
		st := loadCWordOnlyStats()
		fmt.Printf("cword-only stats loaded %.0fs keys=%d cols=+%d\n", time.Since(t0).Seconds(), len(st.cwng.keys), len(cwnCols))
		check(os.MkdirAll(*out, 0o755))
		for _, name := range names {
			buildCwordAppendSet(st, *samples, *appendCword, name, *out, *threads)
		}
		return
	}
	var selCols []string
	if *colsFile != "" {
		selCols = loadColsFile(*colsFile)
	}
	var st *Stats
	if *packedDir != "" {
		if *packedConn == "" || *loadCache != "" || *prefetch || *quantCounts != "" || *quantW2V != "" {
			panic("-packed-dir requires -conn and uses the pack's own statistics and quantization")
		}
		st = loadStatsFromPackV2WithConn(*packedDir, loadMatrixFrom(*packedConn))
	} else if *loadCache != "" && *w2vCache != "" {
		needOut := colsNeedW2VOut(selCols)
		needSeg := (*samplesBin == "")
		needConn := colsNeedConn(selCols)
		st = loadStatsFast(*w2vCache, needOut, needSeg, needConn)
	} else {
		st = loadStats()
		if st.vec != nil {
			st.vec.rebuildUnit()
		}
		if st.vecOut != nil {
			st.vecOut.rebuildUnit()
		}
		fmt.Printf("stats loaded %.0fs V=%d N=%d bigrams=%d pairs=%d cols=%d\n", time.Since(t0).Seconds(), st.V, st.N, len(st.bk), len(st.pk), featureCount(st))
	}
	if len(featureNames(st)) != featureCount(st) {
		panic(fmt.Sprintf("featureNames=%d != featureCount=%d", len(featureNames(st)), featureCount(st)))
	}
	var maxes map[string]int64
	if *loadCache != "" {
		maxes = loadMiniCache(*loadCache, st, false)
	} else if *prefetch {
		maxes = prefetchDecisionSets(st, *samples, names, *threads, *saveCache, *logHits)
	}

	// 常駐バッチモード (-batch-file / -batch-stdin)
	if *batchFile != "" || *batchStdin {
		if *samplesBin == "" {
			panic("-batch-file / -batch-stdin requires -samples-bin")
		}
		ps := loadPackedSamples(*samplesBin)
		plan := buildFeatPlan(st, selCols)
		snap := captureMiniCacheSnapshot(st, maxes, *filterScores)
		if *w2vSymSign != "" {
			snap.symSign = loadSymSignF32(*w2vSymSign, snap.vInDim)
			fmt.Printf("[w2v-sym1] loaded sign vector dim=%d from %s\n", len(snap.symSign), *w2vSymSign)
		}
		fmt.Printf("[batch:ready] init=%.2fs cols=%d\n", time.Since(t0).Seconds(), plan.outCols)
		if *batchFile != "" {
			bf, err := os.Open(*batchFile)
			check(err)
			defer bf.Close()
			runBatchRawLoop(st, snap, ps, plan, names, *quantCounts, *quantW2V, *threads, bf)
		} else {
			runBatchRawLoop(st, snap, ps, plan, names, *quantCounts, *quantW2V, *threads, os.Stdin)
		}
		return
	}

	if *filterScores != "" && *filterThresh != "" {
		applyMiniCacheFilter(st, *filterScores, *filterThresh)
	}
	if *quantCounts != "" {
		applyQuantCounts(st, *quantCounts, maxes)
	}
	if *quantW2V != "" {
		quantizeVectors(st.vec, *quantW2V)
		if *w2vSymSign != "" && st.vec != nil {
			symSign := loadSymSignF32(*w2vSymSign, st.vec.dim)
			st.vecOut = buildSymOutVectors(st.vec, symSign)
			fmt.Printf("[quant:w2v] applied %s + sym1 sign (single-table)\n", *quantW2V)
		} else {
			quantizeVectors(st.vecOut, *quantW2V)
			fmt.Printf("[quant:w2v] applied %s\n", *quantW2V)
		}
	} else if *w2vSymSign != "" && st.vec != nil {
		symSign := loadSymSignF32(*w2vSymSign, st.vec.dim)
		st.vecOut = buildSymOutVectors(st.vec, symSign)
	}
	if *loadCache != "" {
		buildMiniCacheHashes(st)
	}
	check(os.MkdirAll(*out, 0o755))
	if *outRaw {
		if *samplesBin == "" {
			panic("-out-raw requires -samples-bin")
		}
		ps := loadPackedSamples(*samplesBin)
		plan := buildFeatPlan(st, selCols)
		meta := rawFeatMeta{Cols: plan.selNames, Splits: map[string]rawSplitMeta{}}
		for _, name := range names {
			sp, ok := ps.Splits[name]
			if !ok {
				panic("split not found in samples-bin: " + name)
			}
			meta.Splits[name] = writeRawSplit(st, name, sp, plan, *out, *threads, true)
		}
		mb, err := json.MarshalIndent(meta, "", "  ")
		check(err)
		check(os.WriteFile(filepath.Join(*out, "meta.json"), mb, 0o644))
		fmt.Printf("[raw:done] total=%.2fs out=%s\n", time.Since(t0).Seconds(), *out)
		return
	}
	for _, name := range names {
		buildDecisionSet(st, *samples, name, *out, *threads, *perFile)
	}
}

func buildDecisionSet(st *Stats, samples, name, out string, threads, perFile int) {
	t0 := time.Now()
	src := "train"
	if name == "eval" {
		src = "eval"
	} else if name != "train" && name != "valid" {
		src = name // 試しに作った組 (samples/<name>_decisions.jsonl、学習側として一つ抜きをする)
	}
	regions := map[string]*region{}
	forJSONL(filepath.Join(samples, src+"_regions.jsonl"), func(b []byte) {
		r := &region{}
		check(json.Unmarshal(b, r))
		regions[r.Region] = r
	})

	cols := featureCount(st)
	fnames := featureNames(st)
	if len(fnames) != cols {
		panic(fmt.Sprintf("featureNames=%d != featureCount=%d", len(fnames), cols))
	}
	ndescr, nb := unicodeArray(fnames)
	old, _ := filepath.Glob(filepath.Join(out, fmt.Sprintf("feat_%s_*.npz", name)))
	for _, p := range old {
		check(os.Remove(p))
	}

	workerSegs := make([]*segmenter, threads)
	workerLastSid := make([]string, threads)
	workerOwn := make([]*Own, threads)
	workerNgo := make([]*ngOwn, threads)
	workerCwo := make([]*CWordOwn, threads)
	for w := 0; w < threads; w++ {
		workerSegs[w] = &segmenter{st: st, cache: map[string][]string{}}
	}

	type job struct {
		r *region
		d decision
	}

	totalDecs := 0
	totalRows := 0
	writePart := func(part int, batch []job) {
		if len(batch) == 0 {
			return
		}
		res := make([]featResult, len(batch))
		jobs := make(chan int, len(batch))
		for i := range batch {
			jobs <- i
		}
		close(jobs)
		var wg sync.WaitGroup
		for w := 0; w < threads; w++ {
			wg.Add(1)
			go func(w int) {
				defer wg.Done()
				seg := workerSegs[w]
				for idx := range jobs {
					r, d := batch[idx].r, batch[idx].d
					sid := ""
					if src != "eval" {
						sid = r.ID
					}
					if workerOwn[w] == nil || sid != workerLastSid[w] {
						workerOwn[w] = newOwn(st, sid)
						workerNgo[w] = nil
						if workerOwn[w].active {
							workerNgo[w] = st.ng.own(sid)
						}
						workerCwo[w] = nil
						if st.cwng != nil && sid != "" {
							workerCwo[w] = st.cwng.Own(sid)
						}
						workerLastSid[w] = sid
					}
					var prefixCtx, prefixWords []string
					for i, gw := range r.GoldWords {
						s := gw[0].(string)
						if i < d.J {
							prefixWords = append(prefixWords, s)
						}
						if i < d.J && isContent(s) {
							prefixCtx = append(prefixCtx, s)
						}
					}
					var prev *string
					prevRid := 0
					if len(d.Prev) > 0 {
						p := d.Prev[0].(string)
						prev = &p
						prevRid = int(d.Prev[4].(float64))
					}
					var leftWords, leftCWords []string
					if r.Left != "" {
						leftWords = seg.segment(r.Left)
						leftCWords = seg.cwContentWords(r.Left)
					}
					f := &fctx{
						st: st, own: workerOwn[w], ngOwn: workerNgo[w], cwOwn: workerCwo[w],
						ctx: seg.leftContext(r.Left), prefixCtx: prefixCtx,
						prev: prev, prevRid: prevRid, regStart: d.J == 0,
						left: r.Left, leftWords: leftWords, prefix: prefixWords, leftCWords: leftCWords,
					}
					X, d0 := decisionFeatures(f, d.Cands)
					fr := featResult{X: X, K: len(d.Cands), d0: d0, gold: d.Gold, j: d.J, region: d.Region}
					if r.Heldout {
						fr.heldout = 1
					}
					res[idx] = fr
				}
			}(w)
		}
		wg.Wait()

		var X []float32
		var groups, d0, gold, heldout, js []int64
		var y []int8
		var regs []string
		partRows := 0
		for _, r := range res {
			partRows += r.K
		}
		X = make([]float32, 0, partRows*cols)
		groups = make([]int64, 0, len(res))
		y = make([]int8, 0, partRows)
		d0 = make([]int64, 0, len(res))
		gold = make([]int64, 0, len(res))
		heldout = make([]int64, 0, len(res))
		js = make([]int64, 0, len(res))
		regs = make([]string, 0, len(res))
		for i := range res {
			r := &res[i]
			X = append(X, r.X...)
			r.X = nil
			groups = append(groups, int64(r.K))
			for k := 0; k < r.K; k++ {
				if k == r.gold {
					y = append(y, 1)
				} else {
					y = append(y, 0)
				}
			}
			d0 = append(d0, int64(r.d0))
			gold = append(gold, int64(r.gold))
			heldout = append(heldout, int64(r.heldout))
			regs = append(regs, r.region)
			js = append(js, int64(r.j))
		}
		udescr, ub := unicodeArray(regs)
		writeNpz(filepath.Join(out, fmt.Sprintf("feat_%s_%d.npz", name, part)), []npzEntry{
			{"X", "<f4", []int{len(X) / cols, cols}, toBytes(X)},
			{"groups", "<i8", []int{len(groups)}, toBytes(groups)},
			{"y", "|i1", []int{len(y)}, toBytes(y)},
			{"d0", "<i8", []int{len(d0)}, toBytes(d0)},
			{"gold", "<i8", []int{len(gold)}, toBytes(gold)},
			{"heldout", "<i8", []int{len(heldout)}, toBytes(heldout)},
			{"region", udescr, []int{len(regs)}, ub},
			{"j", "<i8", []int{len(js)}, toBytes(js)},
			{"names", ndescr, []int{len(fnames)}, nb},
		})
		totalDecs += len(res)
		totalRows += partRows
		fmt.Printf("[%s] part %d wrote decisions=%d rows=%d %.0fs\n", name, part, len(res), partRows, time.Since(t0).Seconds())
	}

	// 判断の点を順に読んで perFile 個ごとに処理・書き出し (メモリ節約のためバッチ解放)
	f, err := os.Open(filepath.Join(samples, src+"_decisions.jsonl"))
	check(err)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<28)
	n := 0
	part := 0
	batch := make([]job, 0, perFile)
	for sc.Scan() {
		var d decision
		check(json.Unmarshal(sc.Bytes(), &d))
		r := regions[d.Region]
		if (name == "train" || name == "valid") && isValid(r.ID) != (name == "valid") {
			continue
		}
		if len(d.Cands) < 2 {
			continue
		}
		batch = append(batch, job{r, d})
		n++
		if n%100000 == 0 {
			fmt.Printf("[%s] read %d decisions %.0fs\n", name, n, time.Since(t0).Seconds())
		}
		if len(batch) >= perFile {
			writePart(part, batch)
			part++
			batch = make([]job, 0, perFile)
		}
	}
	check(sc.Err())
	f.Close()
	if len(batch) > 0 {
		writePart(part, batch)
	}
	fmt.Printf("[%s] done decisions=%d rows=%d %.0fs\n", name, totalDecs, totalRows, time.Since(t0).Seconds())
}

// appendFeatureColsSet: 既存の feat_<name>_<k>.npz に addNames 列群を追記して out に書き出す共通処理。
func appendFeatureColsSet(
	samples, baseDir, name, out string, threads int, addNames []string,
	computeFn func(w int, src string, r *region, d *decision, d0 int, col func() []float64),
) {
	t0 := time.Now()
	src := "train"
	if name == "eval" {
		src = "eval"
	} else if name != "train" && name != "valid" {
		src = name
	}
	regions := map[string]*region{}
	forJSONL(filepath.Join(samples, src+"_regions.jsonl"), func(b []byte) {
		r := &region{}
		check(json.Unmarshal(b, r))
		regions[r.Region] = r
	})

	old, _ := filepath.Glob(filepath.Join(out, fmt.Sprintf("feat_%s_*.npz", name)))
	for _, p := range old {
		check(os.Remove(p))
	}

	f, err := os.Open(filepath.Join(samples, src+"_decisions.jsonl"))
	check(err)
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<28)

	type job struct {
		r *region
		d decision
	}

	nextBatch := func(want int) []job {
		batch := make([]job, 0, want)
		for len(batch) < want && sc.Scan() {
			var d decision
			check(json.Unmarshal(sc.Bytes(), &d))
			r := regions[d.Region]
			if (name == "train" || name == "valid") && isValid(r.ID) != (name == "valid") {
				continue
			}
			if len(d.Cands) < 2 {
				continue
			}
			batch = append(batch, job{r, d})
		}
		check(sc.Err())
		if len(batch) != want {
			panic(fmt.Sprintf("[%s] decision count mismatch: got %d, want %d", name, len(batch), want))
		}
		return batch
	}

	addCols := len(addNames)
	totalDecs, totalRows := 0, 0
	for part := 0; ; part++ {
		inPath := filepath.Join(baseDir, fmt.Sprintf("feat_%s_%d.npz", name, part))
		z, err := zip.OpenReader(inPath)
		if err != nil {
			if part == 0 {
				panic(err)
			}
			break
		}

		arrs := map[string]npyArray{}
		for _, zf := range z.File {
			key := strings.TrimSuffix(zf.Name, ".npy")
			arrs[key] = readZipNpy(zf)
		}
		z.Close()

		origNames := decodeUnicodeArray(arrs["names"])
		for _, an := range addNames {
			if slices.Contains(origNames, an) {
				panic(fmt.Sprintf("%s: column %s already exists", inPath, an))
			}
		}
		oldCols := len(origNames)
		newNames := append(append([]string{}, origNames...), addNames...)
		newCols := len(newNames)
		ndescr, nb := unicodeArray(newNames)

		origXArr := arrs["X"]
		if origXArr.shape[1] != oldCols {
			panic(fmt.Sprintf("%s: X cols %d != names %d", inPath, origXArr.shape[1], oldCols))
		}
		origX := asSlice[float32](origXArr, "<f4")
		partRows := origXArr.shape[0]
		groups := asSlice[int64](arrs["groups"], "<i8")
		d0s := asSlice[int64](arrs["d0"], "<i8")
		golds := asSlice[int64](arrs["gold"], "<i8")
		js := asSlice[int64](arrs["j"], "<i8")
		regs := decodeUnicodeArray(arrs["region"])

		batch := nextBatch(len(groups))
		addPart := make([][]float32, len(batch))
		jobsCh := make(chan int, len(batch))
		for i := range batch {
			jobsCh <- i
		}
		close(jobsCh)

		var wg sync.WaitGroup
		for w := 0; w < threads; w++ {
			wg.Add(1)
			go func(w int) {
				defer wg.Done()
				for idx := range jobsCh {
					r, d := batch[idx].r, &batch[idx].d
					if int64(len(d.Cands)) != groups[idx] || d.Region != regs[idx] || int64(d.J) != js[idx] || int64(d.Gold) != golds[idx] {
						panic(fmt.Sprintf("[%s part %d idx %d] metadata mismatch with base npz", name, part, idx))
					}
					d0 := 0
					for k := range d.Cands {
						if d.Cands[k].la < d.Cands[d0].la {
							d0 = k
						}
					}
					if int64(d0) != d0s[idx] {
						panic(fmt.Sprintf("[%s part %d idx %d] d0 mismatch: %d != %d", name, part, idx, d0, d0s[idx]))
					}
					K := len(d.Cands)
					F := make([][]float64, 0, addCols)
					col := func() []float64 { c := make([]float64, K); F = append(F, c); return c }
					computeFn(w, src, r, d, d0, col)
					if len(F) != addCols {
						panic(fmt.Sprintf("append feature columns %d, want %d", len(F), addCols))
					}
					outC := make([]float32, K*addCols)
					for j, c := range F {
						for k := range c {
							outC[k*addCols+j] = float32(c[k])
						}
					}
					addPart[idx] = outC
				}
			}(w)
		}
		wg.Wait()

		newX := make([]float32, partRows*newCols)
		rowOff := 0
		for idx, addFlat := range addPart {
			K := int(groups[idx])
			for k := 0; k < K; k++ {
				srcOff := (rowOff + k) * oldCols
				dstOff := (rowOff + k) * newCols
				copy(newX[dstOff:dstOff+oldCols], origX[srcOff:srcOff+oldCols])
				copy(newX[dstOff+oldCols:dstOff+newCols], addFlat[k*addCols:(k+1)*addCols])
			}
			rowOff += K
		}
		if rowOff != partRows {
			panic(fmt.Sprintf("[%s part %d] rowOff %d != partRows %d", name, part, rowOff, partRows))
		}
		origX = nil
		delete(arrs, "X")
		addPart = nil
		batch = nil
		runtime.GC()

		writeNpz(filepath.Join(out, fmt.Sprintf("feat_%s_%d.npz", name, part)), []npzEntry{
			{"X", "<f4", []int{partRows, newCols}, toBytes(newX)},
			{"groups", arrs["groups"].descr, arrs["groups"].shape, arrs["groups"].data},
			{"y", arrs["y"].descr, arrs["y"].shape, arrs["y"].data},
			{"d0", arrs["d0"].descr, arrs["d0"].shape, arrs["d0"].data},
			{"gold", arrs["gold"].descr, arrs["gold"].shape, arrs["gold"].data},
			{"heldout", arrs["heldout"].descr, arrs["heldout"].shape, arrs["heldout"].data},
			{"region", arrs["region"].descr, arrs["region"].shape, arrs["region"].data},
			{"j", arrs["j"].descr, arrs["j"].shape, arrs["j"].data},
			{"names", ndescr, []int{newCols}, nb},
		})
		newX = nil
		arrs = nil
		runtime.GC()

		totalDecs += len(groups)
		totalRows += partRows
		fmt.Printf("[%s] append part %d wrote decisions=%d rows=%d cols=%d->%d %.0fs\n", name, part, len(groups), partRows, oldCols, newCols, time.Since(t0).Seconds())
	}

	// 未消費レコードが残っていないことを確認
	for sc.Scan() {
		var d decision
		check(json.Unmarshal(sc.Bytes(), &d))
		r := regions[d.Region]
		if (name == "train" || name == "valid") && isValid(r.ID) != (name == "valid") {
			continue
		}
		if len(d.Cands) < 2 {
			continue
		}
		panic(fmt.Sprintf("[%s] extra decisions remained after reading all npz parts", name))
	}
	check(sc.Err())
	fmt.Printf("[%s] append done decisions=%d rows=%d %.0fs\n", name, totalDecs, totalRows, time.Since(t0).Seconds())
}

func extractPrefixWords(r *region, d *decision) []string {
	var prefixWords []string
	for i, gw := range r.GoldWords {
		if i < d.J {
			prefixWords = append(prefixWords, gw[0].(string))
		}
	}
	return prefixWords
}

func buildCwordAppendSet(st *Stats, samples, baseDir, name, out string, threads int) {
	workerSegs := make([]*segmenter, threads)
	workerLastSid := make([]string, threads)
	workerCwo := make([]*CWordOwn, threads)
	for w := 0; w < threads; w++ {
		workerSegs[w] = &segmenter{st: st, cache: map[string][]string{}}
	}
	appendFeatureColsSet(samples, baseDir, name, out, threads, cwnCols, func(w int, src string, r *region, d *decision, d0 int, col func() []float64) {
		sid := ""
		if src != "eval" {
			sid = r.ID
		}
		if sid != workerLastSid[w] {
			workerCwo[w] = nil
			if sid != "" {
				workerCwo[w] = st.cwng.Own(sid)
			}
			workerLastSid[w] = sid
		}
		var leftCWords []string
		if r.Left != "" {
			leftCWords = workerSegs[w].cwContentWords(r.Left)
		}
		fc := &fctx{
			st: st, cwOwn: workerCwo[w],
			left: r.Left, prefix: extractPrefixWords(r, d), leftCWords: leftCWords,
		}
		cwordFeatures(fc, d.Cands, d0, col)
	})
}

func buildCtypeAppendSet(samples, baseDir, name, out string, threads int) {
	appendFeatureColsSet(samples, baseDir, name, out, threads, ctypeCols, func(w int, src string, r *region, d *decision, d0 int, col func() []float64) {
		fc := &fctx{
			left: r.Left, prefix: extractPrefixWords(r, d),
		}
		ctypeFeatures(fc, d.Cands, d0, col)
	})
}

func verifyFullParity(st *Stats, samples, name, out string, limit int) {
	t0 := time.Now()
	src := "train"
	if name == "eval" {
		src = "eval"
	} else if name != "train" && name != "valid" {
		src = name
	}
	npzPath := filepath.Join(out, fmt.Sprintf("feat_%s_0.npz", name))
	z, err := zip.OpenReader(npzPath)
	check(err)
	defer z.Close()
	arrs := map[string]npyArray{}
	for _, zf := range z.File {
		arrs[strings.TrimSuffix(zf.Name, ".npy")] = readZipNpy(zf)
	}
	npzNames := decodeUnicodeArray(arrs["names"])
	fullNames := featureNames(st)
	if !slices.Equal(npzNames, fullNames) {
		panic(fmt.Sprintf("names mismatch: npz=%d full=%d", len(npzNames), len(fullNames)))
	}
	Xnpz := asSlice[float32](arrs["X"], "<f4")
	cols := len(fullNames)
	groups := asSlice[int64](arrs["groups"], "<i8")
	d0s := asSlice[int64](arrs["d0"], "<i8")
	regs := decodeUnicodeArray(arrs["region"])
	js := asSlice[int64](arrs["j"], "<i8")

	regions := map[string]*region{}
	forJSONL(filepath.Join(samples, src+"_regions.jsonl"), func(b []byte) {
		r := &region{}
		check(json.Unmarshal(b, r))
		regions[r.Region] = r
	})

	f, err := os.Open(filepath.Join(samples, src+"_decisions.jsonl"))
	check(err)
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<28)

	seg := &segmenter{st: st, cache: map[string][]string{}}
	lastSid := ""
	var own *Own
	var ngo *ngOwn
	var cwo *CWordOwn

	decIdx := 0
	rowOff := 0
	nanMismatches := 0
	valMismatches := 0
	for decIdx < limit && sc.Scan() {
		var d decision
		check(json.Unmarshal(sc.Bytes(), &d))
		r := regions[d.Region]
		if (name == "train" || name == "valid") && isValid(r.ID) != (name == "valid") {
			continue
		}
		if len(d.Cands) < 2 {
			continue
		}
		if d.Region != regs[decIdx] || int64(d.J) != js[decIdx] || int64(len(d.Cands)) != groups[decIdx] {
			panic(fmt.Sprintf("verify meta mismatch at %d", decIdx))
		}
		sid := ""
		if src != "eval" {
			sid = r.ID
		}
		if own == nil || sid != lastSid {
			own = newOwn(st, sid)
			ngo = nil
			if own.active {
				ngo = st.ng.own(sid)
			}
			cwo = nil
			if st.cwng != nil && sid != "" {
				cwo = st.cwng.Own(sid)
			}
			lastSid = sid
		}
		var prefixCtx, prefixWords []string
		for i, gw := range r.GoldWords {
			s := gw[0].(string)
			if i < d.J {
				prefixWords = append(prefixWords, s)
			}
			if i < d.J && isContent(s) {
				prefixCtx = append(prefixCtx, s)
			}
		}
		var prev *string
		prevRid := 0
		if len(d.Prev) > 0 {
			p := d.Prev[0].(string)
			prev = &p
			prevRid = int(d.Prev[4].(float64))
		}
		var leftWords, leftCWords []string
		if r.Left != "" {
			leftWords = seg.segment(r.Left)
			leftCWords = seg.cwContentWords(r.Left)
		}
		fc := &fctx{
			st: st, own: own, ngOwn: ngo, cwOwn: cwo,
			ctx: seg.leftContext(r.Left), prefixCtx: prefixCtx,
			prev: prev, prevRid: prevRid, regStart: d.J == 0,
			left: r.Left, leftWords: leftWords, prefix: prefixWords, leftCWords: leftCWords,
		}
		Xfull, d0 := decisionFeatures(fc, d.Cands)
		if int64(d0) != d0s[decIdx] {
			panic(fmt.Sprintf("d0 mismatch at %d: %d vs %d", decIdx, d0, d0s[decIdx]))
		}
		K := len(d.Cands)
		for k := 0; k < K; k++ {
			for c := 0; c < cols; c++ {
				a := Xfull[k*cols+c]
				b := Xnpz[(rowOff+k)*cols+c]
				aNan := math.IsNaN(float64(a))
				bNan := math.IsNaN(float64(b))
				if aNan != bNan {
					nanMismatches++
					if nanMismatches <= 10 {
						fmt.Printf("NAN MISMATCH dec=%d k=%d col=%s full=%v npz=%v\n", decIdx, k, fullNames[c], a, b)
					}
				} else if !aNan && math.Float32bits(a) != math.Float32bits(b) {
					valMismatches++
					if valMismatches <= 10 {
						fmt.Printf("VAL MISMATCH dec=%d k=%d col=%s full=%g npz=%g\n", decIdx, k, fullNames[c], a, b)
					}
				}
			}
		}
		rowOff += K
		decIdx++
	}
	if nanMismatches > 0 || valMismatches > 0 {
		panic(fmt.Sprintf("VERIFY FAILED: nanMismatches=%d valMismatches=%d", nanMismatches, valMismatches))
	}
	fmt.Printf("VERIFY PASSED: %d decisions (%d rows x %d cols) bit-exact in %.1fs\n", decIdx, rowOff, cols, time.Since(t0).Seconds())
}

// extraAblFeaturesPlan: 単独追加の検証用特徴量 (lag.la_no_wcost 1列 + lr 20列 + cbnd 20列)。plan により不要ブロックをスキップ可能。
func extraAblFeaturesPlan(f *fctx, cands []Cand, cid []int, df []float64, N float64, d0 int, cv [][]float32, col func() []float64, skip func(int), plan *featPlan) {
	st := f.st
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

	// 1) lag.la_no_wcost (1列)
	if plan != nil && !plan.needLag {
		skip(1)
	} else {
		laNoWcost := make([]float64, K)
		for k := 0; k < K; k++ {
			laNoWcost[k] = float64(cands[k].la-cands[d0].la) - float64(cands[k].cost-cands[d0].cost)
		}
		emit(laNoWcost)
	}

	// 2) 左右文脈統合プール lr.* (PMI 12列 + st.vec != nil 時 w2v 8列)
	needLrAny := plan == nil || plan.needLrN || plan.needLrPmi || (st.vec != nil && plan.needLrCos)
	var lrctx []string
	M := 0
	if needLrAny {
		lctx := slices.Clone(f.ctx)
		for _, w := range f.prefixCtx {
			if !slices.Contains(lctx, w) {
				lctx = append(lctx, w)
			}
		}
		if len(lctx) > maxContext {
			lctx = lctx[len(lctx)-maxContext:]
		}
		var rctxD0 []string
		for _, w := range cands[d0].rest {
			if isContent(w) && !slices.Contains(rctxD0, w) {
				rctxD0 = append(rctxD0, w)
				if len(rctxD0) == maxContext {
					break
				}
			}
		}
		lrctx = slices.Clone(lctx)
		for _, w := range rctxD0 {
			if !slices.Contains(lrctx, w) {
				lrctx = append(lrctx, w)
			}
		}
		M = len(lrctx)
	}

	descValid := func(row []float64) ([]float64, []float64) {
		var valid, pos []float64
		for _, v := range row {
			if !math.IsNaN(v) {
				valid = append(valid, v)
				if v > 0 {
					pos = append(pos, v)
				}
			}
		}
		sort.Slice(valid, func(i, j int) bool { return valid[i] > valid[j] })
		sort.Slice(pos, func(i, j int) bool { return pos[i] > pos[j] })
		return valid, pos
	}

	if plan != nil && !plan.needLrPmi {
		if plan.needLrN {
			nWords := make([]float64, K)
			for k := 0; k < K; k++ {
				nWords[k] = float64(M)
			}
			emit(nWords)
			skip(11)
		} else {
			skip(12)
		}
	} else {
	nWords := make([]float64, K)
	pMax, p2nd, pPos2nd := make([]float64, K), make([]float64, K), make([]float64, K)
	pTop2, pPosSum := make([]float64, K), make([]float64, K)
	dPmiMaxZero := make([]float64, K)

	for k := 0; k < K; k++ {
		nWords[k] = float64(M)
		if M == 0 {
			pMax[k], p2nd[k], pPos2nd[k] = math.NaN(), math.NaN(), math.NaN()
			pTop2[k], pPosSum[k] = math.NaN(), math.NaN()
			continue
		}
		row := make([]float64, M)
		for x, w := range lrctx {
			row[x], _ = f.pmi(cid[k], df[k], N, w)
		}
		pv, pp := descValid(row)
		if len(pv) >= 1 {
			pMax[k] = pv[0]
		} else {
			pMax[k] = math.NaN()
		}
		if len(pv) >= 2 {
			p2nd[k] = pv[1]
		} else {
			p2nd[k] = math.NaN()
		}
		if len(pp) >= 2 {
			pPos2nd[k] = pp[1]
		}
		for idx, v := range pp {
			pPosSum[k] += v
			if idx < 2 {
				pTop2[k] += v
			}
		}
	}
	nz := func(v float64) float64 {
		if math.IsNaN(v) {
			return 0.0
		}
		return v
	}
	for k := 0; k < K; k++ {
		if M == 0 {
			dPmiMaxZero[k] = math.NaN()
		} else {
			dPmiMaxZero[k] = nz(pMax[k]) - nz(pMax[d0])
		}
	}
	emit(nWords)
	emitPair(pMax)
	emit(dPmiMaxZero)
	emitPair(p2nd)
	emitPair(pPos2nd)
	emitPair(pTop2)
	emitPair(pPosSum)
	}

	if st.vec != nil {
		if plan != nil && !plan.needLrCos {
			skip(8)
		} else {
		pv := make([][]float32, M)
		nVec := 0
		for x, w := range lrctx {
			pv[x] = st.vec.get(w)
			if pv[x] != nil {
				nVec++
			}
		}
		cMax, c2nd, cTop2, cPosSum := make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K)
		for k := 0; k < K; k++ {
			if nVec == 0 || cv[k] == nil {
				cMax[k], c2nd[k], cTop2[k], cPosSum[k] = math.NaN(), math.NaN(), math.NaN(), math.NaN()
				continue
			}
			row := make([]float64, M)
			for x := 0; x < M; x++ {
				if pv[x] != nil {
					row[x] = float64(dot32(cv[k], pv[x]))
				} else {
					row[x] = math.NaN()
				}
			}
			cv_, cp := descValid(row)
			if len(cv_) >= 1 {
				cMax[k] = cv_[0]
			} else {
				cMax[k] = math.NaN()
			}
			if len(cv_) >= 2 {
				c2nd[k] = cv_[1]
			} else {
				c2nd[k] = math.NaN()
			}
			for idx, v := range cp {
				cPosSum[k] += v
				if idx < 2 {
					cTop2[k] += v
				}
			}
		}
		emitPair(cMax)
		emitPair(c2nd)
		emitPair(cTop2)
		emitPair(cPosSum)
		}
	}

	// 3) 複合語・接辞の境界 1 文字相性 cbnd.* (20列)
	if plan != nil && !plan.needCbnd {
		skip(20)
		return
	}
	ng := st.ng
	charT := float64(ng.charTotal)
	cCount := func(codes ...uint64) float64 {
		return ng.charCount(codes, f.ngOwn)
	}
	charPairStats := func(c1, c2 uint64) (lp, revLP, pmi, pmiZero float64) {
		n12 := cCount(c1, c2)
		n1 := cCount(c1)
		n2 := cCount(c2)
		if n12 > 0 && n1 > 0 {
			num := n12
			if num > n1 {
				num = n1
			}
			lp = math.Log(num / n1)
		} else if c2 != eosChar && n2 > 0 && charT > 0 {
			num := n2
			if num > charT {
				num = charT
			}
			lp = backoff + math.Log(num/charT)
		} else {
			lp = floorLP
		}
		if n12 > 0 && n2 > 0 {
			num := n12
			if num > n2 {
				num = n2
			}
			revLP = math.Log(num / n2)
		} else if c1 != bosChar && n1 > 0 && charT > 0 {
			num := n1
			if num > charT {
				num = charT
			}
			revLP = backoff + math.Log(num/charT)
		} else {
			revLP = floorLP
		}
		if c1 != bosChar && c2 != eosChar && n1 > 0 && n2 > 0 && charT > 0 {
			if n12 > 0 {
				pmi = math.Log(n12 * charT / (n1 * n2))
				pmiZero = pmi
			} else {
				pmi = math.NaN()
				pmiZero = 0.0
			}
		} else {
			pmi = math.NaN()
			pmiZero = math.NaN()
		}
		return
	}

	leftFull := numClass(f.left + strings.Join(f.prefix, ""))
	prevLast := uint64(bosChar)
	if leftFull != "" {
		lr_, _ := utf8.DecodeLastRuneInString(leftFull)
		prevLast = uint64(lr_)
	}

	leftLP, leftRevLP, leftPMI, leftPMIZero := make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K)
	rightLP, rightRevLP, rightPMI, rightPMIZero := make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K)
	bothLP, bothPMI := make([]float64, K), make([]float64, K)

	for k, c := range cands {
		candNC := numClass(c.surf)
		if candNC == "" {
			leftLP[k], leftRevLP[k], leftPMI[k], leftPMIZero[k] = math.NaN(), math.NaN(), math.NaN(), math.NaN()
			rightLP[k], rightRevLP[k], rightPMI[k], rightPMIZero[k] = math.NaN(), math.NaN(), math.NaN(), math.NaN()
		} else {
			cf, _ := utf8.DecodeRuneInString(candNC)
			cl, _ := utf8.DecodeLastRuneInString(candNC)
			leftLP[k], leftRevLP[k], leftPMI[k], leftPMIZero[k] = charPairStats(prevLast, uint64(cf))

			nxtRaw := c.next1
			if c.len == cands[d0].len {
				nxtRaw = cands[d0].next1
			}
			if nxtRaw == "" {
				rightLP[k], rightRevLP[k], rightPMI[k], rightPMIZero[k] = charPairStats(uint64(cl), eosChar)
			} else {
				nxtNC := numClass(nxtRaw)
				if nxtNC == "" {
					rightLP[k], rightRevLP[k], rightPMI[k], rightPMIZero[k] = math.NaN(), math.NaN(), math.NaN(), math.NaN()
				} else {
					nf, _ := utf8.DecodeRuneInString(nxtNC)
					rightLP[k], rightRevLP[k], rightPMI[k], rightPMIZero[k] = charPairStats(uint64(cl), uint64(nf))
				}
			}
		}
		bothLP[k] = leftLP[k] + rightLP[k]
		okL := !math.IsNaN(leftPMIZero[k])
		okR := !math.IsNaN(rightPMIZero[k])
		switch {
		case okL && okR:
			bothPMI[k] = leftPMIZero[k] + rightPMIZero[k]
		case okL:
			bothPMI[k] = leftPMIZero[k]
		case okR:
			bothPMI[k] = rightPMIZero[k]
		default:
			bothPMI[k] = math.NaN()
		}
	}
	emitPair(leftLP)
	emitPair(leftRevLP)
	emitPair(leftPMI)
	emitPair(leftPMIZero)
	emitPair(rightLP)
	emitPair(rightRevLP)
	emitPair(rightPMI)
	emitPair(rightPMIZero)
	emitPair(bothLP)
	emitPair(bothPMI)
}

// mitFeaturesPlan: 欠損緩和・集約改善の 63 列 (+ st.vec != nil 時 7 列 = 70 列)。plan により不要ブロックをスキップ可能。
func mitFeaturesPlan(f *fctx, cands []Cand, cid []int, df []float64, N float64, d0 int, ctxAll, nearLeft []string, rctx [][]string, cv [][]float32, col func() []float64, skip func(int), plan *featPlan) {
	st := f.st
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

	// 1) mozc.cand_end / d_cand_end (2列)
	candEnd := make([]float64, K)
	for k, c := range cands {
		if c.next1 == "" {
			candEnd[k] = 1.0
		}
	}
	emitPair(candEnd)

	// 2)-5) cooc/lnear/right/rfar Shrunk PPMI (計 16列)
	if plan != nil && !plan.needMitPMI {
		skip(16)
	} else {
	// 2) cooc Shrunk PPMI (6列)
	A := len(ctxAll)
	coocMax, coocMean, coocDecay := make([]float64, K), make([]float64, K), make([]float64, K)
	if A == 0 {
		for k := 0; k < K; k++ {
			coocMax[k], coocMean[k], coocDecay[k] = math.NaN(), math.NaN(), math.NaN()
		}
	} else {
		for k := 0; k < K; k++ {
			mx, sm, dsm := 0.0, 0.0, 0.0
			for x, w := range ctxAll {
				s, _, _ := f.pairStats(cid[k], df[k], N, w)
				if s > mx {
					mx = s
				}
				sm += s
				dsm += s / math.Sqrt(float64(A-x))
			}
			coocMax[k] = mx
			coocMean[k] = sm / float64(A)
			coocDecay[k] = dsm
		}
	}
	emitPair(coocMax)
	emitPair(coocMean)
	emitPair(coocDecay)

	// 3) lnear Shrunk PPMI (2列)
	lnearMax := make([]float64, K)
	for k := 0; k < K; k++ {
		anyC := false
		mx := 0.0
		for _, w := range nearLeft {
			if !isContent(w) {
				continue
			}
			anyC = true
			s, _, _ := f.pairStats(cid[k], df[k], N, w)
			if s > mx {
				mx = s
			}
		}
		if anyC {
			lnearMax[k] = mx
		} else {
			lnearMax[k] = math.NaN()
		}
	}
	emitPair(lnearMax)

	// 4) right Shrunk PPMI (2列)
	rightMax := make([]float64, K)
	for k, c := range cands {
		anyC := false
		mx := 0.0
		for _, w := range []string{c.next1, c.next2} {
			if w == "" || !isContent(w) {
				continue
			}
			anyC = true
			s, _, _ := f.pairStats(cid[k], df[k], N, w)
			if s > mx {
				mx = s
			}
		}
		if anyC {
			rightMax[k] = mx
		} else {
			rightMax[k] = math.NaN()
		}
	}
	emitPair(rightMax)

	// 5) rfar Shrunk PPMI (6列)
	rfarMax, rfarMean, rfarDecay := make([]float64, K), make([]float64, K), make([]float64, K)
	for k := 0; k < K; k++ {
		ws := rctx[k]
		if len(ws) == 0 {
			rfarMax[k], rfarMean[k], rfarDecay[k] = math.NaN(), math.NaN(), math.NaN()
			continue
		}
		mx, sm, dsm := 0.0, 0.0, 0.0
		for x, w := range ws {
			s, _, _ := f.pairStats(cid[k], df[k], N, w)
			if s > mx {
				mx = s
			}
			sm += s
			dsm += s / math.Sqrt(float64(x+1))
		}
		rfarMax[k] = mx
		rfarMean[k] = sm / float64(len(ws))
		rfarDecay[k] = dsm
	}
	emitPair(rfarMax)
	emitPair(rfarMean)
	emitPair(rfarDecay)
	}

	// 6) ralt 欠損緩和 (11列) & 7) ngram 安全版 (10列) & 8) cngram EOS 補完 (4列) 共通コンテキスト
	ng := st.ng
	context := f.left
	for _, w := range f.prefix {
		context += w
	}
	if plan != nil && !plan.needMitNG {
		skip(21)
	} else {
	WN := ng.wordN
	chain := make([]int, 0, WN-1+len(f.leftWords)+len(f.prefix))
	for i := 0; i < WN-1; i++ {
		chain = append(chain, st.BOS)
	}
	for _, w := range f.leftWords {
		chain = append(chain, st.idOf(w))
	}
	for _, w := range f.prefix {
		chain = append(chain, st.idOf(w))
	}
	t := len(chain)

	raltSppmiMax, raltSppmiGain := make([]float64, K), make([]float64, K)
	raltClpMaxFull, raltClpGainZ := make([]float64, K), make([]float64, K)
	raltWlpMax, raltLpMaxEos, raltLpGainZ := make([]float64, K), make([]float64, K), make([]float64, K)

	lpcSArr, lpMeanS, lpn1Eos, lpChainEos, logTriN1Eos := make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K), make([]float64, K)

	for k, c := range cands {
		lpcSafe, _ := ng.wordLogpSafe(chain[t-WN+1:t], cid[k], f.ngOwn)
		lpcSArr[k] = lpcSafe

		if len(c.alts) == 0 {
			raltSppmiMax[k] = math.NaN()
			raltSppmiGain[k] = 0.0

			clp0 := ng.charLogp(context, []string{c.surf}, f.ngOwn)[0]
			if len(clp0) > 0 {
				raltClpMaxFull[k] = meanOf(clp0)
			} else {
				raltClpMaxFull[k] = floorLP
			}
			raltClpGainZ[k] = 0.0

			raltWlpMax[k] = lpcSafe
			seqE := append(slices.Clone(chain), cid[k])
			lpEos, _ := ng.wordLogpSafe(seqE[t+1-WN+1:t+1], st.EOS, f.ngOwn)
			raltLpMaxEos[k] = lpEos
			raltLpGainZ[k] = 0.0
		} else {
			hasAltContent := false
			aps := make([]float64, len(c.alts))
			texts := make([]string, 1, 1+len(c.alts))
			texts[0] = c.surf + c.next1 + c.next2
			wlps := make([]float64, 0, len(c.alts))
			lps := make([]float64, 0, len(c.alts))
			for idx, a := range c.alts {
				bestS := 0.0
				for _, w := range a {
					if w != "" && isContent(w) {
						hasAltContent = true
						s, _, _ := f.pairStats(cid[k], df[k], N, w)
						if s > bestS {
							bestS = s
						}
					}
				}
				aps[idx] = bestS
				texts = append(texts, c.surf+a[0]+a[1])

				n1 := st.idOf(a[0])
				n2c := -1
				if a[1] != "" {
					n2c = st.idOf(a[1])
				}
				seq := append(slices.Clone(chain), cid[k], n1, n2c)
				l1, _ := ng.wordLogpSafe(seq[t+1-WN+1:t+1], n1, f.ngOwn)
				if a[1] != "" {
					l2, _ := ng.wordLogpSafe(seq[t+2-WN+1:t+2], n2c, f.ngOwn)
					wlps = append(wlps, (lpcSafe+l1+l2)/3.0)
					lps = append(lps, (l1+l2)/2.0)
				} else {
					wlps = append(wlps, (lpcSafe+l1)/2.0)
					lps = append(lps, l1)
				}
			}
			if hasAltContent {
				raltSppmiMax[k] = nanMax(aps)
				raltSppmiGain[k] = raltSppmiMax[k] - aps[0]
			} else {
				raltSppmiMax[k] = math.NaN()
				raltSppmiGain[k] = 0.0
			}

			clp := ng.charLogp(context, texts, f.ngOwn)
			cms := make([]float64, 0, len(c.alts))
			for _, x := range clp[1:] {
				if len(x) > 0 {
					cms = append(cms, meanOf(x))
				} else {
					cms = append(cms, floorLP)
				}
			}
			raltClpMaxFull[k] = nanMax(cms)
			c0 := meanOf(clp[0])
			if len(clp[0]) > 0 && !math.IsNaN(c0) && !math.IsNaN(raltClpMaxFull[k]) {
				raltClpGainZ[k] = raltClpMaxFull[k] - c0
			} else {
				raltClpGainZ[k] = 0.0
			}

			raltWlpMax[k] = nanMax(wlps)
			raltLpMaxEos[k] = nanMax(lps)
			raltLpGainZ[k] = raltLpMaxEos[k] - lps[0]
		}

		// ngram safe & EOS completion
		if c.next1 != "" {
			n1 := st.idOf(c.next1)
			seq1 := append(slices.Clone(chain), cid[k])
			l1E, tri1E := ng.wordLogpSafe(seq1[t+1-WN+1:t+1], n1, f.ngOwn)
			lpn1Eos[k] = l1E
			logTriN1Eos[k] = math.Log1p(max(tri1E, 0))
			if c.next2 != "" {
				n2 := st.idOf(c.next2)
				seq2 := append(seq1, n1)
				lpn2, _ := ng.wordLogpSafe(seq2[t+2-WN+1:t+2], n2, f.ngOwn)
				lpMeanS[k] = (lpcSafe + l1E + lpn2) / 3.0
				lpChainEos[k] = lpMeanS[k]
			} else {
				seq2 := append(seq1, n1)
				lpEos2, _ := ng.wordLogpSafe(seq2[t+2-WN+1:t+2], st.EOS, f.ngOwn)
				lpMeanS[k] = (lpcSafe + l1E) / 2.0
				lpChainEos[k] = (lpcSafe + l1E + lpEos2) / 3.0
			}
		} else {
			seq1 := append(slices.Clone(chain), cid[k])
			l1E, tri1E := ng.wordLogpSafe(seq1[t+1-WN+1:t+1], st.EOS, f.ngOwn)
			lpn1Eos[k] = l1E
			logTriN1Eos[k] = math.Log1p(max(tri1E, 0))
			lpMeanS[k] = lpcSafe
			lpChainEos[k] = (lpcSafe + l1E) / 2.0
		}
	}

	emitPair(raltSppmiMax)
	emit(raltSppmiGain)
	emitPair(raltClpMaxFull)
	emit(raltClpGainZ)
	emitPair(raltWlpMax)
	emitPair(raltLpMaxEos)
	emit(raltLpGainZ)

	emitPair(lpcSArr)
	emitPair(lpMeanS)
	emitPair(lpn1Eos)
	emitPair(lpChainEos)
	emitPair(logTriN1Eos)
	}

	// 8) cngram EOS 補完 (4列)
	if plan != nil && !plan.needMitCNG {
		skip(4)
	} else {
	eosWins := make([]string, K)
	for k, c := range cands {
		if c.next1 == "" {
			eosWins[k] = c.surf + "\x03"
		} else {
			eosWins[k] = c.surf + c.next1 + c.next2
		}
	}
	eosClp := ng.charLogp(context, eosWins, f.ngOwn)
	nextFirstEos, nextMeanEos := make([]float64, K), make([]float64, K)
	for k, c := range cands {
		x := eosClp[k]
		sl := runeLen(c.surf)
		if len(x) > sl {
			nextFirstEos[k] = x[sl]
			nextMeanEos[k] = meanOf(x[sl:])
		} else {
			nextFirstEos[k] = floorLP
			nextMeanEos[k] = floorLP
		}
	}
	emitPair(nextFirstEos)
	emitPair(nextMeanEos)
	}

	// 9) lr PMI 欠損緩和・距離減衰・Floor PMI (14列)
	needLrDist := plan == nil || plan.needMitLRP || (st.vec != nil && plan.needMitW2V)
	var lrWords []string
	var lrW []float64
	M := 0
	if needLrDist {
	leftAll := append(slices.Clone(f.ctx), f.prefixCtx...)
	distMap := map[string]int{}
	lCnt := 0
	for i := len(leftAll) - 1; i >= 0; i-- {
		w := leftAll[i]
		if _, ok := distMap[w]; ok {
			continue
		}
		lCnt++
		distMap[w] = lCnt
		lrWords = append(lrWords, w)
		if lCnt == maxContext {
			break
		}
	}
	seenR := map[string]bool{}
	rCnt := 0
	for _, w := range cands[d0].rest {
		if !isContent(w) || seenR[w] {
			continue
		}
		seenR[w] = true
		rCnt++
		if oldD, ok := distMap[w]; ok {
			if rCnt < oldD {
				distMap[w] = rCnt
			}
			continue
		}
		distMap[w] = rCnt
		lrWords = append(lrWords, w)
		if rCnt == maxContext {
			break
		}
	}
	M = len(lrWords)
	lrW = make([]float64, M)
	for x, w := range lrWords {
		lrW[x] = 1.0 / math.Sqrt(float64(distMap[w]))
	}
	}

	if plan != nil && !plan.needMitLRP {
		skip(14)
	} else {
	spMax, spTop2, spPosSum := make([]float64, K), make([]float64, K), make([]float64, K)
	spMean, spDecay := make([]float64, K), make([]float64, K)
	fpmiMean, fpmiMin := make([]float64, K), make([]float64, K)
	if M == 0 {
		for k := 0; k < K; k++ {
			spMax[k], spTop2[k], spPosSum[k] = math.NaN(), math.NaN(), math.NaN()
			spMean[k], spDecay[k] = math.NaN(), math.NaN()
			fpmiMean[k], fpmiMin[k] = math.NaN(), math.NaN()
		}
	} else {
		for k := 0; k < K; k++ {
			top1, top2 := 0.0, 0.0
			posSum, dSum := 0.0, 0.0
			fpSum, fpCnt, fpMin := 0.0, 0, math.Inf(1)
			for x, w := range lrWords {
				s, fp, hasW := f.pairStats(cid[k], df[k], N, w)
				if s >= top1 {
					top2 = top1
					top1 = s
				} else if s > top2 {
					top2 = s
				}
				posSum += s
				dSum += lrW[x] * s
				if hasW {
					fpSum += fp
					fpCnt++
					if fp < fpMin {
						fpMin = fp
					}
				}
			}
			spMax[k] = top1
			spTop2[k] = top1 + top2
			spPosSum[k] = posSum
			spMean[k] = posSum / float64(M)
			spDecay[k] = dSum
			if fpCnt > 0 {
				fpmiMean[k] = fpSum / float64(fpCnt)
				fpmiMin[k] = fpMin
			} else {
				fpmiMean[k] = math.NaN()
				fpmiMin[k] = math.NaN()
			}
		}
	}
	emitPair(spMax)
	emitPair(spTop2)
	emitPair(spPosSum)
	emitPair(spMean)
	emitPair(spDecay)
	emitPair(fpmiMean)
	emitPair(fpmiMin)
	}

	// 10) cbnd BOS/EOS 込み Shrunk PPMI (6列)
	if plan != nil && !plan.needMitCB {
		skip(6)
	} else {
	charT := float64(ng.charTotal)
	cCount := func(codes ...uint64) float64 {
		return ng.charCount(codes, f.ngOwn)
	}
	charSppmi := func(c1, c2 uint64) float64 {
		n12 := cCount(c1, c2)
		n1 := cCount(c1)
		n2 := cCount(c2)
		if n12 > 0 && n1 > 0 && n2 > 0 && charT > 0 {
			p := math.Log(n12 * charT / (n1 * n2))
			if p > 0 {
				return (n12 / (n12 + 2.0)) * p
			}
		}
		return 0.0
	}
	leftFull := numClass(f.left + strings.Join(f.prefix, ""))
	prevLast := uint64(bosChar)
	if leftFull != "" {
		lr_, _ := utf8.DecodeLastRuneInString(leftFull)
		prevLast = uint64(lr_)
	}
	leftSppmi, rightSppmi, bothSppmi := make([]float64, K), make([]float64, K), make([]float64, K)
	for k, c := range cands {
		candNC := numClass(c.surf)
		if candNC == "" {
			leftSppmi[k], rightSppmi[k], bothSppmi[k] = math.NaN(), math.NaN(), math.NaN()
			continue
		}
		cf, _ := utf8.DecodeRuneInString(candNC)
		cl, _ := utf8.DecodeLastRuneInString(candNC)
		leftSppmi[k] = charSppmi(prevLast, uint64(cf))

		nxtRaw := c.next1
		if c.len == cands[d0].len {
			nxtRaw = cands[d0].next1
		}
		if nxtRaw == "" {
			rightSppmi[k] = charSppmi(uint64(cl), eosChar)
		} else {
			nxtNC := numClass(nxtRaw)
			if nxtNC == "" {
				rightSppmi[k] = math.NaN()
			} else {
				nf, _ := utf8.DecodeRuneInString(nxtNC)
				rightSppmi[k] = charSppmi(uint64(cl), uint64(nf))
			}
		}
		bothSppmi[k] = leftSppmi[k] + rightSppmi[k]
	}
	emitPair(leftSppmi)
	emitPair(rightSppmi)
	emitPair(bothSppmi)
	}

	// st.vec != nil 時追加 7 列
	if v := st.vec; v != nil {
		if plan != nil && !plan.needMitW2V {
			skip(7)
			return
		}
		// 11) ralt.cos_gain_z (1列)
		cosGainZ := make([]float64, K)
		for k, c := range cands {
			if cv[k] == nil {
				cosGainZ[k] = math.NaN()
				continue
			}
			if len(c.alts) <= 1 {
				cosGainZ[k] = 0.0
				continue
			}
			acos := make([]float64, len(c.alts))
			for idx, a := range c.alts {
				var av [][]float32
				for _, w := range a {
					if w != "" {
						if r := v.get(w); r != nil {
							av = append(av, r)
						}
					}
				}
				if len(av) > 0 {
					acos[idx] = float64(dot32(cv[k], meanUnit32(av, v.dim)))
				} else {
					acos[idx] = math.NaN()
				}
			}
			mx := nanMax(acos)
			if math.IsNaN(mx) {
				cosGainZ[k] = 0.0
			} else if !math.IsNaN(acos[0]) {
				cosGainZ[k] = mx - acos[0]
			} else {
				cosGainZ[k] = max(0.0, mx)
			}
		}
		emit(cosGainZ)

		// 12) lr Cosine 平均・減衰平均・近傍統合 (6列)
		var lrVecs [][]float32
		var lrVecW []float32
		for x, w := range lrWords {
			if r := v.get(w); r != nil {
				lrVecs = append(lrVecs, r)
				lrVecW = append(lrVecW, float32(lrW[x]))
			}
		}
		mMean := meanUnit32(lrVecs, v.dim)
		var mDecay []float32
		if len(lrVecs) > 0 {
			mDecay = make([]float32, v.dim)
			for idx, r := range lrVecs {
				wt := lrVecW[idx]
				for i, x := range r {
					mDecay[i] += wt * x
				}
			}
			d := max(float32(math.Sqrt(float64(sumSq32(mDecay)))), float32(1e-8))
			for i := range mDecay {
				mDecay[i] /= d
			}
		}
		lrCosMean, lrCosDecay, lrCosNear := make([]float64, K), make([]float64, K), make([]float64, K)
		for k, c := range cands {
			if cv[k] != nil && mMean != nil {
				lrCosMean[k] = float64(dot32(cv[k], mMean))
				lrCosDecay[k] = float64(dot32(cv[k], mDecay))
			} else {
				lrCosMean[k] = math.NaN()
				lrCosDecay[k] = math.NaN()
			}
			var nearVecs [][]float32
			for _, w := range nearLeft {
				if r := v.get(w); r != nil {
					nearVecs = append(nearVecs, r)
				}
			}
			for _, w := range []string{c.next1, c.next2} {
				if w != "" {
					if r := v.get(w); r != nil {
						nearVecs = append(nearVecs, r)
					}
				}
			}
			if cv[k] != nil && len(nearVecs) > 0 {
				lrCosNear[k] = float64(dot32(cv[k], meanUnit32(nearVecs, v.dim)))
			} else {
				lrCosNear[k] = math.NaN()
			}
		}
		emitPair(lrCosMean)
		emitPair(lrCosDecay)
		emitPair(lrCosNear)
	}
}
