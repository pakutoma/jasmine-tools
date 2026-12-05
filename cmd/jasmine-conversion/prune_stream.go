package main

// prune_stream.go: Step 4 枝刈りパイプライン (R2/R3/B1/B2/B5) の高速シーケンシャル実装。
// - prune-sample: train 限定参照ログ (exp_fw2_hits_yomi4b) と全テーブルのシーケンシャル走査で
//                 メタ GBDT 学習用データセット (正例全件 + 層別負例サンプリング) を出力する。
// - prune-apply:  3 手法 (meta / info / count) のいずれかで全エントリを並列シーケンシャル採点し、
//                 4096 ビン対数ヒストグラムで s_e / b_e 最適しきい値を 1GB / 5GB / 10GB 同時に解き、
//                 Prefix Closure 強制 + wordgram / char ハッシュ同期付きで 3 予算を同時書き出しする。

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
	"unsafe"
)

type wordPruneMeta struct {
	V          int
	N          int64
	nF64       float64
	tokens     float64
	charTotal  float64
	words      []string
	wordID     map[string]int32
	uni        []int64
	df         []int64
	isContent  []bool
	runeLen    []float32
	scriptFlag []uint8
	homophones []float32
	minCost    []float32
	nReadings  []float32
	// 事前計算キャッシュ (100億エントリ推論ループでの math.Log/Log1p 削減・100% 厳密同値)
	uniF64    []float64
	dfF64     []float64
	log1pUni  []float32
	log1pDf   []float32
	log1pDf1  []float32
	log1pHomo []float32
	boUni     []float64
	contF32   []float32
}

func (m *wordPruneMeta) initPrecomp() {
	n := len(m.uni)
	m.nF64 = float64(m.N)
	m.uniF64 = make([]float64, n)
	m.dfF64 = make([]float64, n)
	m.log1pUni = make([]float32, n)
	m.log1pDf = make([]float32, n)
	m.log1pDf1 = make([]float32, n)
	m.log1pHomo = make([]float32, n)
	m.boUni = make([]float64, n)
	m.contF32 = make([]float32, n)
	for i := 0; i < n; i++ {
		u1 := float64(max(m.uni[i], 1))
		d1 := float64(max(m.df[i], 1))
		m.uniF64[i] = u1
		m.dfF64[i] = d1
		m.log1pUni[i] = float32(math.Log1p(float64(m.uni[i])))
		m.log1pDf[i] = float32(math.Log1p(float64(m.df[i])))
		m.log1pDf1[i] = float32(math.Log1p(d1))
		m.log1pHomo[i] = float32(math.Log1p(float64(m.homophones[i])))
		m.boUni[i] = backoff + math.Log(u1/m.tokens)
		if m.isContent[i] {
			m.contF32[i] = 1
		}
	}
}

func wordScriptFlags(w string) uint8 {
	var fl uint8
	for _, r := range w {
		switch {
		case r >= '一' && r <= '鿿':
			fl |= 1
		case r >= '぀' && r <= 'ゟ':
			fl |= 2
		case r >= '゠' && r <= 'ヿ':
			fl |= 4
		case r >= '0' && r <= '9' || r >= '０' && r <= '９':
			fl |= 8
		case (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z'):
			fl |= 16
		}
	}
	return fl
}

func runeScriptClass(r rune) float32 {
	switch {
	case r == bosChar || r == eosChar:
		return 0
	case r >= '一' && r <= '鿿':
		return 1
	case r >= '぀' && r <= 'ゟ':
		return 2
	case r >= '゠' && r <= 'ヿ':
		return 3
	case r >= '0' && r <= '9' || r >= '０' && r <= '９':
		return 4
	case (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z'):
		return 5
	default:
		return 6
	}
}

func loadWordPruneMeta(cDir, revDictPath string) *wordPruneMeta {
	t0 := time.Now()
	sDir := filepath.Join(cDir, "stats")
	tDir := filepath.Join(cDir, "tables")
	words := loadVocabFrom(filepath.Join(sDir, "unigram.tsv"))
	V := len(words)
	uni := asSlice[int64](readNpy(filepath.Join(tDir, "uni.npy")), "<i8")
	df := asSlice[int64](readNpy(filepath.Join(tDir, "df.npy")), "<i8")
	cb := asSlice[bool](readNpy(filepath.Join(tDir, "content.npy")), "|b1")
	isCont := append(append([]bool{}, cb...), false, false)
	N := summaryInt(filepath.Join(tDir, "summary.txt"), "sentences")

	var tokens float64
	for _, u := range uni[:V] {
		tokens += float64(u)
	}
	tokens += float64(N)

	charTotal := 1.0
	if b, err := os.ReadFile(filepath.Join(tDir, "char_total.txt")); err == nil {
		v, err := strconv.ParseFloat(strings.TrimSpace(string(b)), 64)
		check(err)
		charTotal = v
	}

	wid := make(map[string]int32, V)
	rlen := make([]float32, V+2)
	sflg := make([]uint8, V+2)
	for i, w := range words {
		wid[w] = int32(i)
		rlen[i] = float32(utf8.RuneCountInString(w))
		sflg[i] = wordScriptFlags(w)
	}
	// BOS, EOS 用の配列拡張
	uniExt := make([]int64, V+2)
	copy(uniExt, uni)
	uniExt[V] = N
	uniExt[V+1] = N
	dfExt := make([]int64, V+2)
	copy(dfExt, df)
	dfExt[V] = N
	dfExt[V+1] = N

	homo := make([]float32, V+2)
	minC := make([]float32, V+2)
	nRead := make([]float32, V+2)
	for i := range minC {
		minC[i] = 15000.0
	}

	if revDictPath != "" && fileExists(revDictPath) {
		rd := loadRevDictBin(revDictPath)
		yomiSet := make(map[string]map[string]struct{}, 500_000)
		for _, e := range rd.entries {
			s := yomiSet[e.yomi]
			if s == nil {
				s = make(map[string]struct{}, 2)
				yomiSet[e.yomi] = s
			}
			s[numClass(e.surf)] = struct{}{}
		}
		wordYomis := make(map[int32]map[string]struct{}, V/2)
		for _, e := range rd.entries {
			ns := numClass(e.surf)
			id, ok := wid[ns]
			if !ok {
				continue
			}
			hc := float32(len(yomiSet[e.yomi]))
			if hc > homo[id] {
				homo[id] = hc
			}
			if float32(e.cost) < minC[id] {
				minC[id] = float32(e.cost)
			}
			ys := wordYomis[id]
			if ys == nil {
				ys = make(map[string]struct{}, 2)
				wordYomis[id] = ys
			}
			ys[e.yomi] = struct{}{}
		}
		for id, ys := range wordYomis {
			nRead[id] = float32(len(ys))
		}
		fmt.Printf("[prune:meta] loaded rev_dict (%d entries) V=%d in %.1fs\n", len(rd.entries), V, time.Since(t0).Seconds())
	}

	m := &wordPruneMeta{
		V: V, N: N, tokens: tokens, charTotal: charTotal,
		words: words, wordID: wid, uni: uniExt, df: dfExt, isContent: isCont,
		runeLen: rlen, scriptFlag: sflg, homophones: homo, minCost: minC, nReadings: nRead,
	}
	m.initPrecomp()
	return m
}

// ---------------------------------------------------------------- 汎用特徴量抽出 (prune-sample / prune-apply 共通)

const (
	nFeatBigram  = 16
	nFeatTrigram = 15
	nFeatPair    = 14
	nFeatChar    = 12
	nFeatW2V     = 12
)

var (
	bigramFeatNames  = []string{"log_c", "log_ua", "log_ub", "log_dfa", "log_dfb", "cont_a", "cont_b", "is_bos", "is_eos", "len_a", "len_b", "log_homo_a", "log_homo_b", "log_p_bi", "bo_div", "pmi_bi"}
	trigramFeatNames = []string{"log_c", "log_cab", "log_ua", "log_ub", "log_uw", "cont_a", "cont_b", "cont_w", "is_bos", "is_eos", "log_homo_b", "log_homo_w", "log_p_tri", "bo_div_tri", "ratio_c_cab"}
	pairFeatNames    = []string{"log_c", "log_dfa", "log_dfb", "log_ua", "log_ub", "pmi", "sppmi", "c_abs_pmi", "log_homo_a", "log_homo_b", "len_a", "len_b", "cost_a", "cost_b"}
	charFeatNames    = []string{"order", "log_c", "log_cp", "log_c1", "has_bos", "has_eos", "cls_first", "cls_last", "cls_prev", "same_script", "log_p", "bo_div_char"}
	w2vFeatNames     = []string{"log_u", "log_df", "is_cont", "rlen", "sflag", "log_homo", "min_cost", "log_nread", "norm_in", "norm_out", "cos_io", "dot_io"}
)

func fillBigramFeat(m *wordPruneMeta, a, b int, c int64, dst []float32) float64 {
	fc := float64(c)
	ua := m.uniF64[a]
	ub := m.uniF64[b]
	num := min(fc, ua)
	logP := math.Log(num / ua)
	bo := m.boUni[b]
	boDiv := fc * math.Abs(logP-bo)
	pmi := math.Log(fc * m.tokens / (ua * ub))

	dst[0] = float32(math.Log1p(fc))
	dst[1] = m.log1pUni[a]
	dst[2] = m.log1pUni[b]
	dst[3] = m.log1pDf[a]
	dst[4] = m.log1pDf[b]
	dst[5] = m.contF32[a]
	dst[6] = m.contF32[b]
	if a == m.V {
		dst[7] = 1
	} else {
		dst[7] = 0
	}
	if b == m.V+1 {
		dst[8] = 1
	} else {
		dst[8] = 0
	}
	dst[9] = m.runeLen[a]
	dst[10] = m.runeLen[b]
	dst[11] = m.log1pHomo[a]
	dst[12] = m.log1pHomo[b]
	dst[13] = float32(logP)
	dst[14] = float32(math.Log1p(boDiv))
	dst[15] = float32(pmi)
	return max(boDiv, 1e-6)
}

// fillTrigramParent: 同一親 (a, b, cab) を持つ全子 trigram で共通の特徴量を 1 回だけ設定する。
func fillTrigramParent(m *wordPruneMeta, a, b int, cab int64, dst []float32) (baseCab int64, baseFcab float64, baseLogCab float32) {
	baseCab = max(cab, 1)
	baseFcab = float64(baseCab)
	baseLogCab = float32(math.Log1p(baseFcab))
	dst[1] = baseLogCab
	dst[2] = m.log1pUni[a]
	dst[3] = m.log1pUni[b]
	dst[5] = m.contF32[a]
	dst[6] = m.contF32[b]
	if a == m.V {
		dst[8] = 1
	} else {
		dst[8] = 0
	}
	dst[10] = m.log1pHomo[b]
	return
}

// fillTrigramChild: fillTrigramParent の後に各子 (w, c) 固有の特徴量のみを更新する (fillTrigramFeat と 100% 厳密同値)。
func fillTrigramChild(m *wordPruneMeta, w int, c, baseCab int64, baseFcab float64, baseLogCab float32, dst []float32) float64 {
	fc := float64(c)
	fcab := baseFcab
	if c > baseCab {
		fcab = fc
		dst[1] = float32(math.Log1p(fcab))
	} else {
		dst[1] = baseLogCab
	}
	logP := math.Log(min(fc, fcab) / fcab)
	bo := m.boUni[w]
	boDiv := fc * math.Abs(logP-bo)

	dst[0] = float32(math.Log1p(fc))
	dst[4] = m.log1pUni[w]
	dst[7] = m.contF32[w]
	if w == m.V+1 {
		dst[9] = 1
	} else {
		dst[9] = 0
	}
	dst[11] = m.log1pHomo[w]
	dst[12] = float32(logP)
	dst[13] = float32(math.Log1p(boDiv))
	dst[14] = float32(fc / fcab)
	return max(boDiv, 1e-6)
}

func fillTrigramFeat(m *wordPruneMeta, a, b, w int, c, cab int64, dst []float32) float64 {
	bc, bfc, blc := fillTrigramParent(m, a, b, cab, dst)
	return fillTrigramChild(m, w, c, bc, bfc, blc, dst)
}

func fillPairFeat(m *wordPruneMeta, a, b int, c int64, dst []float32) float64 {
	fc := float64(c)
	dfa := m.dfF64[a]
	dfb := m.dfF64[b]
	pmi := math.Log(fc * m.nF64 / (dfa * dfb))
	sppmi := 0.0
	if pmi > 0 {
		sppmi = (fc / (fc + 2.0)) * pmi
	}
	cAbsPmi := fc * math.Abs(pmi)

	dst[0] = float32(math.Log1p(fc))
	dst[1] = m.log1pDf1[a]
	dst[2] = m.log1pDf1[b]
	dst[3] = m.log1pUni[a]
	dst[4] = m.log1pUni[b]
	dst[5] = float32(pmi)
	dst[6] = float32(sppmi)
	dst[7] = float32(math.Log1p(cAbsPmi))
	dst[8] = m.log1pHomo[a]
	dst[9] = m.log1pHomo[b]
	dst[10] = m.runeLen[a]
	dst[11] = m.runeLen[b]
	dst[12] = m.minCost[a]
	dst[13] = m.minCost[b]
	return max(cAbsPmi, 1e-6)
}

func fillCharFeat(order int, ids [4]uint16, runes []rune, c, cParent, c1Last int64, charTotal float64, dst []float32) float64 {
	fc := float64(c)
	fcp := float64(max(cParent, max(c, 1)))
	fc1 := float64(max(c1Last, 1))
	logP := math.Log(min(fc, fcp) / fcp)
	bo := backoff + math.Log(fc1/charTotal)
	boDiv := fc * math.Abs(logP-bo)

	rFirst := runes[ids[0]]
	rPrev := runes[ids[order-2]]
	rLast := runes[ids[order-1]]
	cFirst := runeScriptClass(rFirst)
	cPrev := runeScriptClass(rPrev)
	cLast := runeScriptClass(rLast)

	dst[0] = float32(order)
	dst[1] = float32(math.Log1p(fc))
	dst[2] = float32(math.Log1p(fcp))
	dst[3] = float32(math.Log1p(fc1))
	if rFirst == bosChar {
		dst[4] = 1
	} else {
		dst[4] = 0
	}
	if rLast == eosChar {
		dst[5] = 1
	} else {
		dst[5] = 0
	}
	dst[6] = cFirst
	dst[7] = cLast
	dst[8] = cPrev
	if cPrev == cLast {
		dst[9] = 1
	} else {
		dst[9] = 0
	}
	dst[10] = float32(logP)
	dst[11] = float32(math.Log1p(boDiv))
	return max(boDiv, 1e-6)
}

func fillW2VFeat(m *wordPruneMeta, wi int, vInRow, vOutRow []float32, dst []float32) float64 {
	nIn := float32(math.Sqrt(float64(sumSq32(vInRow))))
	var nOut, cosIO, dotIO float32
	if vOutRow != nil {
		nOut = float32(math.Sqrt(float64(sumSq32(vOutRow))))
		dotIO = dot32(vInRow, vOutRow)
		if nIn > 0 && nOut > 0 {
			cosIO = dotIO / (nIn * nOut)
		}
	}
	dst[0] = float32(math.Log1p(float64(m.uni[wi])))
	dst[1] = float32(math.Log1p(float64(m.df[wi])))
	if m.isContent[wi] {
		dst[2] = 1
	} else {
		dst[2] = 0
	}
	dst[3] = m.runeLen[wi]
	dst[4] = float32(m.scriptFlag[wi])
	dst[5] = float32(math.Log1p(float64(m.homophones[wi])))
	dst[6] = m.minCost[wi]
	dst[7] = float32(math.Log1p(float64(m.nReadings[wi])))
	dst[8] = nIn
	dst[9] = nOut
	dst[10] = cosIO
	dst[11] = dotIO
	return max(float64(m.uni[wi]), 1.0)
}

func hashSampleKeep(k uint64, denom uint64) bool {
	if denom <= 1 {
		return true
	}
	h := mix64(k ^ 0xA0761D6478BD642F)
	return (h % denom) == 0
}

// 層別負例サンプリングの間引き率: 高頻度帯ほど密に残してメタ GBDT の境界精度を高める
func negSampleDenom(c int64, totalEntries int64) uint64 {
	base := uint64(max(totalEntries/250_000, 1))
	switch {
	case c >= 10000:
		return max(base/20, 1)
	case c >= 1000:
		return max(base/10, 1)
	case c >= 100:
		return max(base/4, 1)
	case c >= 20:
		return max(base/2, 1)
	default:
		return base
	}
}

type hitTable struct {
	keys []uint64
	tr   []int64
	va   []int64
}

func loadHitTable(dir, name string) *hitTable {
	kp := filepath.Join(dir, name+"_keys.npy")
	if !fileExists(kp) {
		return &hitTable{}
	}
	return &hitTable{
		keys: asSlice[uint64](readNpy(kp), "<u8"),
		tr:   asSlice[int64](readNpy(filepath.Join(dir, name+"_wtrain.npy")), "<i8"),
		va:   asSlice[int64](readNpy(filepath.Join(dir, name+"_wval.npy")), "<i8"),
	}
}

func (ht *hitTable) get(k uint64) (int64, int64) {
	if len(ht.keys) == 0 {
		return 0, 0
	}
	lo, hi := 0, len(ht.keys)
	for lo < hi {
		m := int(uint(lo+hi) >> 1)
		if ht.keys[m] < k {
			lo = m + 1
		} else {
			hi = m
		}
	}
	if lo < len(ht.keys) && ht.keys[lo] == k {
		return ht.tr[lo], ht.va[lo]
	}
	return 0, 0
}

func writeMetaDatasetNpz(path string, names []string, X []float32, yTr, yVa, sw []float32) {
	nRows := len(yTr)
	nCols := len(names)
	ndescr, nb := unicodeArray(names)
	writeNpz(path, []npzEntry{
		{"X", "<f4", []int{nRows, nCols}, toBytes(X)},
		{"y_train", "<f4", []int{nRows}, toBytes(yTr)},
		{"y_val", "<f4", []int{nRows}, toBytes(yVa)},
		{"weight", "<f4", []int{nRows}, toBytes(sw)},
		{"names", ndescr, []int{nCols}, nb},
	})
}

// ---------------------------------------------------------------- cmdPruneSample

func cmdPruneSample(args []string) {
	fs := flag.NewFlagSet("prune-sample", flag.ExitOnError)
	cDir := fs.String("corpus", corpusDir(), "対象コーパスフォルダ")
	charRevDir := fs.String("char-rev-dir", "", "char_rev_{keys,counts}.npy フォルダ")
	cwnIDDir := fs.String("cwn-id-dir", "", "21-bit 語 ID cwn フォルダ")
	revDict := fs.String("rev-dict", "", "rev_dict.bin パス")
	hitsDir := fs.String("hits", "", "Step 1 の train 参照ログフォルダ")
	outDir := fs.String("out", "", "メタ GBDT 学習用 npz 出力フォルダ")
	surviving := fs.String("surviving", "chr,wng,cwn,w2v_in", "生存テーブル (カンマ区切り)")
	check(fs.Parse(args))
	requireFlag(fs, "char-rev-dir", *charRevDir)
	requireFlag(fs, "cwn-id-dir", *cwnIDDir)
	requireFlag(fs, "rev-dict", *revDict)
	requireFlag(fs, "hits", *hitsDir)
	requireFlag(fs, "out", *outDir)

	t0 := time.Now()
	check(os.MkdirAll(*outDir, 0o755))
	surv := map[string]bool{}
	for _, s := range strings.Split(*surviving, ",") {
		surv[strings.TrimSpace(s)] = true
	}

	meta := loadWordPruneMeta(*cDir, *revDict)
	tDir := filepath.Join(*cDir, "tables")
	sDir := filepath.Join(*cDir, "stats")

	// 1) W2V
	if surv["w2v_in"] || surv["w2v_out"] {
		w2vTr := map[string]int64{}
		w2vVa := map[string]int64{}
		if f, err := os.Open(filepath.Join(*hitsDir, "w2v_hits.tsv")); err == nil {
			sc := bufio.NewScanner(f)
			for sc.Scan() {
				ps := strings.Split(sc.Text(), "\t")
				if len(ps) >= 3 {
					t, _ := strconv.ParseInt(ps[1], 10, 64)
					v, _ := strconv.ParseInt(ps[2], 10, 64)
					w2vTr[ps[0]] = t
					w2vVa[ps[0]] = v
				}
			}
			f.Close()
		}
		vIn, vecWords := loadVectorsOpt(filepath.Join(sDir, "vectors.tsv"), 0, nil, nil)
		var vOut *Vectors
		if fileExists(filepath.Join(sDir, "vectors_out.tsv")) {
			vOut, _ = loadVectorsOpt(filepath.Join(sDir, "vectors_out.tsv"), len(vecWords), vIn.index, vecWords)
		}
		nW := len(vecWords)
		X := make([]float32, 0, nW*nFeatW2V)
		yTr := make([]float32, 0, nW)
		yVa := make([]float32, 0, nW)
		sw := make([]float32, 0, nW)
		var feat [nFeatW2V]float32
		dim := vIn.dim
		for r, w := range vecWords {
			wi, ok := meta.wordID[w]
			if !ok {
				continue
			}
			inRow := vIn.mat[r*dim : (r+1)*dim]
			var outRow []float32
			if vOut != nil {
				outRow = vOut.mat[r*dim : (r+1)*dim]
			}
			fillW2VFeat(meta, int(wi), inRow, outRow, feat[:])
			X = append(X, feat[:]...)
			yTr = append(yTr, float32(math.Log1p(float64(w2vTr[w]))))
			yVa = append(yVa, float32(math.Log1p(float64(w2vVa[w]))))
			sw = append(sw, 1.0)
		}
		writeMetaDatasetNpz(filepath.Join(*outDir, "meta_ds_w2v.npz"), w2vFeatNames, X, yTr, yVa, sw)
		fmt.Printf("[prune-sample] w2v rows=%d %.1fs\n", len(yTr), time.Since(t0).Seconds())
		vIn, vOut = nil, nil
		runtime.GC()
	}

	// 2) wng: bigram + trigram (同期シーケンシャル走査で c_ab を O(1) 参照)
	if surv["wng"] {
		htBi := loadHitTable(*hitsDir, "bi")
		htWd := loadHitTable(*hitsDir, "word")

		bkf, bkh := openNpyStream(filepath.Join(tDir, "bigram_keys.npy"))
		bcf, _ := openNpyStream(filepath.Join(tDir, "bigram_counts.npy"))
		tkf, tkh := openNpyStream(filepath.Join(tDir, "trigram_keys.npy"))
		tcf, _ := openNpyStream(filepath.Join(tDir, "trigram_counts.npy"))

		// Bigram は ~361M 件: ストリーミング読みしながら trigram とマージ
		biR := newU64I64Stream(bkf, bcf, bkh.n)
		triR := newU64I64Stream(tkf, tcf, tkh.n)

		var biX, biYTr, biYVa, biSW []float32
		var triX, triYTr, triYVa, triSW []float32
		var bf [nFeatBigram]float32
		var tf [nFeatTrigram]float32

		for biR.ok || triR.ok {
			if biR.ok && (!triR.ok || biR.k <= (triR.k>>shift)) {
				k := biR.k
				c := biR.c
				a := int(k >> shift)
				b := int(k & idMask)
				tr1, va1 := htBi.get(k)
				tr2, va2 := htWd.get(wordHash2(a, b))
				htr, hva := tr1+tr2, va1+va2
				if htr > 0 || hva > 0 {
					fillBigramFeat(meta, a, b, c, bf[:])
					biX = append(biX, bf[:]...)
					biYTr = append(biYTr, float32(math.Log1p(float64(htr))))
					biYVa = append(biYVa, float32(math.Log1p(float64(hva))))
					biSW = append(biSW, 1.0)
				} else {
					den := negSampleDenom(c, bkh.n)
					if hashSampleKeep(k, den) {
						fillBigramFeat(meta, a, b, c, bf[:])
						biX = append(biX, bf[:]...)
						biYTr = append(biYTr, 0)
						biYVa = append(biYVa, 0)
						biSW = append(biSW, float32(den))
					}
				}
				// この bigram (a,b) に属する trigram をすべて処理
				for triR.ok && (triR.k>>shift) == k {
					tk := triR.k
					tc := triR.c
					w := int(tk & idMask)
					ttr, tva := htWd.get(wordHash3(a, b, w))
					if ttr > 0 || tva > 0 {
						fillTrigramFeat(meta, a, b, w, tc, c, tf[:])
						triX = append(triX, tf[:]...)
						triYTr = append(triYTr, float32(math.Log1p(float64(ttr))))
						triYVa = append(triYVa, float32(math.Log1p(float64(tva))))
						triSW = append(triSW, 1.0)
					} else {
						den := negSampleDenom(tc, tkh.n)
						if hashSampleKeep(tk, den) {
							fillTrigramFeat(meta, a, b, w, tc, c, tf[:])
							triX = append(triX, tf[:]...)
							triYTr = append(triYTr, 0)
							triYVa = append(triYVa, 0)
							triSW = append(triSW, float32(den))
						}
					}
					triR.next()
				}
				biR.next()
			} else {
				// (BOS, BOS, w) 等 bigram テーブルにないプレフィックス (cab = N)
				tk := triR.k
				tc := triR.c
				a := int(tk >> (2 * shift))
				b := int((tk >> shift) & idMask)
				w := int(tk & idMask)
				cab := int64(0)
				if a == meta.V && b == meta.V {
					cab = meta.N
				}
				ttr, tva := htWd.get(wordHash3(a, b, w))
				if ttr > 0 || tva > 0 {
					fillTrigramFeat(meta, a, b, w, tc, cab, tf[:])
					triX = append(triX, tf[:]...)
					triYTr = append(triYTr, float32(math.Log1p(float64(ttr))))
					triYVa = append(triYVa, float32(math.Log1p(float64(tva))))
					triSW = append(triSW, 1.0)
				} else {
					den := negSampleDenom(tc, tkh.n)
					if hashSampleKeep(tk, den) {
						fillTrigramFeat(meta, a, b, w, tc, cab, tf[:])
						triX = append(triX, tf[:]...)
						triYTr = append(triYTr, 0)
						triYVa = append(triYVa, 0)
						triSW = append(triSW, float32(den))
					}
				}
				triR.next()
			}
		}
		bkf.Close()
		bcf.Close()
		tkf.Close()
		tcf.Close()
		writeMetaDatasetNpz(filepath.Join(*outDir, "meta_ds_bigram.npz"), bigramFeatNames, biX, biYTr, biYVa, biSW)
		writeMetaDatasetNpz(filepath.Join(*outDir, "meta_ds_trigram.npz"), trigramFeatNames, triX, triYTr, triYVa, triSW)
		fmt.Printf("[prune-sample] bigram=%d trigram=%d %.1fs\n", len(biYTr), len(triYTr), time.Since(t0).Seconds())
		biX, biYTr, biYVa, biSW, triX, triYTr, triYVa, triSW = nil, nil, nil, nil, nil, nil, nil, nil
		runtime.GC()
	}

	// 3) pair
	if surv["pmi"] {
		htPair := loadHitTable(*hitsDir, "pair")
		pkf, pkh := openNpyStream(filepath.Join(tDir, "pair_keys.npy"))
		pcf, _ := openNpyStream(filepath.Join(tDir, "pair_counts.npy"))
		pr := newU64I64Stream(pkf, pcf, pkh.n)

		var pX, pYTr, pYVa, pSW []float32
		var pf [nFeatPair]float32
		for pr.ok {
			k, c := pr.k, pr.c
			a, b := int(k>>shift), int(k&idMask)
			tr, va := htPair.get(k)
			if tr > 0 || va > 0 {
				fillPairFeat(meta, a, b, c, pf[:])
				pX = append(pX, pf[:]...)
				pYTr = append(pYTr, float32(math.Log1p(float64(tr))))
				pYVa = append(pYVa, float32(math.Log1p(float64(va))))
				pSW = append(pSW, 1.0)
			} else {
				den := negSampleDenom(c, pkh.n)
				if hashSampleKeep(k, den) {
					fillPairFeat(meta, a, b, c, pf[:])
					pX = append(pX, pf[:]...)
					pYTr = append(pYTr, 0)
					pYVa = append(pYVa, 0)
					pSW = append(pSW, float32(den))
				}
			}
			pr.next()
		}
		pkf.Close()
		pcf.Close()
		writeMetaDatasetNpz(filepath.Join(*outDir, "meta_ds_pair.npz"), pairFeatNames, pX, pYTr, pYVa, pSW)
		fmt.Printf("[prune-sample] pair=%d %.1fs\n", len(pYTr), time.Since(t0).Seconds())
		pX, pYTr, pYVa, pSW = nil, nil, nil, nil
		runtime.GC()
	}

	// 4) char (char_rev_keys.npy 辞書順ツリー 1 パス走査)
	if surv["chr"] {
		htCh := loadHitTable(*hitsDir, "char")
		cm := loadCharIDMapper(filepath.Join(tDir, "chars_map.bin"))
		allRunes := cm.snapshotRunes()
		// まず 1-gram の c1 カウントを収集 (char_rev は 1 パスなので親スタック + 1-gram 用事前マップが必要 → char_keys から 43,947 文字分だけ 1ms で引く!)
		ckFull := asSlice[uint64](mmapNpy(filepath.Join(tDir, "char_keys.npy")), "<u8")
		ccFull := readCountsI64(filepath.Join(tDir, "char_counts.npy"))
		c1Cnt := make([]int64, len(allRunes))
		for id, r := range allRunes {
			if id == 0 {
				continue
			}
			c1Cnt[id] = lookup(ckFull, ccFull, charHash([]uint64{uint64(r)}))
		}
		ckFull, ccFull = nil, nil

		rkf, rkh := openNpyStream(filepath.Join(*charRevDir, "char_rev_keys.npy"))
		rcf, _ := openNpyStream(filepath.Join(*charRevDir, "char_rev_counts.npy"))
		cr := newU64I64Stream(rkf, rcf, rkh.n)

		var cX, cYTr, cYVa, cSW []float32
		var cf [nFeatChar]float32
		var parentCnt [5]int64 // stack by order
		var codesBuf [4]uint64

		for cr.ok {
			k, c := cr.k, cr.c
			ord := charRevOrder(k)
			parentCnt[ord] = c
			if ord >= 2 {
				var ids [4]uint16
				for i := 0; i < ord; i++ {
					ids[i] = uint16((k >> uint(48-16*i)) & 0xFFFF)
					codesBuf[i] = uint64(allRunes[ids[i]])
				}
				h := charHash(codesBuf[:ord])
				tr, va := htCh.get(h)
				cp := parentCnt[ord-1]
				c1L := c1Cnt[ids[ord-1]]
				if tr > 0 || va > 0 {
					fillCharFeat(ord, ids, allRunes, c, cp, c1L, meta.charTotal, cf[:])
					cX = append(cX, cf[:]...)
					cYTr = append(cYTr, float32(math.Log1p(float64(tr))))
					cYVa = append(cYVa, float32(math.Log1p(float64(va))))
					cSW = append(cSW, 1.0)
				} else {
					den := negSampleDenom(c, rkh.n)
					if hashSampleKeep(k, den) {
						fillCharFeat(ord, ids, allRunes, c, cp, c1L, meta.charTotal, cf[:])
						cX = append(cX, cf[:]...)
						cYTr = append(cYTr, 0)
						cYVa = append(cYVa, 0)
						cSW = append(cSW, float32(den))
					}
				}
			}
			cr.next()
		}
		rkf.Close()
		rcf.Close()
		writeMetaDatasetNpz(filepath.Join(*outDir, "meta_ds_char.npz"), charFeatNames, cX, cYTr, cYVa, cSW)
		fmt.Printf("[prune-sample] char=%d %.1fs\n", len(cYTr), time.Since(t0).Seconds())
	}

	// 5) cwn (21-bit 語 ID cwn2 + cwn3、同期シーケンシャル走査)
	if surv["cwn"] && fileExists(filepath.Join(*cwnIDDir, "cwn2_keys.npy")) {
		htCw := loadHitTable(*hitsDir, "cword")
		wHashes := buildWordCwordHashes(meta)
		bkf, bkh := openNpyStream(filepath.Join(*cwnIDDir, "cwn2_keys.npy"))
		bcf, _ := openNpyStream(filepath.Join(*cwnIDDir, "cwn2_counts.npy"))
		tkf, tkh := openNpyStream(filepath.Join(*cwnIDDir, "cwn3_keys.npy"))
		tcf, _ := openNpyStream(filepath.Join(*cwnIDDir, "cwn3_counts.npy"))
		biR := newU64I64Stream(bkf, bcf, bkh.n)
		triR := newU64I64Stream(tkf, tcf, tkh.n)

		var c2X, c2YTr, c2YVa, c2SW []float32
		var c3X, c3YTr, c3YVa, c3SW []float32
		var bf [nFeatBigram]float32
		var tf [nFeatTrigram]float32

		for biR.ok || triR.ok {
			if biR.ok && (!triR.ok || biR.k <= (triR.k>>shift)) {
				k, c := biR.k, biR.c
				a, b := int(k>>shift), int(k&idMask)
				htr, hva := htCw.get(cwordGramHash2(wHashes[a], wHashes[b]))
				if htr > 0 || hva > 0 {
					fillBigramFeat(meta, a, b, c, bf[:])
					c2X = append(c2X, bf[:]...)
					c2YTr = append(c2YTr, float32(math.Log1p(float64(htr))))
					c2YVa = append(c2YVa, float32(math.Log1p(float64(hva))))
					c2SW = append(c2SW, 1.0)
				} else {
					den := negSampleDenom(c, bkh.n)
					if hashSampleKeep(k, den) {
						fillBigramFeat(meta, a, b, c, bf[:])
						c2X = append(c2X, bf[:]...)
						c2YTr = append(c2YTr, 0)
						c2YVa = append(c2YVa, 0)
						c2SW = append(c2SW, float32(den))
					}
				}
				for triR.ok && (triR.k>>shift) == k {
					tk, tc := triR.k, triR.c
					w := int(tk & idMask)
					ttr, tva := htCw.get(cwordGramHash3(wHashes[a], wHashes[b], wHashes[w]))
					if ttr > 0 || tva > 0 {
						fillTrigramFeat(meta, a, b, w, tc, c, tf[:])
						c3X = append(c3X, tf[:]...)
						c3YTr = append(c3YTr, float32(math.Log1p(float64(ttr))))
						c3YVa = append(c3YVa, float32(math.Log1p(float64(tva))))
						c3SW = append(c3SW, 1.0)
					} else {
						den := negSampleDenom(tc, tkh.n)
						if hashSampleKeep(tk, den) {
							fillTrigramFeat(meta, a, b, w, tc, c, tf[:])
							c3X = append(c3X, tf[:]...)
							c3YTr = append(c3YTr, 0)
							c3YVa = append(c3YVa, 0)
							c3SW = append(c3SW, float32(den))
						}
					}
					triR.next()
				}
				biR.next()
			} else {
				tk, tc := triR.k, triR.c
				a, b, w := int(tk>>(2*shift)), int((tk>>shift)&idMask), int(tk&idMask)
				cab := int64(0)
				if a == meta.V && b == meta.V {
					cab = meta.N
				}
				ttr, tva := htCw.get(cwordGramHash3(wHashes[a], wHashes[b], wHashes[w]))
				if ttr > 0 || tva > 0 {
					fillTrigramFeat(meta, a, b, w, tc, cab, tf[:])
					c3X = append(c3X, tf[:]...)
					c3YTr = append(c3YTr, float32(math.Log1p(float64(ttr))))
					c3YVa = append(c3YVa, float32(math.Log1p(float64(tva))))
					c3SW = append(c3SW, 1.0)
				} else {
					den := negSampleDenom(tc, tkh.n)
					if hashSampleKeep(tk, den) {
						fillTrigramFeat(meta, a, b, w, tc, cab, tf[:])
						c3X = append(c3X, tf[:]...)
						c3YTr = append(c3YTr, 0)
						c3YVa = append(c3YVa, 0)
						c3SW = append(c3SW, float32(den))
					}
				}
				triR.next()
			}
		}
		bkf.Close()
		bcf.Close()
		tkf.Close()
		tcf.Close()
		writeMetaDatasetNpz(filepath.Join(*outDir, "meta_ds_cwn2.npz"), bigramFeatNames, c2X, c2YTr, c2YVa, c2SW)
		writeMetaDatasetNpz(filepath.Join(*outDir, "meta_ds_cwn3.npz"), trigramFeatNames, c3X, c3YTr, c3YVa, c3SW)
		fmt.Printf("[prune-sample] cwn2=%d cwn3=%d %.1fs\n", len(c2YTr), len(c3YTr), time.Since(t0).Seconds())
	}
	fmt.Printf("[prune-sample] ALL DONE %.1fs\n", time.Since(t0).Seconds())
}

func buildWordCwordHashes(meta *wordPruneMeta) []uint64 {
	hs := make([]uint64, meta.V+2)
	for i, w := range meta.words {
		hs[i] = tokHash(normWord(w))
	}
	hs[meta.V] = bosHash
	hs[meta.V+1] = eosHash
	return hs
}

// ---------------------------------------------------------------- ストリームリーダ

type u64i64Stream struct {
	kf, cf *os.File
	n, pos int64
	kBuf   []byte
	cBuf   []byte
	keys   []uint64
	cnts   []int64
	idx    int
	sz     int
	k      uint64
	c      int64
	ok     bool
}

func newU64I64Stream(kf, cf *os.File, n int64) *u64i64Stream {
	const chunk = 1_048_576 // 8 MiB each
	s := &u64i64Stream{
		kf:   kf,
		cf:   cf,
		n:    n,
		kBuf: make([]byte, chunk*8),
		cBuf: make([]byte, chunk*8),
	}
	s.next()
	return s
}

func (s *u64i64Stream) next() {
	if s.idx >= s.sz {
		if s.pos >= s.n {
			s.ok = false
			return
		}
		take := min(int64(len(s.kBuf)/8), s.n-s.pos)
		_, err := io.ReadFull(s.kf, s.kBuf[:take*8])
		check(err)
		_, err = io.ReadFull(s.cf, s.cBuf[:take*8])
		check(err)
		s.keys = unsafe.Slice((*uint64)(unsafe.Pointer(&s.kBuf[0])), int(take))
		s.cnts = unsafe.Slice((*int64)(unsafe.Pointer(&s.cBuf[0])), int(take))
		s.pos += take
		s.idx = 0
		s.sz = int(take)
	}
	s.k = s.keys[s.idx]
	s.c = s.cnts[s.idx]
	s.idx++
	s.ok = true
}

// ---------------------------------------------------------------- 対数ヒストグラム (s_e / b_e 厳密しきい値探索)

const (
	histBins = 4096
	histMin  = -25.0 // log(rawScore)
	histMax  = 35.0
)

type scoreHist struct {
	cnt  [histBins]int64
	mass float64
}

func histBinOf(v float64) int {
	if v <= 0 {
		return 0
	}
	lv := math.Log(v)
	b := int(math.Floor((lv - histMin) / (histMax - histMin) * histBins))
	if b < 0 {
		return 0
	}
	if b >= histBins {
		return histBins - 1
	}
	return b
}

func histBinVal(b int) float64 {
	return histMin + (float64(b)+0.5)*(histMax-histMin)/histBins
}

func (h *scoreHist) add(v float64) {
	if v < 1e-10 {
		v = 1e-10
	}
	h.cnt[histBinOf(v)]++
	h.mass += v
}

func (h *scoreHist) merge(o *scoreHist) {
	for i := range h.cnt {
		h.cnt[i] += o.cnt[i]
	}
	h.mass += o.mass
}

// ---------------------------------------------------------------- cmdPruneApply

func cmdPruneApply(args []string) {
	fs := flag.NewFlagSet("prune-apply", flag.ExitOnError)
	cDir := fs.String("corpus", corpusDir(), "対象コーパスフォルダ")
	charRevDir := fs.String("char-rev-dir", "", "char_rev_{keys,counts}.npy フォルダ")
	cwnIDDir := fs.String("cwn-id-dir", "", "21-bit 語 ID cwn フォルダ")
	revDict := fs.String("rev-dict", "", "rev_dict.bin パス")
	method := fs.String("method", "meta", "枝刈り手法: meta | info | count")
	metaDir := fs.String("meta-models", "", "meta 手法時の LightGBM モデルフォルダ")
	weightsJson := fs.String("weights", "", "テーブル別 RTE 限界寄与 JSON (例 {\"chr\":0.01,\"wng\":0.008,...})")
	surviving := fs.String("surviving", "chr,wng,cwn,w2v_in", "生存テーブル")
	countMode := fs.String("count-mode", "log11", "カウント圧縮方式 (バイト単価算定用): log11 | log8 | ovf64")
	w2vModesStr := fs.String("w2v-modes", "1GB:nf4,5GB:int8,10GB:int8", "予算別 W2V モード")
	budgetsStr := fs.String("budgets", "1GB,5GB,10GB", "実体化する予算名リスト (カンマ区切り、例: 5GB / 1GB,5GB,10GB)")
	outBase := fs.String("out-base", "", "出力親フォルダ (<out-base>/<method>_<budget>)")
	outPrefix := fs.String("out-prefix", "", "出力フォルダ接頭辞 (既定は -method)")
	rawThreshFile := fs.String("raw-thresh-file", "", "予算別 rawThresh JSON ファイル (指定時は Pass 1 をスキップして直接 Pass 2 へ)")
	skipPartsStr := fs.String("skip-parts", "", "スキップするパート (カンマ区切り: w2v,wng,pair,chr,cwn; 指定時は既存出力ディレクトリを保持して再開)")
	scoreCacheDir := fs.String("score-cache", "", "メタスコアキャッシュフォルダ (float32 配列を永続化・再利用)")
	scratchDir := fs.String("scratch", defaultScratchDir("prune_scratch"), "ハッシュスピル用一時フォルダ")
	threads := fs.Int("threads", runtime.NumCPU(), "並列数")
	check(fs.Parse(args))
	requireFlag(fs, "char-rev-dir", *charRevDir)
	requireFlag(fs, "cwn-id-dir", *cwnIDDir)
	requireFlag(fs, "rev-dict", *revDict)
	requireFlag(fs, "out-base", *outBase)
	if *outPrefix == "" {
		*outPrefix = *method
	}

	t0 := time.Now()
	surv := map[string]bool{}
	for _, s := range strings.Split(*surviving, ",") {
		if s = strings.TrimSpace(s); s != "" {
			surv[s] = true
		}
	}
	skipParts := map[string]bool{}
	for _, s := range strings.Split(*skipPartsStr, ",") {
		if s = strings.TrimSpace(s); s != "" {
			switch s {
			case "w2v", "wng", "pair", "chr", "cwn":
				skipParts[s] = true
			case "pmi":
				skipParts["pair"] = true
			default:
				panic("unknown -skip-parts item: " + s)
			}
		}
	}
	resumeMode := len(skipParts) > 0
	if resumeMode {
		if *rawThreshFile == "" {
			panic("-skip-parts requires -raw-thresh-file")
		}
		fmt.Printf("[prune:%s] RESUME mode: skip-parts=%v score-cache=%q\n", *outPrefix, skipParts, *scoreCacheDir)
	} else if *scoreCacheDir != "" {
		fmt.Printf("[prune:%s] score-cache=%q\n", *outPrefix, *scoreCacheDir)
	}
	weights := map[string]float64{"chr": 1.0, "wng": 1.0, "pmi": 1.0, "w2v": 1.0, "cwn": 1.0}
	if *weightsJson != "" {
		check(json.Unmarshal([]byte(*weightsJson), &weights))
	}
	w2vModes := map[string]string{}
	for _, kv := range strings.Split(*w2vModesStr, ",") {
		k, v, ok := strings.Cut(strings.TrimSpace(kv), ":")
		if ok {
			w2vModes[k] = v
		}
	}
	knownBudgetBytes := map[string]int64{
		"1GB":  1_000_000_000,
		"5GB":  5_000_000_000,
		"10GB": 10_000_000_000,
	}
	var budgets []struct {
		name  string
		bytes int64
	}
	for _, bname := range strings.Split(*budgetsStr, ",") {
		bname = strings.TrimSpace(bname)
		if bname == "" {
			continue
		}
		bbytes, ok := knownBudgetBytes[bname]
		if !ok {
			if *rawThreshFile == "" {
				panic("unknown budget name without -raw-thresh-file: " + bname)
			}
			bbytes = 5_000_000_000
		}
		budgets = append(budgets, struct {
			name  string
			bytes int64
		}{bname, bbytes})
	}
	if len(budgets) == 0 {
		panic("empty -budgets")
	}

	meta := loadWordPruneMeta(*cDir, *revDict)
	tDir := filepath.Join(*cDir, "tables")
	sDir := filepath.Join(*cDir, "stats")

	// メタモデルロード (method == "meta" または "ensemble"; skip-parts のモデルはロード省略)
	var mBi, mTri, mPair, mChar, mW2V, mCw2, mCw3 *lgbModel
	if *method == "meta" || *method == "ensemble" {
		if surv["wng"] && !skipParts["wng"] {
			mBi = loadLGBM(filepath.Join(*metaDir, "meta_bigram.txt"))
			mBi.remapFeatures(bigramFeatNames)
			mTri = loadLGBM(filepath.Join(*metaDir, "meta_trigram.txt"))
			mTri.remapFeatures(trigramFeatNames)
		}
		if surv["pmi"] && !skipParts["pair"] {
			mPair = loadLGBM(filepath.Join(*metaDir, "meta_pair.txt"))
			mPair.remapFeatures(pairFeatNames)
		}
		if surv["chr"] && !skipParts["chr"] {
			mChar = loadLGBM(filepath.Join(*metaDir, "meta_char.txt"))
			mChar.remapFeatures(charFeatNames)
		}
		if surv["cwn"] && !skipParts["cwn"] {
			mCw2 = loadLGBM(filepath.Join(*metaDir, "meta_cwn2.txt"))
			mCw2.remapFeatures(bigramFeatNames)
			mCw3 = loadLGBM(filepath.Join(*metaDir, "meta_cwn3.txt"))
			mCw3.remapFeatures(trigramFeatNames)
		}
		if (surv["w2v_in"] || surv["w2v_out"]) && !skipParts["w2v"] {
			mW2V = loadLGBM(filepath.Join(*metaDir, "meta_w2v.txt"))
			mW2V.remapFeatures(w2vFeatNames)
		}
	}

	scoreVal := func(m *lgbModel, feat []float32, infoScore float64, cnt int64) float64 {
		switch *method {
		case "meta":
			return metaScorePredict(m, feat)
		case "ensemble":
			return math.Sqrt(max(infoScore, 1e-6) * metaScorePredict(m, feat))
		case "info":
			return max(infoScore, 1e-6)
		case "count":
			return max(float64(cnt), 1.0)
		default:
			panic("unknown method: " + *method)
		}
	}

	// ---- Pass 1: 全生存テーブルをシーケンシャル走査し対数ヒストグラム構築 ----
	hists := map[string]*scoreHist{
		"w2":   {},
		"w3":   {},
		"cw2":  {},
		"cw3":  {},
		"pair": {},
		"c2":   {},
		"c3":   {},
		"c4":   {},
		"w2v":  {},
	}

	// W2V は 144 万語なので全スコアをメモリ保持 (skipParts["w2v"] 時は完全スキップ、キャッシュヒット時はベクトル読込不要)
	var vecCount int
	var w2vScores []float32
	if (surv["w2v_in"] || surv["w2v_out"]) && !skipParts["w2v"] {
		w2vCachePath := ""
		if *scoreCacheDir != "" {
			w2vCachePath = filepath.Join(*scoreCacheDir, "w2v_scores.f32")
		}
		loadedFromCache := false
		if w2vCachePath != "" {
			if fi, err := os.Stat(w2vCachePath); err == nil && !fi.IsDir() && fi.Size() > 0 && fi.Size()%4 == 0 {
				n := int(fi.Size() / 4)
				sr, _ := openScoreCache(*scoreCacheDir, "w2v", int64(n))
				w2vScores = make([]float32, n)
				sr.readInto(w2vScores)
				sr.close()
				vecCount = n
				for _, sc := range w2vScores {
					hists["w2v"].add(float64(sc))
				}
				loadedFromCache = true
				fmt.Printf("[prune:%s:p1] w2v=%d mass=%.3e (from cache) %.1fs\n", *method, vecCount, hists["w2v"].mass, time.Since(t0).Seconds())
			}
		}
		if !loadedFromCache {
			vIn, vw := loadVectorsOpt(filepath.Join(sDir, "vectors.tsv"), 0, nil, nil)
			vecCount = len(vw)
			var vOut *Vectors
			if fileExists(filepath.Join(sDir, "vectors_out.tsv")) {
				vOut, _ = loadVectorsOpt(filepath.Join(sDir, "vectors_out.tsv"), len(vw), vIn.index, vw)
			}
			w2vScores = make([]float32, len(vw))
			dim := vIn.dim
			var feat [nFeatW2V]float32
			for r, w := range vw {
				wi, ok := meta.wordID[w]
				if !ok {
					continue
				}
				inRow := vIn.mat[r*dim : (r+1)*dim]
				var outRow []float32
				if vOut != nil {
					outRow = vOut.mat[r*dim : (r+1)*dim]
				}
				inf := fillW2VFeat(meta, int(wi), inRow, outRow, feat[:])
				sc := float32(scoreVal(mW2V, feat[:], inf, meta.uni[wi]))
				w2vScores[r] = sc
				hists["w2v"].add(float64(sc))
			}
			vIn, vOut = nil, nil
			runtime.GC()
			if *scoreCacheDir != "" {
				_, sw := openScoreCache(*scoreCacheDir, "w2v", int64(vecCount))
				if sw != nil {
					sw.writeSlice(w2vScores)
					sw.close()
				}
			}
			fmt.Printf("[prune:%s:p1] w2v=%d mass=%.3e %.1fs\n", *method, vecCount, hists["w2v"].mass, time.Since(t0).Seconds())
		}
	}

	// bigram + trigram (同期シーケンシャル走査)
	if *rawThreshFile == "" && surv["wng"] && !skipParts["wng"] {
		scanWordPairPass1(tDir, "bigram", "trigram", meta, mBi, mTri, scoreVal, hists["w2"], hists["w3"], *threads)
		fmt.Printf("[prune:%s:p1] w2_mass=%.3e w3_mass=%.3e %.1fs\n", *method, hists["w2"].mass, hists["w3"].mass, time.Since(t0).Seconds())
	}

	// cwn2 + cwn3 (21-bit 語 ID 版)
	if *rawThreshFile == "" && surv["cwn"] && !skipParts["cwn"] && fileExists(filepath.Join(*cwnIDDir, "cwn2_keys.npy")) {
		scanWordPairPass1(*cwnIDDir, "cwn2", "cwn3", meta, mCw2, mCw3, scoreVal, hists["cw2"], hists["cw3"], *threads)
		fmt.Printf("[prune:%s:p1] cw2_mass=%.3e cw3_mass=%.3e %.1fs\n", *method, hists["cw2"].mass, hists["cw3"].mass, time.Since(t0).Seconds())
	}

	// pair
	if *rawThreshFile == "" && surv["pmi"] && !skipParts["pair"] {
		scanPairPass1(tDir, meta, mPair, scoreVal, hists["pair"], *threads)
		fmt.Printf("[prune:%s:p1] pair_mass=%.3e %.1fs\n", *method, hists["pair"].mass, time.Since(t0).Seconds())
	}

	// char (char_rev)
	var allRunes []rune
	var c1Cnt []int64
	if surv["chr"] && !skipParts["chr"] {
		cm := loadCharIDMapper(filepath.Join(tDir, "chars_map.bin"))
		allRunes = cm.snapshotRunes()
		ckFull := asSlice[uint64](mmapNpy(filepath.Join(tDir, "char_keys.npy")), "<u8")
		ccFull := readCountsI64(filepath.Join(tDir, "char_counts.npy"))
		c1Cnt = make([]int64, len(allRunes))
		for id, r := range allRunes {
			if id > 0 {
				c1Cnt[id] = lookup(ckFull, ccFull, charHash([]uint64{uint64(r)}))
			}
		}
		ckFull, ccFull = nil, nil
		if *rawThreshFile == "" {
			scanCharPass1(*charRevDir, meta, allRunes, c1Cnt, mChar, scoreVal, hists["c2"], hists["c3"], hists["c4"], *threads)
			fmt.Printf("[prune:%s:p1] c2=%.3e c3=%.3e c4=%.3e %.1fs\n", *method, hists["c2"].mass, hists["c3"].mass, hists["c4"].mass, time.Since(t0).Seconds())
		}
	}

	// ---- 各予算 (1GB / 5GB / 10GB) の s_e / b_e 最適しきい値 θ を解く (または -raw-thresh-file から直接読込) ----
	// Pack v2 (tongrams 型) 実測単価 (1GB_p5_packv2 基準、base.ef / child.ef / HuffCount 込み)
	fixedOverhead := int64(19_600_000) // vocab.fc + uni.v2 + df.v2 + chars.bin + c1.cnt + meta.txt
	if surv["cwn"] {
		fixedOverhead += 2_550_000 // cwn1.v2
	}
	var w2ByteSz, w3ByteSz, cw2ByteSz, cw3ByteSz, c2ByteSz, c3ByteSz, c4ByteSz float64
	switch *countMode {
	case "log9":
		w2ByteSz, w3ByteSz = 2.78, 2.52
		cw2ByteSz, cw3ByteSz = 2.78, 3.83
		c2ByteSz, c3ByteSz, c4ByteSz = 1.49, 1.99, 1.94
	case "log8":
		w2ByteSz, w3ByteSz = 2.65, 2.39
		cw2ByteSz, cw3ByteSz = 2.65, 3.70
		c2ByteSz, c3ByteSz, c4ByteSz = 1.36, 1.86, 1.80
	default: // log11
		w2ByteSz, w3ByteSz = 3.03, 2.76
		cw2ByteSz, cw3ByteSz = 3.04, 4.08
		c2ByteSz, c3ByteSz, c4ByteSz = 1.75, 2.25, 2.19
	}
	nVecActive := 0
	if surv["w2v_in"] {
		nVecActive++
	}
	if surv["w2v_out"] {
		nVecActive++
	}

	// 各テーブルの rawScore しきい値 (予算名 -> テーブル種別 -> minRawScore)
	rawThresh := make([]map[string]float64, len(budgets))
	allocSummary := map[string]any{}

	if *rawThreshFile != "" {
		bData, err := os.ReadFile(*rawThreshFile)
		check(err)
		ext := map[string]map[string]float64{}
		check(json.Unmarshal(bData, &ext))
		for bi, b := range budgets {
			m, ok := ext[b.name]
			if !ok {
				panic("raw-thresh-file missing budget: " + b.name)
			}
			rawThresh[bi] = m
			allocSummary[b.name] = m
			fmt.Printf("[prune:%s:ext-thresh %s] %v\n", *outPrefix, b.name, m)
		}
	} else {
		for bi, b := range budgets {
		// Prefix Closure 親保護の安全マージン 2% を確保して 0.98 * rem をターゲットにする
		targetBytes := int64(float64(b.bytes-fixedOverhead) * 0.98)
		wMode := w2vModes[b.name]
		w2vBytePerEntry := 68.0 // 既定 128d nf4 sym (vec.row 廃止)
		switch wMode {
		case "int8", "int8_256":
			w2vBytePerEntry = 260.0
		case "int8_384":
			w2vBytePerEntry = 388.0
		case "int8_512":
			w2vBytePerEntry = 516.0
		case "nf4":
			w2vBytePerEntry = 68.0
		case "nf4_256", "svdp5_nf4_256":
			w2vBytePerEntry = 132.0
		case "svdp5_nf4_384":
			w2vBytePerEntry = 196.0
		case "svdp5_nf4_512":
			w2vBytePerEntry = 260.0
		}

		wngMass := max(hists["w2"].mass+hists["w3"].mass, 1e-12)
		cwnMass := max(hists["cw2"].mass+hists["cw3"].mass, 1e-12)
		chrMass := max(hists["c2"].mass+hists["c3"].mass+hists["c4"].mass, 1e-12)
		pairMass := max(hists["pair"].mass, 1e-12)
		w2vMass := max(hists["w2v"].mass, 1e-12)

		type partSpec struct {
			name   string
			hist   *scoreHist
			byteSz float64
			scale  float64 // s_e / b_e = rawScore * scale
		}
		var parts []partSpec
		if surv["wng"] {
			w := max(weights["wng"], 1e-4)
			parts = append(parts,
				partSpec{"w2", hists["w2"], w2ByteSz, w / (wngMass * w2ByteSz)},
				partSpec{"w3", hists["w3"], w3ByteSz, w / (wngMass * w3ByteSz)},
			)
		}
		if surv["cwn"] && fileExists(filepath.Join(*cwnIDDir, "cwn2_keys.npy")) {
			w := max(weights["cwn"], 1e-4)
			parts = append(parts,
				partSpec{"cw2", hists["cw2"], cw2ByteSz, w / (cwnMass * cw2ByteSz)},
				partSpec{"cw3", hists["cw3"], cw3ByteSz, w / (cwnMass * cw3ByteSz)},
			)
		}
		if surv["pmi"] {
			w := max(weights["pmi"], 1e-4)
			parts = append(parts, partSpec{"pair", hists["pair"], 4.0, w / (pairMass * 4.0)})
		}
		if surv["chr"] {
			w := max(weights["chr"], 1e-4)
			parts = append(parts,
				partSpec{"c2", hists["c2"], c2ByteSz, w / (chrMass * c2ByteSz)},
				partSpec{"c3", hists["c3"], c3ByteSz, w / (chrMass * c3ByteSz)},
				partSpec{"c4", hists["c4"], c4ByteSz, w / (chrMass * c4ByteSz)},
			)
		}
		if nVecActive > 0 {
			w := max(weights["w2v"], 1e-4)
			parts = append(parts, partSpec{"w2v", hists["w2v"], w2vBytePerEntry, w / (w2vMass * w2vBytePerEntry)})
		}

		// 全パートの (log(s_e/b_e), bytes) バケットを集約して降順ソート
		type bucket struct {
			logDensity float64
			bytes      int64
		}
		var allB []bucket
		for _, p := range parts {
			lScale := math.Log(p.scale)
			for i := 0; i < histBins; i++ {
				if p.hist.cnt[i] > 0 {
					allB = append(allB, bucket{
						logDensity: histBinVal(i) + lScale,
						bytes:      int64(float64(p.hist.cnt[i]) * p.byteSz),
					})
				}
			}
		}
		sort.Slice(allB, func(i, j int) bool { return allB[i].logDensity > allB[j].logDensity })

		var acc int64
		cutLogD := -1e9
		for _, bk := range allB {
			acc += bk.bytes
			cutLogD = bk.logDensity
			if acc >= targetBytes {
				break
			}
		}
		rawThresh[bi] = map[string]float64{}
		est := map[string]any{}
		for _, p := range parts {
			th := math.Exp(cutLogD) / p.scale
			rawThresh[bi][p.name] = th
			var keptCnt int64
			lScale := math.Log(p.scale)
			for i := 0; i < histBins; i++ {
				if histBinVal(i)+lScale >= cutLogD {
					keptCnt += p.hist.cnt[i]
				}
			}
			est[p.name] = map[string]any{
				"raw_thresh": th,
				"est_count":  keptCnt,
				"est_mb":     float64(keptCnt) * p.byteSz / 1e6,
			}
		}
		allocSummary[b.name] = est
		fmt.Printf("[prune:%s:solve %s] cutLogD=%.4f est=%v\n", *method, b.name, cutLogD, est)
		}
	}

	// ---- Pass 2: 3 予算 (1GB / 5GB / 10GB) の出力ディレクトリを準備し、1 パス同時書き出し ----
	outDirs := make([]string, len(budgets))
	for bi, b := range budgets {
		od := filepath.Join(*outBase, fmt.Sprintf("%s_%s", *outPrefix, b.name))
		if !resumeMode {
			_ = os.RemoveAll(od)
		}
		check(os.MkdirAll(filepath.Join(od, "stats"), 0o755))
		check(os.MkdirAll(filepath.Join(od, "tables"), 0o755))
		for _, rel := range []string{
			filepath.Join("stats", "unigram.tsv"),
			filepath.Join("stats", "summary.txt"),
			filepath.Join("tables", "uni.npy"),
			filepath.Join("tables", "df.npy"),
			filepath.Join("tables", "content.npy"),
			filepath.Join("tables", "summary.txt"),
			filepath.Join("tables", "char_total.txt"),
			filepath.Join("tables", "chars_map.bin"),
			filepath.Join("tables", "own.jsonl"),
			filepath.Join("tables", "own_surface.jsonl"),
		} {
			src := filepath.Join(*cDir, rel)
			dst := filepath.Join(od, rel)
			if fileExists(src) && (!resumeMode || !fileExists(dst)) {
				copyFileStream(src, dst)
			}
		}
		outDirs[bi] = od
	}

	// (A) W2V 同時書き出し
	if skipParts["w2v"] {
		fmt.Printf("[prune:%s:p2] w2v SKIPPED (-skip-parts)\n", *method)
	} else if nVecActive > 0 {
		keepFlags := make([][]bool, len(budgets))
		for bi := range budgets {
			kf := make([]bool, vecCount)
			th := rawThresh[bi]["w2v"]
			kept := 0
			for r, sc := range w2vScores {
				if float64(sc) >= th {
					kf[r] = true
					kept++
				}
			}
			keepFlags[bi] = kf
			fmt.Printf("[prune:%s:p2] w2v %s kept=%d / %d\n", *method, budgets[bi].name, kept, vecCount)
		}
		filterVectorFile := func(fname string) {
			inP := filepath.Join(sDir, fname)
			if !fileExists(inP) {
				return
			}
			inf, err := os.Open(inP)
			check(err)
			defer inf.Close()
			outFs := make([]*os.File, len(budgets))
			outWs := make([]*bufio.Writer, len(budgets))
			for bi := range budgets {
				f, err := os.Create(filepath.Join(outDirs[bi], "stats", fname))
				check(err)
				outFs[bi] = f
				outWs[bi] = bufio.NewWriterSize(f, 4<<20)
			}
			sc := bufio.NewScanner(inf)
			sc.Buffer(make([]byte, 1<<20), 1<<24)
			r := 0
			for sc.Scan() {
				line := sc.Bytes()
				for bi := range budgets {
					if keepFlags[bi][r] {
						_, err := outWs[bi].Write(line)
						check(err)
						check(outWs[bi].WriteByte('\n'))
					}
				}
				r++
			}
			check(sc.Err())
			if r != vecCount {
				panic(fmt.Sprintf("filterVectorFile %s line count mismatch: got=%d expect=%d", fname, r, vecCount))
			}
			for bi := range budgets {
				check(outWs[bi].Flush())
				check(outFs[bi].Close())
			}
		}
		if surv["w2v_in"] || surv["w2v_out"] {
			filterVectorFile("vectors.tsv")
		}
		if surv["w2v_out"] {
			filterVectorFile("vectors_out.tsv")
		}
		fmt.Printf("[prune:%s:p2] w2v written %.1fs\n", *method, time.Since(t0).Seconds())
	}

	// (B) bigram + trigram + Prefix Closure + wordgram 同期書き出し
	if skipParts["wng"] {
		fmt.Printf("[prune:%s:p2] wng SKIPPED (-skip-parts)\n", *method)
	} else if surv["wng"] && !allBudgetsDisabled(rawThresh, "w2", "w3") {
		materializeWordNgramsPass2(tDir, outDirs, *scratchDir, *scoreCacheDir, meta, mBi, mTri, scoreVal, rawThresh, *threads)
		fmt.Printf("[prune:%s:p2] wng written %.1fs\n", *method, time.Since(t0).Seconds())
	} else {
		for _, od := range outDirs {
			writeEmptyU64I64(filepath.Join(od, "tables"), "bigram")
			writeEmptyU64I64(filepath.Join(od, "tables"), "trigram")
			writeEmptyU64I64(filepath.Join(od, "tables"), "wordgram")
		}
		fmt.Printf("[prune:%s:p2] wng empty written (all budgets disabled) %.1fs\n", *method, time.Since(t0).Seconds())
	}

	// (C) pair 同時書き出し (全予算 pair=0 時は全件走査を即座にスキップし空 .npy のみ書き出す)
	if skipParts["pair"] || !surv["pmi"] || allBudgetsDisabled(rawThresh, "pair") {
		for _, od := range outDirs {
			td := filepath.Join(od, "tables")
			pk := filepath.Join(td, "pair_keys.npy")
			pc := filepath.Join(td, "pair_counts.npy")
			needEmpty := !skipParts["pair"] || !surv["pmi"] || allBudgetsDisabled(rawThresh, "pair")
			if fi, err := os.Stat(pk); err != nil || fi.Size() < 64 {
				needEmpty = true
			}
			if fi, err := os.Stat(pc); err != nil || fi.Size() < 64 {
				needEmpty = true
			}
			if needEmpty {
				writeEmptyU64I64(td, "pair")
			}
		}
		fmt.Printf("[prune:%s:p2] pair SKIPPED (empty/zero budgets) %.1fs\n", *method, time.Since(t0).Seconds())
	} else {
		materializePairPass2(tDir, outDirs, *scoreCacheDir, meta, mPair, scoreVal, rawThresh, *threads)
		fmt.Printf("[prune:%s:p2] pair written %.1fs\n", *method, time.Since(t0).Seconds())
	}

	// (D) char_rev + Prefix Closure + char ハッシュ同期書き出し
	if skipParts["chr"] {
		fmt.Printf("[prune:%s:p2] char SKIPPED (-skip-parts)\n", *method)
	} else if surv["chr"] && !allBudgetsDisabled(rawThresh, "c2", "c3", "c4") {
		materializeCharPass2(*charRevDir, outDirs, *scratchDir, *scoreCacheDir, meta, allRunes, c1Cnt, mChar, scoreVal, rawThresh, *threads)
		fmt.Printf("[prune:%s:p2] char written %.1fs\n", *method, time.Since(t0).Seconds())
	} else {
		for _, od := range outDirs {
			writeEmptyU64I64(filepath.Join(od, "tables"), "char_rev")
			writeEmptyU64I64(filepath.Join(od, "tables"), "char")
		}
		fmt.Printf("[prune:%s:p2] char empty written (all budgets disabled) %.1fs\n", *method, time.Since(t0).Seconds())
	}

	// (E) cwn2 + cwn3 + Prefix Closure + tables_cword/cwordgram 同期書き出し
	if skipParts["cwn"] {
		fmt.Printf("[prune:%s:p2] cwn SKIPPED (-skip-parts)\n", *method)
	} else if surv["cwn"] && fileExists(filepath.Join(*cwnIDDir, "cwn2_keys.npy")) && !allBudgetsDisabled(rawThresh, "cw2", "cw3") {
		materializeCwnPass2(*cDir, *cwnIDDir, outDirs, *scratchDir, *scoreCacheDir, meta, mCw2, mCw3, scoreVal, rawThresh, *threads)
		fmt.Printf("[prune:%s:p2] cwn written %.1fs\n", *method, time.Since(t0).Seconds())
	}

	repBytes, _ := json.MarshalIndent(map[string]any{
		"method":     *method,
		"surviving":  *surviving,
		"weights":    weights,
		"w2v_modes":  w2vModes,
		"allocation": allocSummary,
		"elapsed_s":  time.Since(t0).Seconds(),
	}, "", "  ")
	check(os.WriteFile(filepath.Join(*outBase, fmt.Sprintf("prune_report_%s.json", *outPrefix)), repBytes, 0o644))
	fmt.Printf("[prune:%s] ALL DONE %.1fs\n", *outPrefix, time.Since(t0).Seconds())
}

func allBudgetsDisabled(rawThresh []map[string]float64, keys ...string) bool {
	if len(rawThresh) == 0 {
		return false
	}
	for _, rt := range rawThresh {
		for _, k := range keys {
			if rt[k] < 1e25 {
				return false
			}
		}
	}
	return true
}

func writeEmptyU64I64(dir, prefix string) {
	writeNpy(filepath.Join(dir, prefix+"_keys.npy"), "<u8", []uint64{})
	writeNpy(filepath.Join(dir, prefix+"_counts.npy"), "<i8", []int64{})
}

// ---------------------------------------------------------------- Word N-gram (bigram + trigram) Pass 1 / Pass 2

func scanWordPairPass1(
	dir, biPrefix, triPrefix string, meta *wordPruneMeta, mBi, mTri *lgbModel,
	scoreVal func(*lgbModel, []float32, float64, int64) float64,
	h2, h3 *scoreHist, threads int,
) {
	bkf, bkh := openNpyStream(filepath.Join(dir, biPrefix+"_keys.npy"))
	bcf, _ := openNpyStream(filepath.Join(dir, biPrefix+"_counts.npy"))
	tkf, tkh := openNpyStream(filepath.Join(dir, triPrefix+"_keys.npy"))
	tcf, _ := openNpyStream(filepath.Join(dir, triPrefix+"_counts.npy"))
	defer bkf.Close()
	defer bcf.Close()
	defer tkf.Close()
	defer tcf.Close()

	biR := newU64I64Stream(bkf, bcf, bkh.n)
	triR := newU64I64Stream(tkf, tcf, tkh.n)

	type biRec struct {
		k uint64
		c int64
	}
	type triRec struct {
		k   uint64
		c   int64
		cab int64
	}
	const batchCap = 524_288
	biBatch := make([]biRec, 0, batchCap)
	triBatch := make([]triRec, 0, batchCap)

	flushBi := func() {
		if len(biBatch) == 0 {
			return
		}
		n := len(biBatch)
		locals := make([]scoreHist, threads)
		var wg sync.WaitGroup
		per := (n + threads - 1) / threads
		for w := 0; w < threads; w++ {
			lo := w * per
			hi := min(n, lo+per)
			if lo >= hi {
				continue
			}
			wg.Add(1)
			go func(w, lo, hi int) {
				defer wg.Done()
				var feat [nFeatBigram]float32
				lh := &locals[w]
				for i := lo; i < hi; i++ {
					r := biBatch[i]
					inf := fillBigramFeat(meta, int(r.k>>shift), int(r.k&idMask), r.c, feat[:])
					lh.add(scoreVal(mBi, feat[:], inf, r.c))
				}
			}(w, lo, hi)
		}
		wg.Wait()
		for w := range locals {
			h2.merge(&locals[w])
		}
		biBatch = biBatch[:0]
	}

	flushTri := func() {
		if len(triBatch) == 0 {
			return
		}
		n := len(triBatch)
		locals := make([]scoreHist, threads)
		var wg sync.WaitGroup
		per := (n + threads - 1) / threads
		for w := 0; w < threads; w++ {
			lo := w * per
			hi := min(n, lo+per)
			if lo >= hi {
				continue
			}
			wg.Add(1)
			go func(w, lo, hi int) {
				defer wg.Done()
				var feat [nFeatTrigram]float32
				lh := &locals[w]
				for i := lo; i < hi; i++ {
					r := triBatch[i]
					inf := fillTrigramFeat(meta, int(r.k>>(2*shift)), int((r.k>>shift)&idMask), int(r.k&idMask), r.c, r.cab, feat[:])
					lh.add(scoreVal(mTri, feat[:], inf, r.c))
				}
			}(w, lo, hi)
		}
		wg.Wait()
		for w := range locals {
			h3.merge(&locals[w])
		}
		triBatch = triBatch[:0]
	}

	for biR.ok || triR.ok {
		if biR.ok && (!triR.ok || biR.k <= (triR.k>>shift)) {
			bk, bc := biR.k, biR.c
			biBatch = append(biBatch, biRec{bk, bc})
			if len(biBatch) >= batchCap {
				flushBi()
			}
			for triR.ok && (triR.k>>shift) == bk {
				triBatch = append(triBatch, triRec{triR.k, triR.c, bc})
				if len(triBatch) >= batchCap {
					flushTri()
				}
				triR.next()
			}
			biR.next()
		} else {
			tk, tc := triR.k, triR.c
			a, b := int(tk>>(2*shift)), int((tk>>shift)&idMask)
			cab := int64(0)
			if a == meta.V && b == meta.V {
				cab = meta.N
			}
			triBatch = append(triBatch, triRec{tk, tc, cab})
			if len(triBatch) >= batchCap {
				flushTri()
			}
			triR.next()
		}
	}
	flushBi()
	flushTri()
}

func materializeWordNgramsPass2(
	tDir string, outDirs []string, scratchDir, scoreCacheDir string,
	meta *wordPruneMeta, mBi, mTri *lgbModel,
	scoreVal func(*lgbModel, []float32, float64, int64) float64,
	rawThresh []map[string]float64, threads int,
) {
	nb := len(outDirs)
	bkW := make([]*npyStreamWriter, nb)
	bcW := make([]*npyStreamWriter, nb)
	tkW := make([]*npyStreamWriter, nb)
	tcW := make([]*npyStreamWriter, nb)
	wgSpills := make([]*hashSpill64, nb)
	for i, od := range outDirs {
		td := filepath.Join(od, "tables")
		bkW[i] = newNpyStreamWriter(filepath.Join(td, "bigram_keys.npy"), "<u8")
		bcW[i] = newNpyStreamWriter(filepath.Join(td, "bigram_counts.npy"), "<i8")
		tkW[i] = newNpyStreamWriter(filepath.Join(td, "trigram_keys.npy"), "<u8")
		tcW[i] = newNpyStreamWriter(filepath.Join(td, "trigram_counts.npy"), "<i8")
		spDir := filepath.Join(scratchDir, fmt.Sprintf("wg_%d", i))
		_ = os.RemoveAll(spDir)
		wgSpills[i] = newHashSpill64(spDir, "wg")
	}

	bkf, bkh := openNpyStream(filepath.Join(tDir, "bigram_keys.npy"))
	bcf, _ := openNpyStream(filepath.Join(tDir, "bigram_counts.npy"))
	tkf, tkh := openNpyStream(filepath.Join(tDir, "trigram_keys.npy"))
	tcf, _ := openNpyStream(filepath.Join(tDir, "trigram_counts.npy"))
	defer bkf.Close()
	defer bcf.Close()
	defer tkf.Close()
	defer tcf.Close()

	biCacheR, biCacheW := openScoreCache(scoreCacheDir, "w2", bkh.n)
	triCacheR, triCacheW := openScoreCache(scoreCacheDir, "w3", tkh.n)

	biR := newU64I64Stream(bkf, bcf, bkh.n)
	triR := newU64I64Stream(tkf, tcf, tkh.n)

	type group struct {
		hasBi bool
		bk    uint64
		bc    int64
		tKeys []uint64
		tCnts []int64
		cab   int64
	}
	const batchG = 16384
	groups := make([]group, 0, batchG)

	processGroups := func() {
		if len(groups) == 0 {
			return
		}
		n := len(groups)
		biIdx := make([]int, n)
		triOff := make([]int, n)
		nBi, nTri := 0, 0
		for gi := range groups {
			if groups[gi].hasBi {
				biIdx[gi] = nBi
				nBi++
			} else {
				biIdx[gi] = -1
			}
			triOff[gi] = nTri
			nTri += len(groups[gi].tKeys)
		}
		var biScores, triScores []float32
		if biCacheR != nil {
			biScores = make([]float32, nBi)
			biCacheR.readInto(biScores)
		} else if biCacheW != nil {
			biScores = make([]float32, nBi)
		}
		if triCacheR != nil {
			triScores = make([]float32, nTri)
			triCacheR.readInto(triScores)
		} else if triCacheW != nil {
			triScores = make([]float32, nTri)
		}

		// 各グループで (bigram 生存マスク, 各 trigram の生存マスク) を並列計算し Prefix Closure を強制
		biMasks := make([]uint8, n)
		triMasks := make([][]uint8, n)
		var wg sync.WaitGroup
		var nextG atomic.Int64
		const chunkG = 64
		nW := min(threads, n)
		for w := 0; w < nW; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				var bf [nFeatBigram]float32
				var tf [nFeatTrigram]float32
				for {
					lo := int(nextG.Add(chunkG) - chunkG)
					if lo >= n {
						return
					}
					hi := min(n, lo+chunkG)
					for gi := lo; gi < hi; gi++ {
						g := &groups[gi]
						var bm uint8
						if g.hasBi {
							var scf float32
							if biCacheR != nil {
								scf = biScores[biIdx[gi]]
							} else {
								inf := fillBigramFeat(meta, int(g.bk>>shift), int(g.bk&idMask), g.bc, bf[:])
								scf = float32(scoreVal(mBi, bf[:], inf, g.bc))
								if biCacheW != nil {
									biScores[biIdx[gi]] = scf
								}
							}
							sc := float64(scf)
							for bi := 0; bi < nb; bi++ {
								if sc >= rawThresh[bi]["w2"] {
									bm |= 1 << uint(bi)
								}
							}
						}
						if len(g.tKeys) > 0 {
							tm := make([]uint8, len(g.tKeys))
							var anyChild uint8
							off := triOff[gi]
							if triCacheR != nil {
								for ti := range g.tKeys {
									sc := float64(triScores[off+ti])
									var m uint8
									for bi := 0; bi < nb; bi++ {
										if sc >= rawThresh[bi]["w3"] {
											m |= 1 << uint(bi)
										}
									}
									tm[ti] = m
									anyChild |= m
								}
							} else {
								tk0 := g.tKeys[0]
								pa, pb := int(tk0>>(2*shift)), int((tk0>>shift)&idMask)
								bc, bfc, blc := fillTrigramParent(meta, pa, pb, g.cab, tf[:])
								for ti, tk := range g.tKeys {
									tc := g.tCnts[ti]
									inf := fillTrigramChild(meta, int(tk&idMask), tc, bc, bfc, blc, tf[:])
									scf := float32(scoreVal(mTri, tf[:], inf, tc))
									if triCacheW != nil {
										triScores[off+ti] = scf
									}
									sc := float64(scf)
									var m uint8
									for bi := 0; bi < nb; bi++ {
										if sc >= rawThresh[bi]["w3"] {
											m |= 1 << uint(bi)
										}
									}
									tm[ti] = m
									anyChild |= m
								}
							}
							triMasks[gi] = tm
							// Prefix Closure: 子 trigram が生き残った予算では親 bigram も必ず保護
							if g.hasBi {
								bm |= anyChild
							}
						}
						biMasks[gi] = bm
					}
				}
			}()
		}
		wg.Wait()

		if biCacheW != nil {
			biCacheW.writeSlice(biScores)
		}
		if triCacheW != nil {
			triCacheW.writeSlice(triScores)
		}

		for gi := range groups {
			g := &groups[gi]
			bm := biMasks[gi]
			if g.hasBi && bm != 0 {
				a, b := int(g.bk>>shift), int(g.bk&idMask)
				wh := wordHash2(a, b)
				for bi := 0; bi < nb; bi++ {
					if (bm & (1 << uint(bi))) != 0 {
						bkW[bi].writeU64(g.bk)
						bcW[bi].writeI64(g.bc)
						wgSpills[bi].add(wh, g.bc)
					}
				}
			}
			tm := triMasks[gi]
			for ti, tk := range g.tKeys {
				m := tm[ti]
				if m == 0 {
					continue
				}
				tc := g.tCnts[ti]
				wh := wordHash3(int(tk>>(2*shift)), int((tk>>shift)&idMask), int(tk&idMask))
				for bi := 0; bi < nb; bi++ {
					if (m & (1 << uint(bi))) != 0 {
						tkW[bi].writeU64(tk)
						tcW[bi].writeI64(tc)
						wgSpills[bi].add(wh, tc)
					}
				}
			}
		}
		groups = groups[:0]
	}

	for biR.ok || triR.ok {
		if biR.ok && (!triR.ok || biR.k <= (triR.k>>shift)) {
			g := group{hasBi: true, bk: biR.k, bc: biR.c, cab: biR.c}
			for triR.ok && (triR.k>>shift) == g.bk {
				g.tKeys = append(g.tKeys, triR.k)
				g.tCnts = append(g.tCnts, triR.c)
				triR.next()
			}
			biR.next()
			groups = append(groups, g)
		} else {
			pref := triR.k >> shift
			a, b := int(pref>>shift), int(pref&idMask)
			cab := int64(0)
			if a == meta.V && b == meta.V {
				cab = meta.N
			}
			g := group{hasBi: false, bk: pref, cab: cab}
			for triR.ok && (triR.k>>shift) == pref {
				g.tKeys = append(g.tKeys, triR.k)
				g.tCnts = append(g.tCnts, triR.c)
				triR.next()
			}
			groups = append(groups, g)
		}
		if len(groups) >= batchG {
			processGroups()
		}
	}
	processGroups()
	biCacheR.close()
	biCacheW.close()
	triCacheR.close()
	triCacheW.close()

	for i, od := range outDirs {
		n2 := bkW[i].close()
		bcW[i].close()
		n3 := tkW[i].close()
		tcW[i].close()
		nw := wgSpills[i].finalize(filepath.Join(od, "tables", "wordgram_keys.npy"), filepath.Join(od, "tables", "wordgram_counts.npy"))
		_ = os.RemoveAll(filepath.Join(scratchDir, fmt.Sprintf("wg_%d", i)))
		fmt.Printf("[prune:wng] budget[%d] bi=%d tri=%d wordgram=%d\n", i, n2, n3, nw)
	}
}

func materializeCwnPass2(
	cDir, cwnIDDir string, outDirs []string, scratchDir, scoreCacheDir string,
	meta *wordPruneMeta, mCw2, mCw3 *lgbModel,
	scoreVal func(*lgbModel, []float32, float64, int64) float64,
	rawThresh []map[string]float64, threads int,
) {
	nb := len(outDirs)
	wHashes := buildWordCwordHashes(meta)
	cw1 := asSlice[int64](readNpy(filepath.Join(cwnIDDir, "cwn1.npy")), "<i8")

	bkW := make([]*npyStreamWriter, nb)
	bcW := make([]*npyStreamWriter, nb)
	tkW := make([]*npyStreamWriter, nb)
	tcW := make([]*npyStreamWriter, nb)
	cwSpills := make([]*hashSpill64, nb)
	for i, od := range outDirs {
		idDir := filepath.Join(od, "tables_cword_id")
		cwDir := filepath.Join(od, "tables_cword")
		check(os.MkdirAll(idDir, 0o755))
		check(os.MkdirAll(cwDir, 0o755))
		copyFileStream(filepath.Join(cwnIDDir, "cwn1.npy"), filepath.Join(idDir, "cwn1.npy"))
		for _, fn := range []string{"cword_meta.json", "cword_total.txt", "own_cword.jsonl"} {
			src := filepath.Join(cDir, "tables_cword", fn)
			if fileExists(src) {
				copyFileStream(src, filepath.Join(cwDir, fn))
			}
		}
		bkW[i] = newNpyStreamWriter(filepath.Join(idDir, "cwn2_keys.npy"), "<u8")
		bcW[i] = newNpyStreamWriter(filepath.Join(idDir, "cwn2_counts.npy"), "<i8")
		tkW[i] = newNpyStreamWriter(filepath.Join(idDir, "cwn3_keys.npy"), "<u8")
		tcW[i] = newNpyStreamWriter(filepath.Join(idDir, "cwn3_counts.npy"), "<i8")
		spDir := filepath.Join(scratchDir, fmt.Sprintf("cw_%d", i))
		_ = os.RemoveAll(spDir)
		cwSpills[i] = newHashSpill64(spDir, "cw")
		// 1-gram (cwn1) は全予算で非量子化・無欠損保持 (cwordgram へ全件登録)
		for wi := 0; wi < len(cw1); wi++ {
			if wi == meta.V || cw1[wi] <= 0 {
				continue
			}
			cwSpills[i].add(cwordGramHash1(wHashes[wi]), cw1[wi])
		}
	}

	bkf, bkh := openNpyStream(filepath.Join(cwnIDDir, "cwn2_keys.npy"))
	bcf, _ := openNpyStream(filepath.Join(cwnIDDir, "cwn2_counts.npy"))
	tkf, tkh := openNpyStream(filepath.Join(cwnIDDir, "cwn3_keys.npy"))
	tcf, _ := openNpyStream(filepath.Join(cwnIDDir, "cwn3_counts.npy"))
	defer bkf.Close()
	defer bcf.Close()
	defer tkf.Close()
	defer tcf.Close()

	biCacheR, biCacheW := openScoreCache(scoreCacheDir, "cw2", bkh.n)
	triCacheR, triCacheW := openScoreCache(scoreCacheDir, "cw3", tkh.n)

	biR := newU64I64Stream(bkf, bcf, bkh.n)
	triR := newU64I64Stream(tkf, tcf, tkh.n)

	type group struct {
		hasBi bool
		bk    uint64
		bc    int64
		tKeys []uint64
		tCnts []int64
		cab   int64
	}
	const batchG = 16384
	groups := make([]group, 0, batchG)

	processGroups := func() {
		if len(groups) == 0 {
			return
		}
		n := len(groups)
		biIdx := make([]int, n)
		triOff := make([]int, n)
		nBi, nTri := 0, 0
		for gi := range groups {
			if groups[gi].hasBi {
				biIdx[gi] = nBi
				nBi++
			} else {
				biIdx[gi] = -1
			}
			triOff[gi] = nTri
			nTri += len(groups[gi].tKeys)
		}
		var biScores, triScores []float32
		if biCacheR != nil {
			biScores = make([]float32, nBi)
			biCacheR.readInto(biScores)
		} else if biCacheW != nil {
			biScores = make([]float32, nBi)
		}
		if triCacheR != nil {
			triScores = make([]float32, nTri)
			triCacheR.readInto(triScores)
		} else if triCacheW != nil {
			triScores = make([]float32, nTri)
		}

		biMasks := make([]uint8, n)
		triMasks := make([][]uint8, n)
		var wg sync.WaitGroup
		var nextG atomic.Int64
		const chunkG = 64
		nW := min(threads, n)
		for w := 0; w < nW; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				var bf [nFeatBigram]float32
				var tf [nFeatTrigram]float32
				for {
					lo := int(nextG.Add(chunkG) - chunkG)
					if lo >= n {
						return
					}
					hi := min(n, lo+chunkG)
					for gi := lo; gi < hi; gi++ {
						g := &groups[gi]
						var bm uint8
						if g.hasBi {
							var scf float32
							if biCacheR != nil {
								scf = biScores[biIdx[gi]]
							} else {
								inf := fillBigramFeat(meta, int(g.bk>>shift), int(g.bk&idMask), g.bc, bf[:])
								scf = float32(scoreVal(mCw2, bf[:], inf, g.bc))
								if biCacheW != nil {
									biScores[biIdx[gi]] = scf
								}
							}
							sc := float64(scf)
							for bi := 0; bi < nb; bi++ {
								if sc >= rawThresh[bi]["cw2"] {
									bm |= 1 << uint(bi)
								}
							}
						}
						if len(g.tKeys) > 0 {
							tm := make([]uint8, len(g.tKeys))
							var anyChild uint8
							off := triOff[gi]
							if triCacheR != nil {
								for ti := range g.tKeys {
									sc := float64(triScores[off+ti])
									var m uint8
									for bi := 0; bi < nb; bi++ {
										if sc >= rawThresh[bi]["cw3"] {
											m |= 1 << uint(bi)
										}
									}
									tm[ti] = m
									anyChild |= m
								}
							} else {
								tk0 := g.tKeys[0]
								pa, pb := int(tk0>>(2*shift)), int((tk0>>shift)&idMask)
								bc, bfc, blc := fillTrigramParent(meta, pa, pb, g.cab, tf[:])
								for ti, tk := range g.tKeys {
									tc := g.tCnts[ti]
									inf := fillTrigramChild(meta, int(tk&idMask), tc, bc, bfc, blc, tf[:])
									scf := float32(scoreVal(mCw3, tf[:], inf, tc))
									if triCacheW != nil {
										triScores[off+ti] = scf
									}
									sc := float64(scf)
									var m uint8
									for bi := 0; bi < nb; bi++ {
										if sc >= rawThresh[bi]["cw3"] {
											m |= 1 << uint(bi)
										}
									}
									tm[ti] = m
									anyChild |= m
								}
							}
							triMasks[gi] = tm
							if g.hasBi {
								bm |= anyChild
							}
						}
						biMasks[gi] = bm
					}
				}
			}()
		}
		wg.Wait()

		if biCacheW != nil {
			biCacheW.writeSlice(biScores)
		}
		if triCacheW != nil {
			triCacheW.writeSlice(triScores)
		}

		for gi := range groups {
			g := &groups[gi]
			bm := biMasks[gi]
			if g.hasBi && bm != 0 {
				a, b := int(g.bk>>shift), int(g.bk&idMask)
				ch := cwordGramHash2(wHashes[a], wHashes[b])
				for bi := 0; bi < nb; bi++ {
					if (bm & (1 << uint(bi))) != 0 {
						bkW[bi].writeU64(g.bk)
						bcW[bi].writeI64(g.bc)
						cwSpills[bi].add(ch, g.bc)
					}
				}
			}
			tm := triMasks[gi]
			for ti, tk := range g.tKeys {
				m := tm[ti]
				if m == 0 {
					continue
				}
				tc := g.tCnts[ti]
				a, b, w := int(tk>>(2*shift)), int((tk>>shift)&idMask), int(tk&idMask)
				ch := cwordGramHash3(wHashes[a], wHashes[b], wHashes[w])
				for bi := 0; bi < nb; bi++ {
					if (m & (1 << uint(bi))) != 0 {
						tkW[bi].writeU64(tk)
						tcW[bi].writeI64(tc)
						cwSpills[bi].add(ch, tc)
					}
				}
			}
		}
		groups = groups[:0]
	}

	for biR.ok || triR.ok {
		if biR.ok && (!triR.ok || biR.k <= (triR.k>>shift)) {
			g := group{hasBi: true, bk: biR.k, bc: biR.c, cab: biR.c}
			for triR.ok && (triR.k>>shift) == g.bk {
				g.tKeys = append(g.tKeys, triR.k)
				g.tCnts = append(g.tCnts, triR.c)
				triR.next()
			}
			biR.next()
			groups = append(groups, g)
		} else {
			pref := triR.k >> shift
			a, b := int(pref>>shift), int(pref&idMask)
			cab := int64(0)
			if a == meta.V && b == meta.V {
				cab = meta.N
			}
			g := group{hasBi: false, bk: pref, cab: cab}
			for triR.ok && (triR.k>>shift) == pref {
				g.tKeys = append(g.tKeys, triR.k)
				g.tCnts = append(g.tCnts, triR.c)
				triR.next()
			}
			groups = append(groups, g)
		}
		if len(groups) >= batchG {
			processGroups()
		}
	}
	processGroups()
	biCacheR.close()
	biCacheW.close()
	triCacheR.close()
	triCacheW.close()

	for i, od := range outDirs {
		n2 := bkW[i].close()
		bcW[i].close()
		n3 := tkW[i].close()
		tcW[i].close()
		ncw := cwSpills[i].finalize(filepath.Join(od, "tables_cword", "cwordgram_keys.npy"), filepath.Join(od, "tables_cword", "cwordgram_counts.npy"))
		_ = os.RemoveAll(filepath.Join(scratchDir, fmt.Sprintf("cw_%d", i)))
		fmt.Printf("[prune:cwn] budget[%d] cwn2=%d cwn3=%d cwordgram=%d\n", i, n2, n3, ncw)
	}
}

// ---------------------------------------------------------------- Pair Pass 1 / Pass 2

func scanPairPass1(
	tDir string, meta *wordPruneMeta, mPair *lgbModel,
	scoreVal func(*lgbModel, []float32, float64, int64) float64,
	hp *scoreHist, threads int,
) {
	pkf, pkh := openNpyStream(filepath.Join(tDir, "pair_keys.npy"))
	pcf, _ := openNpyStream(filepath.Join(tDir, "pair_counts.npy"))
	defer pkf.Close()
	defer pcf.Close()

	const chunk = 1_048_576
	kBuf := make([]byte, chunk*8)
	cBuf := make([]byte, chunk*8)
	var pos int64
	for pos < pkh.n {
		take := int(min(int64(chunk), pkh.n-pos))
		_, err := io.ReadFull(pkf, kBuf[:take*8])
		check(err)
		_, err = io.ReadFull(pcf, cBuf[:take*8])
		check(err)
		keys := unsafe.Slice((*uint64)(unsafe.Pointer(&kBuf[0])), take)
		cnts := unsafe.Slice((*int64)(unsafe.Pointer(&cBuf[0])), take)

		locals := make([]scoreHist, threads)
		var wg sync.WaitGroup
		per := (take + threads - 1) / threads
		for w := 0; w < threads; w++ {
			lo := w * per
			hi := min(take, lo+per)
			if lo >= hi {
				continue
			}
			wg.Add(1)
			go func(w, lo, hi int) {
				defer wg.Done()
				var feat [nFeatPair]float32
				lh := &locals[w]
				for i := lo; i < hi; i++ {
					inf := fillPairFeat(meta, int(keys[i]>>shift), int(keys[i]&idMask), cnts[i], feat[:])
					lh.add(scoreVal(mPair, feat[:], inf, cnts[i]))
				}
			}(w, lo, hi)
		}
		wg.Wait()
		for w := range locals {
			hp.merge(&locals[w])
		}
		pos += int64(take)
	}
}

func materializePairPass2(
	tDir string, outDirs []string, scoreCacheDir string, meta *wordPruneMeta, mPair *lgbModel,
	scoreVal func(*lgbModel, []float32, float64, int64) float64,
	rawThresh []map[string]float64, threads int,
) {
	nb := len(outDirs)
	pkW := make([]*npyStreamWriter, nb)
	pcW := make([]*npyStreamWriter, nb)
	for i, od := range outDirs {
		td := filepath.Join(od, "tables")
		pkW[i] = newNpyStreamWriter(filepath.Join(td, "pair_keys.npy"), "<u8")
		pcW[i] = newNpyStreamWriter(filepath.Join(td, "pair_counts.npy"), "<i8")
	}
	pkf, pkh := openNpyStream(filepath.Join(tDir, "pair_keys.npy"))
	pcf, _ := openNpyStream(filepath.Join(tDir, "pair_counts.npy"))
	defer pkf.Close()
	defer pcf.Close()

	pCacheR, pCacheW := openScoreCache(scoreCacheDir, "pair", pkh.n)

	const chunk = 1_048_576
	kBuf := make([]byte, chunk*8)
	cBuf := make([]byte, chunk*8)
	masks := make([]uint8, chunk)
	var scoreBuf []float32
	if pCacheR != nil || pCacheW != nil {
		scoreBuf = make([]float32, chunk)
	}
	var pos int64
	for pos < pkh.n {
		take := int(min(int64(chunk), pkh.n-pos))
		_, err := io.ReadFull(pkf, kBuf[:take*8])
		check(err)
		_, err = io.ReadFull(pcf, cBuf[:take*8])
		check(err)
		keys := unsafe.Slice((*uint64)(unsafe.Pointer(&kBuf[0])), take)
		cnts := unsafe.Slice((*int64)(unsafe.Pointer(&cBuf[0])), take)

		if pCacheR != nil {
			pCacheR.readInto(scoreBuf[:take])
			for i := 0; i < take; i++ {
				sc := float64(scoreBuf[i])
				var m uint8
				for bi := 0; bi < nb; bi++ {
					if sc >= rawThresh[bi]["pair"] {
						m |= 1 << uint(bi)
					}
				}
				masks[i] = m
			}
		} else {
			var wg sync.WaitGroup
			per := (take + threads - 1) / threads
			for w := 0; w < threads; w++ {
				lo := w * per
				hi := min(take, lo+per)
				if lo >= hi {
					continue
				}
				wg.Add(1)
				go func(lo, hi int) {
					defer wg.Done()
					var feat [nFeatPair]float32
					for i := lo; i < hi; i++ {
						inf := fillPairFeat(meta, int(keys[i]>>shift), int(keys[i]&idMask), cnts[i], feat[:])
						scf := float32(scoreVal(mPair, feat[:], inf, cnts[i]))
						if pCacheW != nil {
							scoreBuf[i] = scf
						}
						sc := float64(scf)
						var m uint8
						for bi := 0; bi < nb; bi++ {
							if sc >= rawThresh[bi]["pair"] {
								m |= 1 << uint(bi)
							}
						}
						masks[i] = m
					}
				}(lo, hi)
			}
			wg.Wait()
			if pCacheW != nil {
				pCacheW.writeSlice(scoreBuf[:take])
			}
		}

		for i := 0; i < take; i++ {
			m := masks[i]
			if m == 0 {
				continue
			}
			for bi := 0; bi < nb; bi++ {
				if (m & (1 << uint(bi))) != 0 {
					pkW[bi].writeU64(keys[i])
					pcW[bi].writeI64(cnts[i])
				}
			}
		}
		pos += int64(take)
	}
	pCacheR.close()
	pCacheW.close()
	for i := range outDirs {
		np := pkW[i].close()
		pcW[i].close()
		fmt.Printf("[prune:pair] budget[%d] kept=%d\n", i, np)
	}
}

// ---------------------------------------------------------------- Char (char_rev 辞書順ツリー) Pass 1 / Pass 2

func scanCharPass1(
	charRevDir string, meta *wordPruneMeta, allRunes []rune, c1Cnt []int64,
	mChar *lgbModel, scoreVal func(*lgbModel, []float32, float64, int64) float64,
	hc2, hc3, hc4 *scoreHist, threads int,
) {
	rkf, rkh := openNpyStream(filepath.Join(charRevDir, "char_rev_keys.npy"))
	rcf, _ := openNpyStream(filepath.Join(charRevDir, "char_rev_counts.npy"))
	defer rkf.Close()
	defer rcf.Close()

	cr := newU64I64Stream(rkf, rcf, rkh.n)
	type cRec struct {
		k   uint64
		c   int64
		cp  int64
		ord int
	}
	const batchCap = 524_288
	batch := make([]cRec, 0, batchCap)
	var parentCnt [5]int64

	flush := func() {
		if len(batch) == 0 {
			return
		}
		n := len(batch)
		l2 := make([]scoreHist, threads)
		l3 := make([]scoreHist, threads)
		l4 := make([]scoreHist, threads)
		var wg sync.WaitGroup
		per := (n + threads - 1) / threads
		for w := 0; w < threads; w++ {
			lo := w * per
			hi := min(n, lo+per)
			if lo >= hi {
				continue
			}
			wg.Add(1)
			go func(w, lo, hi int) {
				defer wg.Done()
				var feat [nFeatChar]float32
				var ids [4]uint16
				for i := lo; i < hi; i++ {
					r := batch[i]
					for j := 0; j < r.ord; j++ {
						ids[j] = uint16((r.k >> uint(48-16*j)) & 0xFFFF)
					}
					inf := fillCharFeat(r.ord, ids, allRunes, r.c, r.cp, c1Cnt[ids[r.ord-1]], meta.charTotal, feat[:])
					sc := scoreVal(mChar, feat[:], inf, r.c)
					switch r.ord {
					case 2:
						l2[w].add(sc)
					case 3:
						l3[w].add(sc)
					case 4:
						l4[w].add(sc)
					}
				}
			}(w, lo, hi)
		}
		wg.Wait()
		for w := 0; w < threads; w++ {
			hc2.merge(&l2[w])
			hc3.merge(&l3[w])
			hc4.merge(&l4[w])
		}
		batch = batch[:0]
	}

	for cr.ok {
		ord := charRevOrder(cr.k)
		parentCnt[ord] = cr.c
		if ord >= 2 {
			batch = append(batch, cRec{k: cr.k, c: cr.c, cp: parentCnt[ord-1], ord: ord})
			if len(batch) >= batchCap {
				flush()
			}
		}
		cr.next()
	}
	flush()
}

func materializeCharPass2(
	charRevDir string, outDirs []string, scratchDir, scoreCacheDir string,
	meta *wordPruneMeta, allRunes []rune, c1Cnt []int64,
	mChar *lgbModel, scoreVal func(*lgbModel, []float32, float64, int64) float64,
	rawThresh []map[string]float64, threads int,
) {
	nb := len(outDirs)
	allMask := uint8((1 << uint(nb)) - 1)
	rkW := make([]*npyStreamWriter, nb)
	rcW := make([]*npyStreamWriter, nb)
	chSpills := make([]*hashSpill64, nb)
	for i, od := range outDirs {
		td := filepath.Join(od, "tables")
		rkW[i] = newNpyStreamWriter(filepath.Join(td, "char_rev_keys.npy"), "<u8")
		rcW[i] = newNpyStreamWriter(filepath.Join(td, "char_rev_counts.npy"), "<i8")
		spDir := filepath.Join(scratchDir, fmt.Sprintf("ch_%d", i))
		_ = os.RemoveAll(spDir)
		chSpills[i] = newHashSpill64(spDir, "ch")
	}

	rkf, rkh := openNpyStream(filepath.Join(charRevDir, "char_rev_keys.npy"))
	rcf, _ := openNpyStream(filepath.Join(charRevDir, "char_rev_counts.npy"))
	defer rkf.Close()
	defer rcf.Close()

	cCacheR, cCacheW := openScoreCache(scoreCacheDir, "char", rkh.n)

	// 文字属性事前計算
	nR := len(allRunes)
	rClass := make([]float32, nR)
	rIsBos := make([]float32, nR)
	rIsEos := make([]float32, nR)
	c1Log1p := make([]float32, len(c1Cnt))
	c1Bo := make([]float64, len(c1Cnt))
	for i, r := range allRunes {
		rClass[i] = runeScriptClass(r)
		if r == bosChar {
			rIsBos[i] = 1
		}
		if r == eosChar {
			rIsEos[i] = 1
		}
	}
	for i, c1 := range c1Cnt {
		fc1 := float64(max(c1, 1))
		c1Log1p[i] = float32(math.Log1p(fc1))
		c1Bo[i] = backoff + math.Log(fc1/meta.charTotal)
	}
	thC := [5][]float64{}
	for ord, tk := range map[int]string{2: "c2", 3: "c3", 4: "c4"} {
		thC[ord] = make([]float64, nb)
		for bi := 0; bi < nb; bi++ {
			thC[ord][bi] = rawThresh[bi][tk]
		}
	}

	cr := newU64I64Stream(rkf, rcf, rkh.n)

	type subRec struct {
		k      uint64
		c      int64
		cp     int64
		ord    int
		parent int // サブツリー内での親インデックス (-1 はルート c1)
	}
	sub := make([]subRec, 0, 65536)

	flushSubtree := func() {
		if len(sub) == 0 {
			return
		}
		n := len(sub)
		masks := make([]uint8, n)
		var scores []float32
		if cCacheR != nil {
			scores = make([]float32, n)
			cCacheR.readInto(scores)
			for i := 0; i < n; i++ {
				r := sub[i]
				if r.ord == 1 {
					masks[i] = allMask
					continue
				}
				sc := float64(scores[i])
				ths := thC[r.ord]
				var m uint8
				for bi := 0; bi < nb; bi++ {
					if sc >= ths[bi] {
						m |= 1 << uint(bi)
					}
				}
				masks[i] = m
			}
		} else {
			if cCacheW != nil {
				scores = make([]float32, n)
			}
			// 動的ワークスティーリング並列スコアリング
			var wg sync.WaitGroup
			var nextI atomic.Int64
			const chunkC = 256
			nW := min(threads, n)
			for w := 0; w < nW; w++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					var feat [nFeatChar]float32
					for {
						lo := int(nextI.Add(chunkC) - chunkC)
						if lo >= n {
							return
						}
						hi := min(n, lo+chunkC)
						for i := lo; i < hi; i++ {
							r := sub[i]
							if r.ord == 1 {
								masks[i] = allMask
								continue
							}
							idFirst := uint16((r.k >> 48) & 0xFFFF)
							idPrev := uint16((r.k >> uint(48-16*(r.ord-2))) & 0xFFFF)
							idLast := uint16((r.k >> uint(48-16*(r.ord-1))) & 0xFFFF)
							fc := float64(r.c)
							fcp := float64(max(r.cp, max(r.c, 1)))
							logP := math.Log(min(fc, fcp) / fcp)
							boDiv := fc * math.Abs(logP-c1Bo[idLast])
							cPrev := rClass[idPrev]
							cLast := rClass[idLast]
							feat[0] = float32(r.ord)
							feat[1] = float32(math.Log1p(fc))
							feat[2] = float32(math.Log1p(fcp))
							feat[3] = c1Log1p[idLast]
							feat[4] = rIsBos[idFirst]
							feat[5] = rIsEos[idLast]
							feat[6] = rClass[idFirst]
							feat[7] = cLast
							feat[8] = cPrev
							if cPrev == cLast {
								feat[9] = 1
							} else {
								feat[9] = 0
							}
							feat[10] = float32(logP)
							feat[11] = float32(math.Log1p(boDiv))
							scf := float32(scoreVal(mChar, feat[:], max(boDiv, 1e-6), r.c))
							if cCacheW != nil {
								scores[i] = scf
							}
							sc := float64(scf)
							ths := thC[r.ord]
							var m uint8
							for bi := 0; bi < nb; bi++ {
								if sc >= ths[bi] {
									m |= 1 << uint(bi)
								}
							}
							masks[i] = m
						}
					}
				}()
			}
			wg.Wait()
			if cCacheW != nil {
				cCacheW.writeSlice(scores)
			}
		}

		// ボトムアップ Prefix Closure (サブツリーは先行順なので後ろから親へ OR 伝播するだけで O(N) 厳密成立!)
		for i := n - 1; i >= 0; i-- {
			p := sub[i].parent
			if p >= 0 && masks[i] != 0 {
				masks[p] |= masks[i]
			}
		}

		// 出力 + char_keys ハッシュスピル同期
		var codesBuf [4]uint64
		for i, r := range sub {
			m := masks[i]
			if m == 0 {
				continue
			}
			for j := 0; j < r.ord; j++ {
				id := uint16((r.k >> uint(48-16*j)) & 0xFFFF)
				codesBuf[j] = uint64(allRunes[id])
			}
			ch := charHash(codesBuf[:r.ord])
			for bi := 0; bi < nb; bi++ {
				if (m & (1 << uint(bi))) != 0 {
					rkW[bi].writeU64(r.k)
					rcW[bi].writeI64(r.c)
					chSpills[bi].add(ch, r.c)
				}
			}
		}
		sub = sub[:0]
	}

	var curC1 uint16
	var stackIdx [5]int
	var stackCnt [5]int64
	for i := range stackIdx {
		stackIdx[i] = -1
	}

	for cr.ok {
		c1 := uint16((cr.k >> 48) & 0xFFFF)
		if len(sub) > 0 && c1 != curC1 {
			flushSubtree()
			for i := range stackIdx {
				stackIdx[i] = -1
				stackCnt[i] = 0
			}
		}
		curC1 = c1
		ord := charRevOrder(cr.k)
		pIdx := -1
		var pCnt int64
		if ord >= 2 {
			pIdx = stackIdx[ord-1]
			pCnt = stackCnt[ord-1]
		}
		idx := len(sub)
		sub = append(sub, subRec{k: cr.k, c: cr.c, cp: pCnt, ord: ord, parent: pIdx})
		stackIdx[ord] = idx
		stackCnt[ord] = cr.c
		cr.next()
	}
	flushSubtree()
	cCacheR.close()
	cCacheW.close()

	for i, od := range outDirs {
		nr := rkW[i].close()
		rcW[i].close()
		nc := chSpills[i].finalize(filepath.Join(od, "tables", "char_keys.npy"), filepath.Join(od, "tables", "char_counts.npy"))
		_ = os.RemoveAll(filepath.Join(scratchDir, fmt.Sprintf("ch_%d", i)))
		fmt.Printf("[prune:char] budget[%d] char_rev=%d char_hash=%d\n", i, nr, nc)
	}
}
