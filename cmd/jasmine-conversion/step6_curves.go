package main

// step6_curves.go: Step 6 非線形サイズ-精度カーブ測定および Optuna 容量再配分用ツール群。
// - prune-info-curves (-method info|meta|count):
//     フルコーパス (bigram/trigram, cwn2/cwn3, pair, char_rev, w2v) を 1 パス走査し、
//     Prefix Closure 込みの厳密な有効スコア (effScore) に基づく 4096 ビン対数ヒストグラム
//     (各しきい値 T に対する実 pack バイト数 log11 / nf4 / int8) を構築すると同時に、
//     保存済みミニキャッシュ (exp_fw2_cache_yomi4b) の全キーへ厳密な effScore 配列を付与する。
// - applyMiniCacheFilter:
//     features -load-cache 実行時、-filter-scores / -filter-thresh 指定により RAM 上で
//     任意の 5 テーブルしきい値 (B_wng, B_cwn, B_pmi, B_chr, B_w2v) を <1 秒で適用する。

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
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"
)

// ---------------------------------------------------------------- info スコア純粋計算 (prune_stream.go と完全一致)

func infoBigram(m *wordPruneMeta, a, b int, c int64) float64 {
	fc := float64(c)
	ua := float64(max(m.uni[a], 1))
	ub := float64(max(m.uni[b], 1))
	logP := math.Log(min(fc, ua) / ua)
	bo := backoff + math.Log(ub/m.tokens)
	return max(fc*math.Abs(logP-bo), 1e-6)
}

func infoTrigram(m *wordPruneMeta, w int, c, cab int64) float64 {
	fc := float64(c)
	fcab := float64(max(cab, max(c, 1)))
	uw := float64(max(m.uni[w], 1))
	logP := math.Log(min(fc, fcab) / fcab)
	bo := backoff + math.Log(uw/m.tokens)
	return max(fc*math.Abs(logP-bo), 1e-6)
}

func infoPair(m *wordPruneMeta, a, b int, c int64) float64 {
	fc := float64(c)
	dfa := float64(max(m.df[a], 1))
	dfb := float64(max(m.df[b], 1))
	pmi := math.Log(fc * float64(m.N) / (dfa * dfb))
	return max(fc*math.Abs(pmi), 1e-6)
}

func infoChar(c, cParent, c1Last int64, charTotal float64) float64 {
	fc := float64(c)
	fcp := float64(max(cParent, max(c, 1)))
	fc1 := float64(max(c1Last, 1))
	logP := math.Log(min(fc, fcp) / fcp)
	bo := backoff + math.Log(fc1/charTotal)
	return max(fc*math.Abs(logP-bo), 1e-6)
}

func metaScorePredict(m *lgbModel, feat []float32) float64 {
	p := m.predictFast(feat)
	var sc float64
	if m.expLink {
		if p < -23.0 {
			p = -23.0
		} else if p > 34.0 {
			p = 34.0
		}
		sc = math.Exp(p)
	} else {
		if p < 0 {
			p = 0
		}
		sc = math.Expm1(p) + 1e-6
	}
	if m.purity != nil {
		z := m.purity.predictFast(feat)
		prob := 1.0 / (1.0 + math.Exp(-z))
		mult := 2.0*prob - 1.0
		if mult < m.purityEps {
			mult = m.purityEps
		}
		sc *= mult
	}
	return sc
}

// ---------------------------------------------------------------- 有効スコア対数ヒストグラム + Bloom + Atomic Max

type effHist struct {
	Cnt   [histBins]int64 `json:"cnt"`
	Bytes [histBins]int64 `json:"bytes"`
}

func (h *effHist) add(v float64, byteSz int64) {
	if v < 1e-10 {
		v = 1e-10
	}
	b := histBinOf(v)
	h.Cnt[b]++
	h.Bytes[b] += byteSz
}

func (h *effHist) merge(o *effHist) {
	for i := 0; i < histBins; i++ {
		h.Cnt[i] += o.Cnt[i]
		h.Bytes[i] += o.Bytes[i]
	}
}

func (h *effHist) totalBytes() int64 {
	var s int64
	for _, b := range h.Bytes {
		s += b
	}
	return s
}

func (h *effHist) totalCount() int64 {
	var s int64
	for _, c := range h.Cnt {
		s += c
	}
	return s
}

// 32 MiB Bloom フィルタ (2^28 bit) で非キャッシュキーの二分探索を 95%+ スキップ
const bloomBits = 1 << 28
const bloomMask = bloomBits - 1

type bloomU64 struct {
	bits []uint64
}

func newBloomU64(keys []uint64) *bloomU64 {
	b := &bloomU64{bits: make([]uint64, bloomBits>>6)}
	for _, k := range keys {
		h := (k ^ (k >> 28) ^ (k >> 44)) & bloomMask
		b.bits[h>>6] |= 1 << (h & 63)
	}
	return b
}

func (b *bloomU64) mayContain(k uint64) bool {
	h := (k ^ (k >> 28) ^ (k >> 44)) & bloomMask
	return (b.bits[h>>6] & (1 << (h & 63))) != 0
}

func atomicMaxF32(dst *uint32, val float32) {
	vb := math.Float32bits(val)
	for {
		old := atomic.LoadUint32(dst)
		if math.Float32frombits(old) >= val {
			return
		}
		if atomic.CompareAndSwapUint32(dst, old, vb) {
			return
		}
	}
}

func initEffBits(n int, initVal float32) []uint32 {
	out := make([]uint32, n)
	b := math.Float32bits(initVal)
	for i := range out {
		out[i] = b
	}
	return out
}

func bitsToF32Slice(bits []uint32) []float32 {
	out := make([]float32, len(bits))
	for i, b := range bits {
		out[i] = math.Float32frombits(b)
	}
	return out
}

func countMatchedEff(arr []float32) int {
	n := 0
	for _, v := range arr {
		if v >= 0 {
			n++
		}
	}
	return n
}

// ---------------------------------------------------------------- cmdPruneInfoCurves

func cmdPruneInfoCurves(args []string) {
	fs := flag.NewFlagSet("prune-info-curves", flag.ExitOnError)
	cDir := fs.String("corpus", corpusDir(), "対象フルコーパスフォルダ")
	charRevDir := fs.String("char-rev-dir", "", "char_rev_{keys,counts}.npy フォルダ")
	cwnIDDir := fs.String("cwn-id-dir", "", "21-bit 語 ID cwn フォルダ")
	revDict := fs.String("rev-dict", "", "rev_dict.bin パス (method=meta 時使用)")
	method := fs.String("method", "info", "枝刈り手法: info | meta | ensemble | count")
	metaDir := fs.String("meta-models", "", "method=meta/ensemble 時の LightGBM モデルフォルダ")
	scoreCacheDir := fs.String("score-cache", "", "事前計算済み meta スコアキャッシュフォルダ (w2/w3/cw2/cw3/char_scores.f32)")
	cacheDir := fs.String("cache", "", "保存済みミニキャッシュフォルダ")
	outDir := fs.String("out", "", "出力フォルダ")
	countMode := fs.String("count-mode", "log11", "カウント圧縮方式 (バイト単価算定用): log11 | log8")
	tablesFlag := fs.String("tables", "all", "生成対象テーブルをカンマ区切りで明示指定 (all または w2v,wng,cwn,pmi,chr の任意組合せ。指定分は毎回新規計算)")
	threads := fs.Int("threads", runtime.NumCPU(), "並列数")
	check(fs.Parse(args))
	requireFlag(fs, "char-rev-dir", *charRevDir)
	requireFlag(fs, "cwn-id-dir", *cwnIDDir)
	requireFlag(fs, "cache", *cacheDir)
	requireFlag(fs, "out", *outDir)

	if *method != "info" && *method != "meta" && *method != "ensemble" && *method != "count" {
		panic("unknown -method: " + *method)
	}

	wantTbl := map[string]bool{}
	validTbls := map[string]bool{"w2v": true, "wng": true, "cwn": true, "pmi": true, "chr": true}
	if strings.TrimSpace(*tablesFlag) == "" || strings.EqualFold(strings.TrimSpace(*tablesFlag), "all") {
		for k := range validTbls {
			wantTbl[k] = true
		}
	} else {
		for _, tok := range strings.Split(*tablesFlag, ",") {
			t := strings.TrimSpace(strings.ToLower(tok))
			if t == "" {
				continue
			}
			if !validTbls[t] {
				panic("unknown table in -tables: " + t + " (allowed: w2v,wng,cwn,pmi,chr or all)")
			}
			wantTbl[t] = true
		}
	}

	t0 := time.Now()
	check(os.MkdirAll(*outDir, 0o755))

	// meta / ensemble は rev_dict と 7 メタモデルをロード (score-cache 利用時はモデル未指定も許容)
	rdPath := ""
	var mBi, mTri, mPair, mChar, mW2V, mCw2, mCw3 *lgbModel
	if (*method == "meta" || *method == "ensemble") && *metaDir != "" {
		rdPath = *revDict
		mBi = loadLGBM(filepath.Join(*metaDir, "meta_bigram.txt"))
		mBi.remapFeatures(bigramFeatNames)
		mTri = loadLGBM(filepath.Join(*metaDir, "meta_trigram.txt"))
		mTri.remapFeatures(trigramFeatNames)
		mCw2 = loadLGBM(filepath.Join(*metaDir, "meta_cwn2.txt"))
		mCw2.remapFeatures(bigramFeatNames)
		mCw3 = loadLGBM(filepath.Join(*metaDir, "meta_cwn3.txt"))
		mCw3.remapFeatures(trigramFeatNames)
		mPair = loadLGBM(filepath.Join(*metaDir, "meta_pair.txt"))
		mPair.remapFeatures(pairFeatNames)
		mChar = loadLGBM(filepath.Join(*metaDir, "meta_char.txt"))
		mChar.remapFeatures(charFeatNames)
		mW2V = loadLGBM(filepath.Join(*metaDir, "meta_w2v.txt"))
		mW2V.remapFeatures(w2vFeatNames)
	} else if (*method == "meta" || *method == "ensemble") && *scoreCacheDir == "" {
		panic("-meta-models (or -score-cache) is required when -method=meta|ensemble")
	}
	meta := loadWordPruneMeta(*cDir, rdPath)
	tDir := filepath.Join(*cDir, "tables")
	sDir := filepath.Join(*cDir, "stats")

	c23ByteSz := int64(8)
	c4ByteSz := int64(4)
	if *countMode == "log8" {
		c23ByteSz = 7
		c4ByteSz = 3
	}

	// ミニキャッシュのキーを読み込み
	biCacheK := asSlice[uint64](readNpy(filepath.Join(*cacheDir, "bi_keys.npy")), "<u8")
	pairCacheK := asSlice[uint64](readNpy(filepath.Join(*cacheDir, "pair_keys.npy")), "<u8")
	wordCacheK := asSlice[uint64](readNpy(filepath.Join(*cacheDir, "word_keys.npy")), "<u8")
	charCacheK := asSlice[uint64](readNpy(filepath.Join(*cacheDir, "char_keys.npy")), "<u8")
	cwordCacheK := asSlice[uint64](readNpy(filepath.Join(*cacheDir, "cword_keys.npy")), "<u8")

	biEffBits := initEffBits(len(biCacheK), -1.0)
	pairEffBits := initEffBits(len(pairCacheK), -1.0)
	wordEffBits := initEffBits(len(wordCacheK), -1.0)
	charEffBits := initEffBits(len(charCacheK), -1.0)
	cwordEffBits := initEffBits(len(cwordCacheK), -1.0)

	// char / cword の 1-gram は固定オーバーヘッド (絶対に枝刈りしない) -> eff = +1e30
	char1Set := buildChar1KeySet(tDir)
	for _, w := range meta.words {
		for _, r := range w {
			char1Set[charHash([]uint64{uint64(r)})] = true
		}
	}
	c1Marked := 0
	for i, k := range charCacheK {
		if char1Set[k] {
			charEffBits[i] = math.Float32bits(1e30)
			c1Marked++
		}
	}
	cw1Set := buildCword1KeySet(meta.words)
	cw1Marked := 0
	for i, k := range cwordCacheK {
		if cw1Set[k] {
			cwordEffBits[i] = math.Float32bits(1e30)
			cw1Marked++
		}
	}
	fmt.Printf("[step6:%s] loaded cache keys (bi=%d pair=%d word=%d char=%d[c1=%d] cword=%d[cw1=%d]) %.1fs\n",
		*method, len(biCacheK), len(pairCacheK), len(wordCacheK), len(charCacheK), c1Marked, len(cwordCacheK), cw1Marked, time.Since(t0).Seconds())

	hists := map[string]*effHist{
		"wng": {}, "w2": {}, "w3": {},
		"cwn": {}, "cw2": {}, "cw3": {},
		"pmi": {},
		"chr": {}, "c2": {}, "c3": {}, "c4": {},
		"w2v": {},
	}

	saveCkpt := func(name string, keys []string) {
		sub := make(map[string]*effHist, len(keys))
		for _, k := range keys {
			sub[k] = hists[k]
		}
		b, err := json.Marshal(sub)
		check(err)
		p := filepath.Join(*outDir, "ckpt_"+name+".json")
		check(os.WriteFile(p+".tmp", b, 0o644))
		check(os.Rename(p+".tmp", p))
	}

	// ---- (1) W2V ----
	if wantTbl["w2v"] {
		var w2vEff []float32
		if *method == "meta" || *method == "ensemble" {
			// prune_stream.go Pass 1 と同一: vectors_out.tsv も読み込んで 12 列すべて計算 (ゼロ埋め歪み防止)
			vIn, vw := loadVectorsOpt(filepath.Join(sDir, "vectors.tsv"), 0, nil, nil)
			var vOut *Vectors
			if fileExists(filepath.Join(sDir, "vectors_out.tsv")) {
				vOut, _ = loadVectorsOpt(filepath.Join(sDir, "vectors_out.tsv"), len(vw), vIn.index, vw)
			}
			w2vEff = make([]float32, len(vw))
			dim := vIn.dim
			var feat [nFeatW2V]float32
			for r, w := range vw {
				wi, ok := meta.wordID[w]
				if !ok {
					w2vEff[r] = 1e-6
					hists["w2v"].add(1e-6, 1)
					continue
				}
				inRow := vIn.mat[r*dim : (r+1)*dim]
				var outRow []float32
				if vOut != nil {
					outRow = vOut.mat[r*dim : (r+1)*dim]
				}
				inf := fillW2VFeat(meta, int(wi), inRow, outRow, feat[:])
				sc := metaScorePredict(mW2V, feat[:])
				if *method == "ensemble" {
					sc = math.Sqrt(max(inf, 1e-6) * sc)
				}
				w2vEff[r] = float32(sc)
				hists["w2v"].add(sc, 1)
			}
			vIn, vOut = nil, nil
			runtime.GC()
		} else {
			vf, err := os.Open(filepath.Join(sDir, "vectors.tsv"))
			check(err)
			sc := bufio.NewScanner(vf)
			sc.Buffer(make([]byte, 1<<20), 1<<24)
			w2vEff = make([]float32, 0, 1_500_000)
			for sc.Scan() {
				line := sc.Text()
				tab := 0
				for tab < len(line) && line[tab] != '\t' {
					tab++
				}
				w := line[:tab]
				var s float64
				if wi, ok := meta.wordID[w]; ok {
					s = max(float64(meta.uni[wi]), 1.0)
				} else {
					s = 1.0
				}
				w2vEff = append(w2vEff, float32(s))
				hists["w2v"].add(s, 1)
			}
			check(sc.Err())
			check(vf.Close())
		}
		writeNpy(filepath.Join(*outDir, "w2v_eff.npy"), "<f4", w2vEff)
		saveCkpt("w2v", []string{"w2v"})
		fmt.Printf("[step6:%s] w2v words=%d (written) %.1fs\n", *method, len(w2vEff), time.Since(t0).Seconds())
	}

	// ---- (2) Word N-gram (bigram + trigram、Prefix Closure 込み effScore) ----
	if wantTbl["wng"] {
		biBloom := newBloomU64(biCacheK)
		wordBloom := newBloomU64(wordCacheK)
		scanWordEffCurves(tDir, "bigram", "trigram", meta, *method, mBi, mTri, *scoreCacheDir, "w2", "w3", false, nil,
			biCacheK, biBloom, biEffBits,
			wordCacheK, wordBloom, wordEffBits,
			hists["wng"], hists["w2"], hists["w3"], *threads)
		biBloom, wordBloom = nil, nil
		writeNpy(filepath.Join(*outDir, "bi_eff.npy"), "<f4", bitsToF32Slice(biEffBits))
		writeNpy(filepath.Join(*outDir, "word_eff.npy"), "<f4", bitsToF32Slice(wordEffBits))
		saveCkpt("wng", []string{"wng", "w2", "w3"})
		runtime.GC()
		fmt.Printf("[step6:%s] wng w2=%d(%.1fMB) w3=%d(%.1fMB) tot=%.1fMB (written) %.1fs\n",
			*method,
			hists["w2"].totalCount(), float64(hists["w2"].totalBytes())/1e6,
			hists["w3"].totalCount(), float64(hists["w3"].totalBytes())/1e6,
			float64(hists["wng"].totalBytes())/1e6, time.Since(t0).Seconds())
	}

	// ---- (3) CWord N-gram (cwn2 + cwn3、Prefix Closure 込み effScore) ----
	if wantTbl["cwn"] {
		wHashes := buildWordCwordHashes(meta)
		cwordBloom := newBloomU64(cwordCacheK)
		scanWordEffCurves(*cwnIDDir, "cwn2", "cwn3", meta, *method, mCw2, mCw3, *scoreCacheDir, "cw2", "cw3", true, wHashes,
			nil, nil, nil,
			cwordCacheK, cwordBloom, cwordEffBits,
			hists["cwn"], hists["cw2"], hists["cw3"], *threads)
		cwordBloom = nil
		writeNpy(filepath.Join(*outDir, "cword_eff.npy"), "<f4", bitsToF32Slice(cwordEffBits))
		saveCkpt("cwn", []string{"cwn", "cw2", "cw3"})
		runtime.GC()
		fmt.Printf("[step6:%s] cwn cw2=%d(%.1fMB) cw3=%d(%.1fMB) tot=%.1fMB (written) %.1fs\n",
			*method,
			hists["cw2"].totalCount(), float64(hists["cw2"].totalBytes())/1e6,
			hists["cw3"].totalCount(), float64(hists["cw3"].totalBytes())/1e6,
			float64(hists["cwn"].totalBytes())/1e6, time.Since(t0).Seconds())
	}

	// ---- (4) Pair (PMI) ----
	if wantTbl["pmi"] {
		pairBloom := newBloomU64(pairCacheK)
		scanPairEffCurves(tDir, meta, *method, mPair, pairCacheK, pairBloom, pairEffBits, hists["pmi"], *threads)
		pairBloom = nil
		writeNpy(filepath.Join(*outDir, "pair_eff.npy"), "<f4", bitsToF32Slice(pairEffBits))
		saveCkpt("pmi", []string{"pmi"})
		runtime.GC()
		fmt.Printf("[step6:%s] pmi pair=%d(%.1fMB) (written) %.1fs\n",
			*method, hists["pmi"].totalCount(), float64(hists["pmi"].totalBytes())/1e6, time.Since(t0).Seconds())
	}

	// ---- (5) Char (char_rev、ボトムアップ Prefix Closure 込み effScore) ----
	if wantTbl["chr"] {
		cm := loadCharIDMapper(filepath.Join(tDir, "chars_map.bin"))
		allRunes := cm.snapshotRunes()
		ckFull := asSlice[uint64](mmapNpy(filepath.Join(tDir, "char_keys.npy")), "<u8")
		ccFull := readCountsI64(filepath.Join(tDir, "char_counts.npy"))
		c1Cnt := make([]int64, len(allRunes))
		for id, r := range allRunes {
			if id > 0 {
				c1Cnt[id] = lookup(ckFull, ccFull, charHash([]uint64{uint64(r)}))
			}
		}
		ckFull, ccFull = nil, nil
		charBloom := newBloomU64(charCacheK)
		scanCharEffCurves(*charRevDir, meta, *method, mChar, *scoreCacheDir, allRunes, c1Cnt, c23ByteSz, c4ByteSz,
			charCacheK, charBloom, charEffBits,
			hists["chr"], hists["c2"], hists["c3"], hists["c4"], *threads)
		charBloom = nil
		writeNpy(filepath.Join(*outDir, "char_eff.npy"), "<f4", bitsToF32Slice(charEffBits))
		saveCkpt("chr", []string{"chr", "c2", "c3", "c4"})
		runtime.GC()
		fmt.Printf("[step6:%s] chr c2=%d(%.1fMB) c3=%d(%.1fMB) c4=%d(%.1fMB) tot=%.1fMB (written) %.1fs\n",
			*method,
			hists["c2"].totalCount(), float64(hists["c2"].totalBytes())/1e6,
			hists["c3"].totalCount(), float64(hists["c3"].totalBytes())/1e6,
			hists["c4"].totalCount(), float64(hists["c4"].totalBytes())/1e6,
			float64(hists["chr"].totalBytes())/1e6, time.Since(t0).Seconds())
	}

	// 全 5 テーブルの書き出しファイルが揃っている場合のみ curves_meta.json を最新状態で合成保存
	tblCkpts := []struct {
		name string
		keys []string
		reqs []string
	}{
		{"w2v", []string{"w2v"}, []string{"w2v_eff.npy"}},
		{"wng", []string{"wng", "w2", "w3"}, []string{"bi_eff.npy", "word_eff.npy"}},
		{"cwn", []string{"cwn", "cw2", "cw3"}, []string{"cword_eff.npy"}},
		{"pmi", []string{"pmi"}, []string{"pair_eff.npy"}},
		{"chr", []string{"chr", "c2", "c3", "c4"}, []string{"char_eff.npy"}},
	}
	allReady := true
	for _, tc := range tblCkpts {
		if wantTbl[tc.name] {
			continue
		}
		p := filepath.Join(*outDir, "ckpt_"+tc.name+".json")
		ok := fileExists(p)
		for _, rf := range tc.reqs {
			if !fileExists(filepath.Join(*outDir, rf)) {
				ok = false
			}
		}
		if !ok {
			allReady = false
			continue
		}
		b, err := os.ReadFile(p)
		check(err)
		sub := make(map[string]*effHist, len(tc.keys))
		check(json.Unmarshal(b, &sub))
		for _, k := range tc.keys {
			if sub[k] == nil {
				allReady = false
			} else {
				hists[k] = sub[k]
			}
		}
	}
	if !allReady {
		fmt.Printf("[step6:%s] partial tables (%s) written to %s (%.1fs)\n", *method, *tablesFlag, *outDir, time.Since(t0).Seconds())
		return
	}

	// 保存済みミニキャッシュ有効スコア配列からマッチ率を集計
	biEff := asSlice[float32](readNpy(filepath.Join(*outDir, "bi_eff.npy")), "<f4")
	pairEff := asSlice[float32](readNpy(filepath.Join(*outDir, "pair_eff.npy")), "<f4")
	wordEff := asSlice[float32](readNpy(filepath.Join(*outDir, "word_eff.npy")), "<f4")
	charEff := asSlice[float32](readNpy(filepath.Join(*outDir, "char_eff.npy")), "<f4")
	cwordEff := asSlice[float32](readNpy(filepath.Join(*outDir, "cword_eff.npy")), "<f4")

	matchStats := map[string]any{
		"bi":    fmt.Sprintf("%d/%d (%.2f%%)", countMatchedEff(biEff), len(biEff), 100*float64(countMatchedEff(biEff))/max(float64(len(biEff)), 1)),
		"pair":  fmt.Sprintf("%d/%d (%.2f%%)", countMatchedEff(pairEff), len(pairEff), 100*float64(countMatchedEff(pairEff))/max(float64(len(pairEff)), 1)),
		"word":  fmt.Sprintf("%d/%d (%.2f%%)", countMatchedEff(wordEff), len(wordEff), 100*float64(countMatchedEff(wordEff))/max(float64(len(wordEff)), 1)),
		"char":  fmt.Sprintf("%d/%d (%.2f%%)", countMatchedEff(charEff), len(charEff), 100*float64(countMatchedEff(charEff))/max(float64(len(charEff)), 1)),
		"cword": fmt.Sprintf("%d/%d (%.2f%%)", countMatchedEff(cwordEff), len(cwordEff), 100*float64(countMatchedEff(cwordEff))/max(float64(len(cwordEff)), 1)),
	}
	fmt.Printf("[step6:%s] cache match rates: %v\n", *method, matchStats)

	// ヒストグラムメタ保存
	metaOut := map[string]any{
		"method":               *method,
		"count_mode":           *countMode,
		"hist_bins":            histBins,
		"hist_min":             histMin,
		"hist_max":             histMax,
		"fixed_overhead_bytes": int64(133_520_000), // 実 pack_report.json 実測 133.52 MB
		"w2v_bytes_per_entry":  map[string]int64{"nf4": 132, "int8": 260},
		"match_stats":          matchStats,
		"hists":                hists,
		"elapsed_s":            time.Since(t0).Seconds(),
	}
	mb, err := json.Marshal(metaOut)
	check(err)
	check(os.WriteFile(filepath.Join(*outDir, "curves_meta.json"), mb, 0o644))
	fmt.Printf("[step6:%s] DONE %s (%.1fs)\n", *method, *outDir, time.Since(t0).Seconds())
}

func openScoreCacheReadOnly(cacheDir, name string, expectN int64) *scoreCacheReader {
	if cacheDir == "" || expectN <= 0 {
		return nil
	}
	dst := filepath.Join(cacheDir, name+"_scores.f32")
	fi, err := os.Stat(dst)
	if err != nil || fi.IsDir() || fi.Size() != expectN*4 {
		return nil
	}
	f, err := os.Open(dst)
	check(err)
	fmt.Printf("[score-cache:RO-HIT] %s (n=%d, %.2fGB)\n", dst, expectN, float64(fi.Size())/1e9)
	return &scoreCacheReader{
		f:      f,
		r:      bufio.NewReaderSize(f, 8<<20),
		path:   dst,
		expect: expectN,
	}
}

func scanWordEffCurves(
	dir, biPrefix, triPrefix string, meta *wordPruneMeta,
	method string, mBi, mTri *lgbModel, scoreCacheDir, biCacheName, triCacheName string, isCword bool, wHashes []uint64,
	biCacheK []uint64, biBloom *bloomU64, biEffBits []uint32,
	hashCacheK []uint64, hashBloom *bloomU64, hashEffBits []uint32,
	hAll, h2, h3 *effHist, threads int,
) {
	bkf, bkh := openNpyStream(filepath.Join(dir, biPrefix+"_keys.npy"))
	bcf, _ := openNpyStream(filepath.Join(dir, biPrefix+"_counts.npy"))
	tkf, tkh := openNpyStream(filepath.Join(dir, triPrefix+"_keys.npy"))
	tcf, _ := openNpyStream(filepath.Join(dir, triPrefix+"_counts.npy"))
	defer bkf.Close()
	defer bcf.Close()
	defer tkf.Close()
	defer tcf.Close()

	var biScoreR, triScoreR *scoreCacheReader
	if method == "meta" {
		biScoreR = openScoreCacheReadOnly(scoreCacheDir, biCacheName, bkh.n)
		triScoreR = openScoreCacheReadOnly(scoreCacheDir, triCacheName, tkh.n)
	}
	defer biScoreR.close()
	defer triScoreR.close()

	biR := newU64I64Stream(bkf, bcf, bkh.n)
	triR := newU64I64Stream(tkf, tcf, tkh.n)

	type group struct {
		hasBi bool
		bk    uint64
		bc    int64
		bSc   float32
		tKeys []uint64
		tCnts []int64
		tScs  []float32
		cab   int64
	}
	const batchG = 32768
	groups := make([]group, 0, batchG)

	process := func() {
		if len(groups) == 0 {
			return
		}
		n := len(groups)
		lAll := make([]effHist, threads)
		l2 := make([]effHist, threads)
		l3 := make([]effHist, threads)
		var wg sync.WaitGroup
		var nextG atomic.Int64
		const chunkG = 64
		nW := min(threads, n)
		for w := 0; w < nW; w++ {
			wg.Add(1)
			go func(w int) {
				defer wg.Done()
				la, lb, lc := &lAll[w], &l2[w], &l3[w]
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
						maxChildEff := 0.0
						if len(g.tKeys) > 0 {
							var bc int64
							var bfc float64
							var blc float32
							if triScoreR == nil && (method == "meta" || method == "ensemble") {
								tk0 := g.tKeys[0]
								bc, bfc, blc = fillTrigramParent(meta, int(tk0>>(2*shift)), int((tk0>>shift)&idMask), g.cab, tf[:])
							}
							for ti, tk := range g.tKeys {
								tc := g.tCnts[ti]
								wd := int(tk & idMask)
								var sc3 float64
								if triScoreR != nil {
									sc3 = float64(g.tScs[ti])
								} else {
									switch method {
									case "info":
										sc3 = infoTrigram(meta, wd, tc, g.cab)
									case "count":
										sc3 = max(float64(tc), 1.0)
									case "meta":
										fillTrigramChild(meta, wd, tc, bc, bfc, blc, tf[:])
										sc3 = metaScorePredict(mTri, tf[:])
									case "ensemble":
										inf := fillTrigramChild(meta, wd, tc, bc, bfc, blc, tf[:])
										sc3 = math.Sqrt(max(inf, 1e-6) * metaScorePredict(mTri, tf[:]))
									}
								}
								// trigram は 4B、bigram は 8B なので T_tri = T_bi / 2 <=> 2*score(tri) >= T_bi
								eff3 := 2.0 * sc3
								if eff3 > maxChildEff {
									maxChildEff = eff3
								}
								la.add(eff3, 4)
								lc.add(eff3, 4)
								var hk uint64
								if isCword {
									a, b := int(tk>>(2*shift)), int((tk>>shift)&idMask)
									hk = cwordGramHash3(wHashes[a], wHashes[b], wHashes[wd])
								} else {
									a, b := int(tk>>(2*shift)), int((tk>>shift)&idMask)
									hk = wordHash3(a, b, wd)
								}
								if hashBloom.mayContain(hk) {
									if idx := lookupIndexU64(hashCacheK, hk); idx >= 0 {
										atomicMaxF32(&hashEffBits[idx], float32(eff3))
									}
								}
							}
						}
						if g.hasBi {
							a, b := int(g.bk>>shift), int(g.bk&idMask)
							var sc2 float64
							if biScoreR != nil {
								sc2 = float64(g.bSc)
							} else {
								switch method {
								case "info":
									sc2 = infoBigram(meta, a, b, g.bc)
								case "count":
									sc2 = max(float64(g.bc), 1.0)
								case "meta":
									fillBigramFeat(meta, a, b, g.bc, bf[:])
									sc2 = metaScorePredict(mBi, bf[:])
								case "ensemble":
									inf := fillBigramFeat(meta, a, b, g.bc, bf[:])
									sc2 = math.Sqrt(max(inf, 1e-6) * metaScorePredict(mBi, bf[:]))
								}
							}
							eff2 := sc2
							if maxChildEff > eff2 {
								eff2 = maxChildEff
							}
							la.add(eff2, 8)
							lb.add(eff2, 8)
							if biBloom != nil && biBloom.mayContain(g.bk) {
								if idx := lookupIndexU64(biCacheK, g.bk); idx >= 0 {
									atomicMaxF32(&biEffBits[idx], float32(eff2))
								}
							}
							var hk uint64
							if isCword {
								hk = cwordGramHash2(wHashes[a], wHashes[b])
							} else {
								hk = wordHash2(a, b)
							}
							if hashBloom.mayContain(hk) {
								if idx := lookupIndexU64(hashCacheK, hk); idx >= 0 {
									atomicMaxF32(&hashEffBits[idx], float32(eff2))
								}
							}
						}
					}
				}
			}(w)
		}
		wg.Wait()
		for w := 0; w < threads; w++ {
			hAll.merge(&lAll[w])
			h2.merge(&l2[w])
			h3.merge(&l3[w])
		}
		groups = groups[:0]
	}

	for biR.ok || triR.ok {
		if biR.ok && (!triR.ok || biR.k <= (triR.k>>shift)) {
			g := group{hasBi: true, bk: biR.k, bc: biR.c, cab: biR.c}
			if biScoreR != nil {
				g.bSc = biScoreR.readOne()
			}
			for triR.ok && (triR.k>>shift) == g.bk {
				g.tKeys = append(g.tKeys, triR.k)
				g.tCnts = append(g.tCnts, triR.c)
				if triScoreR != nil {
					g.tScs = append(g.tScs, triScoreR.readOne())
				}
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
				if triScoreR != nil {
					g.tScs = append(g.tScs, triScoreR.readOne())
				}
				triR.next()
			}
			groups = append(groups, g)
		}
		if len(groups) >= batchG {
			process()
		}
	}
	process()
}

func scanPairEffCurves(
	tDir string, meta *wordPruneMeta, method string, mPair *lgbModel,
	pairCacheK []uint64, pairBloom *bloomU64, pairEffBits []uint32,
	hp *effHist, threads int,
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

		locals := make([]effHist, threads)
		var wg sync.WaitGroup
		var nextI atomic.Int64
		const chunkP = 4096
		nW := min(threads, take)
		for w := 0; w < nW; w++ {
			wg.Add(1)
			go func(w int) {
				defer wg.Done()
				lh := &locals[w]
				var pf [nFeatPair]float32
				for {
					lo := int(nextI.Add(chunkP) - chunkP)
					if lo >= take {
						return
					}
					hi := min(take, lo+chunkP)
					for i := lo; i < hi; i++ {
						k := keys[i]
						var sc float64
						switch method {
						case "info":
							sc = infoPair(meta, int(k>>shift), int(k&idMask), cnts[i])
						case "count":
							sc = max(float64(cnts[i]), 1.0)
						case "meta":
							fillPairFeat(meta, int(k>>shift), int(k&idMask), cnts[i], pf[:])
							sc = metaScorePredict(mPair, pf[:])
						case "ensemble":
							inf := fillPairFeat(meta, int(k>>shift), int(k&idMask), cnts[i], pf[:])
							sc = math.Sqrt(max(inf, 1e-6) * metaScorePredict(mPair, pf[:]))
						}
						lh.add(sc, 4)
						if pairBloom.mayContain(k) {
							if idx := lookupIndexU64(pairCacheK, k); idx >= 0 {
								atomicMaxF32(&pairEffBits[idx], float32(sc))
							}
						}
					}
				}
			}(w)
		}
		wg.Wait()
		for w := 0; w < threads; w++ {
			hp.merge(&locals[w])
		}
		pos += int64(take)
	}
}

func scanCharEffCurves(
	charRevDir string, meta *wordPruneMeta, method string, mChar *lgbModel, scoreCacheDir string,
	allRunes []rune, c1Cnt []int64,
	c23ByteSz, c4ByteSz int64,
	charCacheK []uint64, charBloom *bloomU64, charEffBits []uint32,
	hAll, hc2, hc3, hc4 *effHist, threads int,
) {
	rkf, rkh := openNpyStream(filepath.Join(charRevDir, "char_rev_keys.npy"))
	rcf, _ := openNpyStream(filepath.Join(charRevDir, "char_rev_counts.npy"))
	defer rkf.Close()
	defer rcf.Close()

	var charScoreR *scoreCacheReader
	if method == "meta" {
		charScoreR = openScoreCacheReadOnly(scoreCacheDir, "char", rkh.n)
	}
	defer charScoreR.close()

	// 文字属性の事前計算 (char 16億エントリで runeScriptClass / Log1p / Log を毎エントリ呼ばない・100% 厳密同値)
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

	cr := newU64I64Stream(rkf, rcf, rkh.n)
	type subRec struct {
		k      uint64
		c      int64
		cp     int64
		ord    int
		parent int
	}
	sub := make([]subRec, 0, 65536)

	flushSubtree := func() {
		if len(sub) == 0 {
			return
		}
		n := len(sub)
		eff := make([]float64, n)
		c4Scale := float64(c23ByteSz) / float64(c4ByteSz)
		var wg sync.WaitGroup
		if charScoreR != nil {
			cachedSc := make([]float32, n)
			charScoreR.readInto(cachedSc)
			for i := 0; i < n; i++ {
				r := sub[i]
				if r.ord < 2 {
					continue
				}
				sc := float64(cachedSc[i])
				if r.ord == 4 {
					sc *= c4Scale
				}
				eff[i] = sc
			}
		} else {
			// 動的ワークスティーリングで各ノードの素のスコアを計算 (c4 は c23/c4 倍して c2/c3 と同一しきい値軸へ正規化)
			var nextI atomic.Int64
			const chunkC = 256
			nW := min(threads, n)
			for w := 0; w < nW; w++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					var cf [nFeatChar]float32
					for {
						lo := int(nextI.Add(chunkC) - chunkC)
						if lo >= n {
							return
						}
						hi := min(n, lo+chunkC)
						for i := lo; i < hi; i++ {
							r := sub[i]
							if r.ord < 2 {
								continue
							}
							var sc float64
							switch method {
							case "info":
								lastID := uint16((r.k >> uint(48-16*(r.ord-1))) & 0xFFFF)
								fc := float64(r.c)
								fcp := float64(max(r.cp, max(r.c, 1)))
								logP := math.Log(min(fc, fcp) / fcp)
								sc = max(fc*math.Abs(logP-c1Bo[lastID]), 1e-6)
							case "count":
								sc = max(float64(r.c), 1.0)
							case "meta", "ensemble":
								idFirst := uint16((r.k >> 48) & 0xFFFF)
								idPrev := uint16((r.k >> uint(48-16*(r.ord-2))) & 0xFFFF)
								idLast := uint16((r.k >> uint(48-16*(r.ord-1))) & 0xFFFF)
								fc := float64(r.c)
								fcp := float64(max(r.cp, max(r.c, 1)))
								logP := math.Log(min(fc, fcp) / fcp)
								boDiv := fc * math.Abs(logP-c1Bo[idLast])
								cPrev := rClass[idPrev]
								cLast := rClass[idLast]
								cf[0] = float32(r.ord)
								cf[1] = float32(math.Log1p(fc))
								cf[2] = float32(math.Log1p(fcp))
								cf[3] = c1Log1p[idLast]
								cf[4] = rIsBos[idFirst]
								cf[5] = rIsEos[idLast]
								cf[6] = rClass[idFirst]
								cf[7] = cLast
								cf[8] = cPrev
								if cPrev == cLast {
									cf[9] = 1
								} else {
									cf[9] = 0
								}
								cf[10] = float32(logP)
								cf[11] = float32(math.Log1p(boDiv))
								if method == "meta" {
									sc = metaScorePredict(mChar, cf[:])
								} else {
									sc = math.Sqrt(max(boDiv, 1e-6) * metaScorePredict(mChar, cf[:]))
								}
							}
							if r.ord == 4 {
								sc *= c4Scale
							}
							eff[i] = sc
						}
					}
				}()
			}
			wg.Wait()
		}

		// ボトムアップ Prefix Closure (先行順のため後ろから親へ max 伝播するだけで O(N) 厳密成立)
		for i := n - 1; i >= 0; i-- {
			p := sub[i].parent
			if p >= 0 && sub[p].ord >= 2 && eff[i] > eff[p] {
				eff[p] = eff[i]
			}
		}

		// ヒストグラム集計 + キャッシュ eff 更新を並列化
		lAll := make([]effHist, threads)
		l2 := make([]effHist, threads)
		l3 := make([]effHist, threads)
		l4 := make([]effHist, threads)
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
				var codesBuf [4]uint64
				la, lb, lc, ld := &lAll[w], &l2[w], &l3[w], &l4[w]
				for i := lo; i < hi; i++ {
					r := sub[i]
					if r.ord < 2 {
						continue
					}
					ev := eff[i]
					switch r.ord {
					case 2:
						la.add(ev, c23ByteSz)
						lb.add(ev, c23ByteSz)
					case 3:
						la.add(ev, c23ByteSz)
						lc.add(ev, c23ByteSz)
					case 4:
						la.add(ev, c4ByteSz)
						ld.add(ev, c4ByteSz)
					}
					for j := 0; j < r.ord; j++ {
						id := uint16((r.k >> uint(48-16*j)) & 0xFFFF)
						codesBuf[j] = uint64(allRunes[id])
					}
					ch := charHash(codesBuf[:r.ord])
					if charBloom.mayContain(ch) {
						if idx := lookupIndexU64(charCacheK, ch); idx >= 0 {
							atomicMaxF32(&charEffBits[idx], float32(ev))
						}
					}
				}
			}(w, lo, hi)
		}
		wg.Wait()
		for w := 0; w < threads; w++ {
			hAll.merge(&lAll[w])
			hc2.merge(&l2[w])
			hc3.merge(&l3[w])
			hc4.merge(&l4[w])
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
}

// ---------------------------------------------------------------- applyMiniCacheFilter (features -load-cache 用)

func filterKeysByEff(keys []uint64, cnts []int64, eff []float32, thresh float64) ([]uint64, []int64) {
	if thresh <= 0 {
		return keys, cnts
	}
	if len(keys) != len(eff) {
		panic(fmt.Sprintf("filterKeysByEff len mismatch: keys=%d eff=%d", len(keys), len(eff)))
	}
	w := 0
	for i := range keys {
		if float64(eff[i]) >= thresh {
			keys[w] = keys[i]
			cnts[w] = cnts[i]
			w++
		}
	}
	return keys[:w], cnts[:w]
}

// applyMiniCacheFilter: 保存済みミニキャッシュに対して、テーブル別の有効スコアしきい値 (JSON) を RAM 上で適用する。
// キー: "wng", "cwn", "pmi", "chr", "w2v"。値 <= 0 は無枝刈り (全保持)、1e29 以上は 2-gram 以上全削除 (1-gram のみ維持)。
func applyMiniCacheFilter(st *Stats, scoreDir, threshJSON string) {
	t0 := time.Now()
	thMap := map[string]float64{}
	check(json.Unmarshal([]byte(threshJSON), &thMap))

	if th, ok := thMap["wng"]; ok && th > 0 {
		biEff := asSlice[float32](readNpy(filepath.Join(scoreDir, "bi_eff.npy")), "<f4")
		origBi := len(st.bk)
		st.bk, st.bc64 = filterKeysByEff(st.bk, st.bc64, biEff, th)
		if st.ng != nil {
			wEff := asSlice[float32](readNpy(filepath.Join(scoreDir, "word_eff.npy")), "<f4")
			origW := len(st.ng.wk)
			st.ng.wk, st.ng.wc64 = filterKeysByEff(st.ng.wk, st.ng.wc64, wEff, th)
			fmt.Printf("[filter:wng] th=%.3f bi=%d/%d word=%d/%d\n", th, len(st.bk), origBi, len(st.ng.wk), origW)
		}
	}
	if th, ok := thMap["pmi"]; ok && th > 0 {
		pEff := asSlice[float32](readNpy(filepath.Join(scoreDir, "pair_eff.npy")), "<f4")
		origP := len(st.pk)
		st.pk, st.pc64 = filterKeysByEff(st.pk, st.pc64, pEff, th)
		fmt.Printf("[filter:pmi] th=%.3f pair=%d/%d\n", th, len(st.pk), origP)
	}
	if th, ok := thMap["chr"]; ok && th > 0 && st.ng != nil {
		cEff := asSlice[float32](readNpy(filepath.Join(scoreDir, "char_eff.npy")), "<f4")
		origC := len(st.ng.ck)
		st.ng.ck, st.ng.cc64 = filterKeysByEff(st.ng.ck, st.ng.cc64, cEff, th)
		fmt.Printf("[filter:chr] th=%.3f char=%d/%d\n", th, len(st.ng.ck), origC)
	}
	if th, ok := thMap["cwn"]; ok && th > 0 && st.cwng != nil {
		cwEff := asSlice[float32](readNpy(filepath.Join(scoreDir, "cword_eff.npy")), "<f4")
		origCw := len(st.cwng.keys)
		st.cwng.keys, st.cwng.counts64 = filterKeysByEff(st.cwng.keys, st.cwng.counts64, cwEff, th)
		fmt.Printf("[filter:cwn] th=%.3f cword=%d/%d\n", th, len(st.cwng.keys), origCw)
	}
	if th, ok := thMap["w2v"]; ok && th > 0 && st.vec != nil {
		vEff := asSlice[float32](readNpy(filepath.Join(scoreDir, "w2v_eff.npy")), "<f4")
		origV := len(st.vec.index)
		for w, r := range st.vec.index {
			orig := r
			if st.vec.origRow != nil {
				orig = int(st.vec.origRow[r])
			}
			if orig < 0 || orig >= len(vEff) || float64(vEff[orig]) < th {
				delete(st.vec.index, w)
			}
		}
		if st.vecOut != nil && st.vecOut.index != nil {
			for w := range st.vecOut.index {
				if _, keep := st.vec.index[w]; !keep {
					delete(st.vecOut.index, w)
				}
			}
		}
		fmt.Printf("[filter:w2v] th=%.3f vecs=%d/%d\n", th, len(st.vec.index), origV)
	}
	fmt.Printf("[filter:done] %.2fs\n", time.Since(t0).Seconds())
}
