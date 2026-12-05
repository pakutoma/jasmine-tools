package main

// meta_v2.go: 真の変換損失寄与 ΔL_e による学習ベース枝刈り (meta_v2) パイプライン。
// - meta-attr:
//     train 限定 (valid ゼロ接触)・100% Out-of-Fold の 155 列リランカー 3 本を使い、
//     各決定点の活性候補 (gold, d0, 予測上位3競合 <= 5候補) が実際にヒットさせたキーを
//     1 キーずつバックオフに落としたときのグループ交差エントロピー損失変化量
//       ΔL_q(e) = -log p_gold(T \ {e}) - (-log p_gold(T))
//     を厳密計測し、pos (max(ΔL,0)合算) / sgn (符号付き合算) / abs (|ΔL|合算) の 3 種を
//     meta_train (80%) / meta_val (20%) 分離で同時記録する。
// - prune-sample-v2:
//     meta-attr の出力とフルコーパス全テーブルを 1 パス走査し、3 種の教師ラベル・
//     生頻度・info スコア付きで 7 テーブルの学習用 npz (meta_v2_ds_*.npz) を生成する。

import (
	"bufio"
	"crypto/md5"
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
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"
)

type attrMask struct {
	record   bool
	hitBi    []uint64
	hitWord  []uint64
	hitChar  []uint64
	hitCword []uint64
	hitPair  []uint64
	hitW2V   []int

	biOn     bool
	biKey    uint64
	wordOn   bool
	wordKey  uint64
	charOn   bool
	charKey  uint64
	cwordOn  bool
	cwordKey uint64
	pairOn   bool
	pairKey  uint64
	w2vRow   int // -1 = off
}

func (m *attrMask) clearKnockout() {
	m.biOn = false
	m.wordOn = false
	m.charOn = false
	m.cwordOn = false
	m.pairOn = false
	m.w2vRow = -1
}

func (m *attrMask) resetHits() {
	m.hitBi = m.hitBi[:0]
	m.hitWord = m.hitWord[:0]
	m.hitChar = m.hitChar[:0]
	m.hitCword = m.hitCword[:0]
	m.hitPair = m.hitPair[:0]
	m.hitW2V = m.hitW2V[:0]
}

func makeMaskedStats(st *Stats, m *attrMask) *Stats {
	ws := &Stats{
		words:        st.words,
		id:           st.id,
		V:            st.V,
		BOS:          st.BOS,
		EOS:          st.EOS,
		uni:          st.uni,
		df:           st.df,
		isContent:    st.isContent,
		bk:           st.bk,
		bc:           st.bc,
		bc64:         st.bc64,
		bkFallback:   st.bkFallback,
		bcFallback:   st.bcFallback,
		bc64Fallback: st.bc64Fallback,
		biQuant:      st.biQuant,
		pk:           st.pk,
		pc:           st.pc,
		pc64:         st.pc64,
		pkFallback:   st.pkFallback,
		pcFallback:   st.pcFallback,
		pc64Fallback: st.pc64Fallback,
		pairQuant:    st.pairQuant,
		prob8Mode:    st.prob8Mode,
		N:            st.N,
		own:          st.own,
		segCost:      st.segCost,
		unkCost:      st.unkCost,
		conn:         st.conn,
		cwSeg:        st.cwSeg,
		mask:         m,
	}
	if st.ng != nil {
		ws.ng = &NGrams{
			st:           ws,
			wk:           st.ng.wk,
			wc:           st.ng.wc,
			wc64:         st.ng.wc64,
			wkFallback:   st.ng.wkFallback,
			wcFallback:   st.ng.wcFallback,
			wc64Fallback: st.ng.wc64Fallback,
			wordQuant:    st.ng.wordQuant,
			ck:           st.ng.ck,
			cc:           st.ng.cc,
			cc64:         st.ng.cc64,
			ckFallback:   st.ng.ckFallback,
			ccFallback:   st.ng.ccFallback,
			cc64Fallback: st.ng.cc64Fallback,
			charQuant:    st.ng.charQuant,
			char1Set:     st.ng.char1Set,
			prob8Mode:    st.ng.prob8Mode,
			charTotal:    st.ng.charTotal,
			tokens:       st.ng.tokens,
			ownSurface:   st.ng.ownSurface,
			wordN:        st.ng.wordN,
			charN:        st.ng.charN,
			wordMaxN:     st.ng.wordMaxN,
			mask:         m,
		}
	}
	if st.cwng != nil {
		ws.cwng = &CWordNGrams{
			keys:             st.cwng.keys,
			counts:           st.cwng.counts,
			counts64:         st.cwng.counts64,
			keysFallback:     st.cwng.keysFallback,
			countsFallback:   st.cwng.countsFallback,
			counts64Fallback: st.cwng.counts64Fallback,
			quant:            st.cwng.quant,
			cword1Set:        st.cwng.cword1Set,
			prob8Mode:        st.cwng.prob8Mode,
			sentences:        st.cwng.sentences,
			total:            st.cwng.total,
			meta:             st.cwng.meta,
			ownWords:         st.cwng.ownWords,
			mask:             m,
		}
	}
	if st.vec != nil {
		ws.vec = &Vectors{
			index: st.vec.index,
			dim:   st.vec.dim,
			mat:   st.vec.mat,
			mask:  m,
		}
	}
	return ws
}

func isHalf0(sid string) bool {
	h := md5.Sum([]byte(sid + "#mhalf"))
	return (h[15] & 1) == 0
}

func easyKeep1In10(sid string, j int) bool {
	h := md5.Sum([]byte(fmt.Sprintf("%s#%d#easy", sid, j)))
	r := 0
	for _, b := range h {
		r = (r*256 + int(b)) % 10
	}
	return r == 0
}

func groupCrossEntropy(scores []float64, gold int) (loss, pGold float64) {
	mx := scores[0]
	for _, s := range scores[1:] {
		if s > mx {
			mx = s
		}
	}
	var sumExp float64
	for _, s := range scores {
		sumExp += math.Exp(s - mx)
	}
	loss = mx + math.Log(sumExp) - scores[gold]
	pGold = math.Exp(-loss)
	return
}

func atomicAddF64(dst *uint64, delta float64) {
	if delta == 0 {
		return
	}
	for {
		oldBits := atomic.LoadUint64(dst)
		newVal := math.Float64frombits(oldBits) + delta
		if atomic.CompareAndSwapUint64(dst, oldBits, math.Float64bits(newVal)) {
			return
		}
	}
}

type attrAccum struct {
	keys  []uint64
	posTr []uint64 // float64 bits (atomic)
	posVa []uint64
	sgnTr []uint64
	sgnVa []uint64
	absTr []uint64
	absVa []uint64
	cntTr []int64
	cntVa []int64
}

func newAttrAccum(keys []uint64) *attrAccum {
	n := len(keys)
	return &attrAccum{
		keys:  keys,
		posTr: make([]uint64, n),
		posVa: make([]uint64, n),
		sgnTr: make([]uint64, n),
		sgnVa: make([]uint64, n),
		absTr: make([]uint64, n),
		absVa: make([]uint64, n),
		cntTr: make([]int64, n),
		cntVa: make([]int64, n),
	}
}

func (a *attrAccum) addByIdx(idx int, mv bool, dL, wt float64) {
	if idx < 0 || idx >= len(a.cntTr) {
		return
	}
	pos := 0.0
	if dL > 0 {
		pos = dL
	}
	ab := math.Abs(dL)
	if mv {
		atomicAddF64(&a.posVa[idx], wt*pos)
		atomicAddF64(&a.sgnVa[idx], wt*dL)
		atomicAddF64(&a.absVa[idx], wt*ab)
		atomic.AddInt64(&a.cntVa[idx], int64(math.Round(wt)))
	} else {
		atomicAddF64(&a.posTr[idx], wt*pos)
		atomicAddF64(&a.sgnTr[idx], wt*dL)
		atomicAddF64(&a.absTr[idx], wt*ab)
		atomic.AddInt64(&a.cntTr[idx], int64(math.Round(wt)))
	}
}

func (a *attrAccum) addByKey(k uint64, mv bool, dL, wt float64) {
	if len(a.keys) == 0 {
		return
	}
	if idx := lookupIndexU64(a.keys, k); idx >= 0 {
		a.addByIdx(idx, mv, dL, wt)
	}
}

func (a *attrAccum) writeFiles(dir, name string) map[string]any {
	var oK []uint64
	var oPosTr, oPosVa, oSgnTr, oSgnVa, oAbsTr, oAbsVa []float32
	var oCntTr, oCntVa []int32
	var sumPosTr, sumPosVa float64
	var nPosTr, nPosVa int
	for i, k := range a.keys {
		ct, cv := a.cntTr[i], a.cntVa[i]
		if ct == 0 && cv == 0 {
			continue
		}
		pt := math.Float64frombits(a.posTr[i])
		pv := math.Float64frombits(a.posVa[i])
		st := math.Float64frombits(a.sgnTr[i])
		sv := math.Float64frombits(a.sgnVa[i])
		at := math.Float64frombits(a.absTr[i])
		av := math.Float64frombits(a.absVa[i])
		oK = append(oK, k)
		oPosTr = append(oPosTr, float32(pt))
		oPosVa = append(oPosVa, float32(pv))
		oSgnTr = append(oSgnTr, float32(st))
		oSgnVa = append(oSgnVa, float32(sv))
		oAbsTr = append(oAbsTr, float32(at))
		oAbsVa = append(oAbsVa, float32(av))
		oCntTr = append(oCntTr, int32(min(ct, math.MaxInt32)))
		oCntVa = append(oCntVa, int32(min(cv, math.MaxInt32)))
		sumPosTr += pt
		sumPosVa += pv
		if pt > 1e-9 {
			nPosTr++
		}
		if pv > 1e-9 {
			nPosVa++
		}
	}
	writeNpy(filepath.Join(dir, name+"_keys.npy"), "<u8", oK)
	writeNpy(filepath.Join(dir, name+"_pos_tr.npy"), "<f4", oPosTr)
	writeNpy(filepath.Join(dir, name+"_pos_va.npy"), "<f4", oPosVa)
	writeNpy(filepath.Join(dir, name+"_sgn_tr.npy"), "<f4", oSgnTr)
	writeNpy(filepath.Join(dir, name+"_sgn_va.npy"), "<f4", oSgnVa)
	writeNpy(filepath.Join(dir, name+"_abs_tr.npy"), "<f4", oAbsTr)
	writeNpy(filepath.Join(dir, name+"_abs_va.npy"), "<f4", oAbsVa)
	writeNpy(filepath.Join(dir, name+"_cnt_tr.npy"), "<i4", oCntTr)
	writeNpy(filepath.Join(dir, name+"_cnt_va.npy"), "<i4", oCntVa)
	fmt.Printf("[meta-attr:%-5s] active=%d/%d pos_tr=%d(sum=%.2f) pos_va=%d(sum=%.2f)\n",
		name, len(oK), len(a.keys), nPosTr, sumPosTr, nPosVa, sumPosVa)
	return map[string]any{
		"total_cache_keys": len(a.keys),
		"active_keys":      len(oK),
		"pos_tr_keys":      nPosTr,
		"pos_va_keys":      nPosVa,
		"sum_pos_tr":       sumPosTr,
		"sum_pos_va":       sumPosVa,
	}
}

// ---------------------------------------------------------------- cmdMetaAttr

func cmdMetaAttr(args []string) {
	fs := flag.NewFlagSet("meta-attr", flag.ExitOnError)
	samples := fs.String("samples", filepath.Join(kkcDir(), "samples_yomi4b"), "samples フォルダ")
	loadCache := fs.String("load-cache", "", "保存済みミニキャッシュフォルダ")
	rerankDir := fs.String("rerankers", "", "OOF 155 列リランカー 3 本フォルダ")
	outDir := fs.String("out", "", "ΔL 帰属ログ出力フォルダ")
	quantCounts := fs.String("quant-counts", "log11", "カウント量子化")
	quantW2V := fs.String("quant-w2v", "int8", "W2V 量子化")
	maxActive := fs.Int("max-active", 5, "決定点あたりの活性候補上限 (gold + d0 + 上位競合)")
	easyPThresh := fs.Float64("easy-p", 0.995, "1/10 層別サンプリング対象にする容易決定点の p_gold しきい値")
	limit := fs.Int("limit", 0, "検証用: 先頭 N 決定点のみで停止 (0 = 全件)")
	threads := fs.Int("threads", runtime.NumCPU(), "並列数")
	check(fs.Parse(args))
	requireFlag(fs, "load-cache", *loadCache)
	requireFlag(fs, "rerankers", *rerankDir)
	requireFlag(fs, "out", *outDir)

	t0 := time.Now()
	check(os.MkdirAll(*outDir, 0o755))

	// vectors_out は不要 (155 列は w2v_in のみ)
	_ = os.Setenv("KKC_NO_W2V_OUT", "1")
	st := loadStats()
	maxes := loadMiniCache(*loadCache, st, false)
	if *quantCounts != "" {
		applyQuantCounts(st, *quantCounts, maxes)
	}
	if *quantW2V != "" {
		quantizeVectors(st.vec, *quantW2V)
	}

	fnames := featureNames(st)
	nCols := len(fnames)
	nCandsCol, rankCol := -1, -1
	for i, nm := range fnames {
		if nm == "mozc.n_cands" {
			nCandsCol = i
		} else if nm == "mozc.la_rank" || nm == "mozc.rank" {
			rankCol = i
		}
	}

	mMVal := loadLGBM(filepath.Join(*rerankDir, "reranker_for_mval.txt"))
	mH0 := loadLGBM(filepath.Join(*rerankDir, "reranker_for_h0.txt"))
	mH1 := loadLGBM(filepath.Join(*rerankDir, "reranker_for_h1.txt"))
	mMVal.remapFeatures(fnames)
	mH0.remapFeatures(fnames)
	mH1.remapFeatures(fnames)
	fmt.Printf("[meta-attr] loaded stats + cache + 3 OOF rerankers (cols=%d nCandsCol=%d rankCol=%d) %.1fs\n",
		nCols, nCandsCol, rankCol, time.Since(t0).Seconds())

	accBi := newAttrAccum(st.bk)
	accPair := newAttrAccum(st.pk)
	accWord := newAttrAccum(st.ng.wk)
	accChar := newAttrAccum(st.ng.ck)
	accCword := newAttrAccum(st.cwng.keys)
	accW2V := &attrAccum{
		posTr: make([]uint64, len(st.vec.index)),
		posVa: make([]uint64, len(st.vec.index)),
		sgnTr: make([]uint64, len(st.vec.index)),
		sgnVa: make([]uint64, len(st.vec.index)),
		absTr: make([]uint64, len(st.vec.index)),
		absVa: make([]uint64, len(st.vec.index)),
		cntTr: make([]int64, len(st.vec.index)),
		cntVa: make([]int64, len(st.vec.index)),
	}

	regions := map[string]*region{}
	forJSONL(filepath.Join(*samples, "train_regions.jsonl"), func(b []byte) {
		r := &region{}
		check(json.Unmarshal(b, r))
		regions[r.Region] = r
	})

	type job struct {
		r *region
		d decision
	}

	workerMasks := make([]*attrMask, *threads)
	workerSt := make([]*Stats, *threads)
	workerSegs := make([]*segmenter, *threads)
	workerLastSid := make([]string, *threads)
	workerOwn := make([]*Own, *threads)
	workerNgo := make([]*ngOwn, *threads)
	workerCwo := make([]*CWordOwn, *threads)
	for w := 0; w < *threads; w++ {
		m := &attrMask{w2vRow: -1}
		workerMasks[w] = m
		ws := makeMaskedStats(st, m)
		workerSt[w] = ws
		workerSegs[w] = &segmenter{st: ws, cache: map[string][]string{}}
	}

	var evalDecs, skippedEasy, totalKnockouts int64
	var parityChecked, parityBad int64
	var maxParityDiff uint64 // float64 bits

	processBatch := func(batch []job) {
		if len(batch) == 0 {
			return
		}
		ch := make(chan int, len(batch))
		for i := range batch {
			ch <- i
		}
		close(ch)
		var wg sync.WaitGroup
		for w := 0; w < *threads; w++ {
			wg.Add(1)
			go func(w int) {
				defer wg.Done()
				mask := workerMasks[w]
				ws := workerSt[w]
				seg := workerSegs[w]
				var sBase, sNew []float64
				var actIdx []int
				var actCands []Cand
				var origRank []int
				var biWordHashes map[uint64]bool

				for idx := range ch {
					r, d := batch[idx].r, batch[idx].d
					K := len(d.Cands)
					if K < 2 || d.Gold < 0 || d.Gold >= K {
						continue
					}
					sid := r.ID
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
					ctx := seg.leftContext(r.Left)
					f := &fctx{
						st: ws, own: workerOwn[w], ngOwn: workerNgo[w], cwOwn: workerCwo[w],
						ctx: ctx, prefixCtx: prefixCtx,
						prev: prev, prevRid: prevRid, regStart: d.J == 0,
						left: r.Left, leftWords: leftWords, prefix: prefixWords, leftCWords: leftCWords,
					}

					// Out-of-Fold モデル選択
					mv := isMetaVal(sid)
					var mdl *lgbModel
					if mv {
						mdl = mMVal
					} else if isHalf0(sid) {
						mdl = mH0
					} else {
						mdl = mH1
					}

					// 1) ベースライン推論 (全 K 候補)
					mask.record = false
					mask.clearKnockout()
					Xbase, d0 := decisionFeatures(f, d.Cands)
					if cap(sBase) < K {
						sBase = make([]float64, K)
						sNew = make([]float64, K)
						origRank = make([]int, K)
					}
					sBase = sBase[:K]
					sNew = sNew[:K]
					origRank = origRank[:K]
					bestK := 0
					for k := 0; k < K; k++ {
						sBase[k] = mdl.predict(Xbase[k*nCols : (k+1)*nCols])
						if sBase[k] > sBase[bestK] {
							bestK = k
						}
					}
					lossBase, pGold := groupCrossEntropy(sBase, d.Gold)

					// 2) 層別サンプリング: 難問・曖昧決定点は 100% (wt=1)、自明な容易決定点は 1/10 (wt=10)
					wt := 1.0
					if pGold >= *easyPThresh && bestK == d.Gold && d0 == d.Gold {
						if !easyKeep1In10(sid, d.J) {
							atomic.AddInt64(&skippedEasy, 1)
							continue
						}
						wt = 10.0
					}
					atomic.AddInt64(&evalDecs, 1)

					// 元の la 順位 (mozc.rank パッチ用)
					ord := make([]int, K)
					for k := range ord {
						ord[k] = k
					}
					slices.SortStableFunc(ord, func(a, b int) int {
						if d.Cands[a].la < d.Cands[b].la {
							return -1
						}
						if d.Cands[a].la > d.Cands[b].la {
							return 1
						}
						return 0
					})
					for rnk, k := range ord {
						origRank[k] = rnk
					}

					// 3) 活性候補集合: gold + d0 + sBase 上位競合 (合計 <= maxActive)
					actIdx = actIdx[:0]
					inAct := make([]bool, K)
					addAct := func(k int) {
						if !inAct[k] {
							inAct[k] = true
							actIdx = append(actIdx, k)
						}
					}
					addAct(d.Gold)
					addAct(d0)
					// 残りを sBase 降順で追加
					remOrd := make([]int, 0, K)
					for k := 0; k < K; k++ {
						if !inAct[k] {
							remOrd = append(remOrd, k)
						}
					}
					sort.Slice(remOrd, func(i, j int) bool { return sBase[remOrd[i]] > sBase[remOrd[j]] })
					for _, k := range remOrd {
						if len(actIdx) >= *maxActive {
							break
						}
						addAct(k)
					}
					// 元の候補順を保つ (tie-breaking 一貫性)
					sort.Ints(actIdx)
					actCands = actCands[:0]
					for _, k := range actIdx {
						actCands = append(actCands, d.Cands[k])
					}
					A := len(actCands)

					// 4) 活性候補でヒットしたキー収集 + 同一活性候補上での厳密ベースライン損失 lossBaseAct 算出
					// (これにより非影響キーのノックアウト時は ΔL が厳密 0.0 となりベースラインドリフトが完全に消える)
					mask.resetHits()
					mask.clearKnockout()
					mask.record = true
					Xact, _ := decisionFeatures(f, actCands)
					mask.record = false
					copy(sNew, sBase)
					for ai, k := range actIdx {
						row := Xact[ai*nCols : (ai+1)*nCols]
						if nCandsCol >= 0 {
							row[nCandsCol] = float32(K)
						}
						if rankCol >= 0 {
							row[rankCol] = float32(origRank[k])
						}
						sc := mdl.predict(row)
						sNew[k] = sc
						if atomic.LoadInt64(&parityChecked) < 200 {
							diff := math.Abs(sc - sBase[k])
							if diff > 1e-4 {
								atomic.AddInt64(&parityBad, 1)
							}
							for {
								ob := atomic.LoadUint64(&maxParityDiff)
								if math.Float64frombits(ob) >= diff {
									break
								}
								if atomic.CompareAndSwapUint64(&maxParityDiff, ob, math.Float64bits(diff)) {
									break
								}
							}
						}
					}
					atomic.AddInt64(&parityChecked, 1)
					lossBaseAct, _ := groupCrossEntropy(sNew, d.Gold)
					_ = lossBase
					// sBaseAct を sBase へ反映し、evalKnockout では同一ベースラインとの純粋な差分のみを測る
					copy(sBase, sNew)

					// ヒットキーを重複排除
					hBi := compactU64(mask.hitBi)
					hWord := compactU64(mask.hitWord)
					hChar := compactU64(mask.hitChar)
					hCword := compactU64(mask.hitCword)
					hPair := compactU64(mask.hitPair)
					slices.Sort(mask.hitW2V)
					hW2V := slices.Compact(mask.hitW2V)

					// bigram (a,b) の wordHash2(a,b) は bi 側と同時ノックアウトするので hWord から除外 (二重計上防止)
					if len(hBi) > 0 && len(hWord) > 0 {
						if biWordHashes == nil {
							biWordHashes = make(map[uint64]bool, len(hBi))
						} else {
							clear(biWordHashes)
						}
						for _, bk := range hBi {
							biWordHashes[wordHash2(int(bk>>shift), int(bk&idMask))] = true
						}
						wPos := 0
						for _, wk := range hWord {
							if !biWordHashes[wk] {
								hWord[wPos] = wk
								wPos++
							}
						}
						hWord = hWord[:wPos]
					}

					// ノックアウト 1 キー評価ヘルパ
					evalKnockout := func() float64 {
						Xk, _ := decisionFeatures(f, actCands)
						copy(sNew, sBase)
						for ai := 0; ai < A; ai++ {
							row := Xk[ai*nCols : (ai+1)*nCols]
							k := actIdx[ai]
							if nCandsCol >= 0 {
								row[nCandsCol] = float32(K)
							}
							if rankCol >= 0 {
								row[rankCol] = float32(origRank[k])
							}
							sNew[k] = mdl.predict(row)
						}
						lossNew, _ := groupCrossEntropy(sNew, d.Gold)
						atomic.AddInt64(&totalKnockouts, 1)
						return lossNew - lossBaseAct
					}

					// (a) bigram (bi + wordHash2 同時ノックアウト)
					for _, bk := range hBi {
						mask.clearKnockout()
						mask.biOn = true
						mask.biKey = bk
						mask.wordOn = true
						mask.wordKey = wordHash2(int(bk>>shift), int(bk&idMask))
						dL := evalKnockout()
						accBi.addByKey(bk, mv, dL, wt)
					}
					// (b) wordgram (主に trigram + bi 未参照の bigram)
					for _, wk := range hWord {
						mask.clearKnockout()
						mask.wordOn = true
						mask.wordKey = wk
						dL := evalKnockout()
						accWord.addByKey(wk, mv, dL, wt)
					}
					// (c) char (2..4-gram のみ、c1 は除外済み)
					for _, ck := range hChar {
						mask.clearKnockout()
						mask.charOn = true
						mask.charKey = ck
						dL := evalKnockout()
						accChar.addByKey(ck, mv, dL, wt)
					}
					// (d) cword (2..3-gram のみ、cw1 は除外済み)
					for _, cwk := range hCword {
						mask.clearKnockout()
						mask.cwordOn = true
						mask.cwordKey = cwk
						dL := evalKnockout()
						accCword.addByKey(cwk, mv, dL, wt)
					}
					// (e) pair
					for _, pk := range hPair {
						mask.clearKnockout()
						mask.pairOn = true
						mask.pairKey = pk
						dL := evalKnockout()
						accPair.addByKey(pk, mv, dL, wt)
					}
					// (f) w2v
					for _, vr := range hW2V {
						mask.clearKnockout()
						mask.w2vRow = vr
						dL := evalKnockout()
						accW2V.addByIdx(vr, mv, dL, wt)
					}
					mask.clearKnockout()
				}
			}(w)
		}
		wg.Wait()
	}

	f, err := os.Open(filepath.Join(*samples, "train_decisions.jsonl"))
	check(err)
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<28)
	const batchN = 4096
	batch := make([]job, 0, batchN)
	seenTrain := 0
	for sc.Scan() {
		var d decision
		check(json.Unmarshal(sc.Bytes(), &d))
		r := regions[d.Region]
		if isValid(r.ID) || len(d.Cands) < 2 {
			continue
		}
		batch = append(batch, job{r, d})
		seenTrain++
		if *limit > 0 && seenTrain >= *limit {
			break
		}
		if len(batch) >= batchN {
			processBatch(batch)
			batch = batch[:0]
			if seenTrain%(batchN*5) == 0 {
				el := time.Since(t0).Seconds()
				fmt.Printf("[meta-attr] seen=%d eval=%d skipEasy=%d knockouts=%d parityMaxDiff=%.2e (%.1fs)\n",
					seenTrain, atomic.LoadInt64(&evalDecs), atomic.LoadInt64(&skippedEasy),
					atomic.LoadInt64(&totalKnockouts), math.Float64frombits(atomic.LoadUint64(&maxParityDiff)), el)
			}
		}
	}
	check(sc.Err())
	processBatch(batch)

	// 出力保存
	tblStats := map[string]any{
		"bi":    accBi.writeFiles(*outDir, "bi"),
		"word":  accWord.writeFiles(*outDir, "word"),
		"char":  accChar.writeFiles(*outDir, "char"),
		"cword": accCword.writeFiles(*outDir, "cword"),
		"pair":  accPair.writeFiles(*outDir, "pair"),
	}

	// W2V TSV 出力
	idxToWord := make([]string, len(st.vec.index))
	for w, wi := range st.vec.index {
		idxToWord[wi] = w
	}
	wf, err := os.Create(filepath.Join(*outDir, "w2v_attr.tsv"))
	check(err)
	bw := bufio.NewWriterSize(wf, 1<<20)
	w2vAct, w2vPosTr, w2vPosVa := 0, 0, 0
	var w2vSumTr, w2vSumVa float64
	for wi := range accW2V.cntTr {
		if accW2V.cntTr[wi] == 0 && accW2V.cntVa[wi] == 0 {
			continue
		}
		pt := math.Float64frombits(accW2V.posTr[wi])
		pv := math.Float64frombits(accW2V.posVa[wi])
		sgt := math.Float64frombits(accW2V.sgnTr[wi])
		sgv := math.Float64frombits(accW2V.sgnVa[wi])
		abt := math.Float64frombits(accW2V.absTr[wi])
		abv := math.Float64frombits(accW2V.absVa[wi])
		fmt.Fprintf(bw, "%s\t%.6g\t%.6g\t%.6g\t%.6g\t%.6g\t%.6g\t%d\t%d\n",
			idxToWord[wi], pt, pv, sgt, sgv, abt, abv, accW2V.cntTr[wi], accW2V.cntVa[wi])
		w2vAct++
		w2vSumTr += pt
		w2vSumVa += pv
		if pt > 1e-9 {
			w2vPosTr++
		}
		if pv > 1e-9 {
			w2vPosVa++
		}
	}
	check(bw.Flush())
	check(wf.Close())
	fmt.Printf("[meta-attr:w2v  ] active=%d/%d pos_tr=%d(sum=%.2f) pos_va=%d(sum=%.2f)\n",
		w2vAct, len(accW2V.cntTr), w2vPosTr, w2vSumTr, w2vPosVa, w2vSumVa)
	tblStats["w2v"] = map[string]any{
		"total_words": len(accW2V.cntTr),
		"active_keys": w2vAct,
		"pos_tr_keys": w2vPosTr,
		"pos_va_keys": w2vPosVa,
		"sum_pos_tr":  w2vSumTr,
		"sum_pos_va":  w2vSumVa,
	}

	sumBytes, _ := json.MarshalIndent(map[string]any{
		"seen_train_decs": seenTrain,
		"eval_decs":       evalDecs,
		"skipped_easy":    skippedEasy,
		"total_knockouts": totalKnockouts,
		"parity_checked":  min(parityChecked, 200),
		"parity_bad":      parityBad,
		"parity_max_diff": math.Float64frombits(maxParityDiff),
		"tables":          tblStats,
		"elapsed_s":       time.Since(t0).Seconds(),
	}, "", "  ")
	check(os.WriteFile(filepath.Join(*outDir, "attr_summary.json"), sumBytes, 0o644))
	fmt.Printf("[meta-attr] ALL DONE seen=%d eval=%d knockouts=%d parityBad=%d maxDiff=%.2e (%.1fs)\n",
		seenTrain, evalDecs, totalKnockouts, parityBad, math.Float64frombits(maxParityDiff), time.Since(t0).Seconds())
}

// ---------------------------------------------------------------- cmdPruneSampleV2

type attrTable struct {
	keys  []uint64
	posTr []float32
	posVa []float32
	sgnTr []float32
	sgnVa []float32
	absTr []float32
	absVa []float32
	cntTr []int32
	cntVa []int32
}

func loadAttrTable(dir, name string) *attrTable {
	kp := filepath.Join(dir, name+"_keys.npy")
	if !fileExists(kp) {
		return &attrTable{}
	}
	return &attrTable{
		keys:  asSlice[uint64](readNpy(kp), "<u8"),
		posTr: asSlice[float32](readNpy(filepath.Join(dir, name+"_pos_tr.npy")), "<f4"),
		posVa: asSlice[float32](readNpy(filepath.Join(dir, name+"_pos_va.npy")), "<f4"),
		sgnTr: asSlice[float32](readNpy(filepath.Join(dir, name+"_sgn_tr.npy")), "<f4"),
		sgnVa: asSlice[float32](readNpy(filepath.Join(dir, name+"_sgn_va.npy")), "<f4"),
		absTr: asSlice[float32](readNpy(filepath.Join(dir, name+"_abs_tr.npy")), "<f4"),
		absVa: asSlice[float32](readNpy(filepath.Join(dir, name+"_abs_va.npy")), "<f4"),
		cntTr: asSlice[int32](readNpy(filepath.Join(dir, name+"_cnt_tr.npy")), "<i4"),
		cntVa: asSlice[int32](readNpy(filepath.Join(dir, name+"_cnt_va.npy")), "<i4"),
	}
}

type attrRec struct {
	posTr, posVa float32
	sgnTr, sgnVa float32
	absTr, absVa float32
	cntTr, cntVa int32
}

func (at *attrTable) get(k uint64) attrRec {
	if len(at.keys) == 0 {
		return attrRec{}
	}
	idx := lookupIndexU64(at.keys, k)
	if idx < 0 {
		return attrRec{}
	}
	return attrRec{
		posTr: at.posTr[idx], posVa: at.posVa[idx],
		sgnTr: at.sgnTr[idx], sgnVa: at.sgnVa[idx],
		absTr: at.absTr[idx], absVa: at.absVa[idx],
		cntTr: at.cntTr[idx], cntVa: at.cntVa[idx],
	}
}

func (a attrRec) add(b attrRec) attrRec {
	return attrRec{
		posTr: a.posTr + b.posTr, posVa: a.posVa + b.posVa,
		sgnTr: a.sgnTr + b.sgnTr, sgnVa: a.sgnVa + b.sgnVa,
		absTr: a.absTr + b.absTr, absVa: a.absVa + b.absVa,
		cntTr: a.cntTr + b.cntTr, cntVa: a.cntVa + b.cntVa,
	}
}

type metaV2Buf struct {
	X     []float32
	posTr []float32
	posVa []float32
	sgnTr []float32
	sgnVa []float32
	absTr []float32
	absVa []float32
	cntTr []int32
	cntVa []int32
	sw    []float32
	rawC  []int64
	infS  []float32
}

func (b *metaV2Buf) appendRow(feat []float32, r attrRec, sw float32, rawC int64, infS float64) {
	b.X = append(b.X, feat...)
	b.posTr = append(b.posTr, r.posTr)
	b.posVa = append(b.posVa, r.posVa)
	b.sgnTr = append(b.sgnTr, r.sgnTr)
	b.sgnVa = append(b.sgnVa, r.sgnVa)
	b.absTr = append(b.absTr, r.absTr)
	b.absVa = append(b.absVa, r.absVa)
	b.cntTr = append(b.cntTr, r.cntTr)
	b.cntVa = append(b.cntVa, r.cntVa)
	b.sw = append(b.sw, sw)
	b.rawC = append(b.rawC, rawC)
	b.infS = append(b.infS, float32(infS))
}

func (b *metaV2Buf) writeNpz(path string, names []string) {
	nRows := len(b.sw)
	nCols := len(names)
	ndescr, nb := unicodeArray(names)
	writeNpz(path, []npzEntry{
		{"X", "<f4", []int{nRows, nCols}, toBytes(b.X)},
		{"pos_tr", "<f4", []int{nRows}, toBytes(b.posTr)},
		{"pos_va", "<f4", []int{nRows}, toBytes(b.posVa)},
		{"sgn_tr", "<f4", []int{nRows}, toBytes(b.sgnTr)},
		{"sgn_va", "<f4", []int{nRows}, toBytes(b.sgnVa)},
		{"abs_tr", "<f4", []int{nRows}, toBytes(b.absTr)},
		{"abs_va", "<f4", []int{nRows}, toBytes(b.absVa)},
		{"cnt_tr", "<i4", []int{nRows}, toBytes(b.cntTr)},
		{"cnt_va", "<i4", []int{nRows}, toBytes(b.cntVa)},
		{"weight", "<f4", []int{nRows}, toBytes(b.sw)},
		{"raw_count", "<i8", []int{nRows}, toBytes(b.rawC)},
		{"info_score", "<f4", []int{nRows}, toBytes(b.infS)},
		{"names", ndescr, []int{nCols}, nb},
	})
}

func cmdPruneSampleV2(args []string) {
	fs := flag.NewFlagSet("prune-sample-v2", flag.ExitOnError)
	cDir := fs.String("corpus", corpusDir(), "対象フルコーパスフォルダ")
	charRevDir := fs.String("char-rev-dir", "", "char_rev_{keys,counts}.npy フォルダ")
	cwnIDDir := fs.String("cwn-id-dir", "", "21-bit 語 ID cwn フォルダ")
	revDict := fs.String("rev-dict", "", "rev_dict.bin パス")
	attrDir := fs.String("attr", "", "meta-attr 出力フォルダ")
	outDir := fs.String("out", "", "meta_v2 学習用 npz 出力フォルダ")
	check(fs.Parse(args))
	requireFlag(fs, "char-rev-dir", *charRevDir)
	requireFlag(fs, "cwn-id-dir", *cwnIDDir)
	requireFlag(fs, "rev-dict", *revDict)
	requireFlag(fs, "attr", *attrDir)
	requireFlag(fs, "out", *outDir)

	t0 := time.Now()
	check(os.MkdirAll(*outDir, 0o755))
	meta := loadWordPruneMeta(*cDir, *revDict)
	tDir := filepath.Join(*cDir, "tables")
	sDir := filepath.Join(*cDir, "stats")

	// 1) W2V
	{
		w2vAttr := map[string]attrRec{}
		if f, err := os.Open(filepath.Join(*attrDir, "w2v_attr.tsv")); err == nil {
			sc := bufio.NewScanner(f)
			for sc.Scan() {
				ps := strings.Split(sc.Text(), "\t")
				if len(ps) >= 9 {
					pt, _ := strconv.ParseFloat(ps[1], 32)
					pv, _ := strconv.ParseFloat(ps[2], 32)
					st, _ := strconv.ParseFloat(ps[3], 32)
					sv, _ := strconv.ParseFloat(ps[4], 32)
					at, _ := strconv.ParseFloat(ps[5], 32)
					av, _ := strconv.ParseFloat(ps[6], 32)
					ct, _ := strconv.ParseInt(ps[7], 10, 32)
					cv, _ := strconv.ParseInt(ps[8], 10, 32)
					w2vAttr[ps[0]] = attrRec{
						posTr: float32(pt), posVa: float32(pv),
						sgnTr: float32(st), sgnVa: float32(sv),
						absTr: float32(at), absVa: float32(av),
						cntTr: int32(ct), cntVa: int32(cv),
					}
				}
			}
			f.Close()
		}
		vIn, vecWords := loadVectorsOpt(filepath.Join(sDir, "vectors.tsv"), 0, nil, nil)
		var vOut *Vectors
		if fileExists(filepath.Join(sDir, "vectors_out.tsv")) {
			vOut, _ = loadVectorsOpt(filepath.Join(sDir, "vectors_out.tsv"), len(vecWords), vIn.index, vecWords)
		}
		var buf metaV2Buf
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
			inf := fillW2VFeat(meta, int(wi), inRow, outRow, feat[:])
			buf.appendRow(feat[:], w2vAttr[w], 1.0, meta.uni[wi], inf)
		}
		buf.writeNpz(filepath.Join(*outDir, "meta_v2_ds_w2v.npz"), w2vFeatNames)
		fmt.Printf("[prune-sample-v2] w2v rows=%d %.1fs\n", len(buf.sw), time.Since(t0).Seconds())
		vIn, vOut = nil, nil
		runtime.GC()
	}

	// 2) wng (bigram + trigram)
	{
		atBi := loadAttrTable(*attrDir, "bi")
		atWd := loadAttrTable(*attrDir, "word")
		bkf, bkh := openNpyStream(filepath.Join(tDir, "bigram_keys.npy"))
		bcf, _ := openNpyStream(filepath.Join(tDir, "bigram_counts.npy"))
		tkf, tkh := openNpyStream(filepath.Join(tDir, "trigram_keys.npy"))
		tcf, _ := openNpyStream(filepath.Join(tDir, "trigram_counts.npy"))
		biR := newU64I64Stream(bkf, bcf, bkh.n)
		triR := newU64I64Stream(tkf, tcf, tkh.n)
		var biBuf, triBuf metaV2Buf
		var bf [nFeatBigram]float32
		var tf [nFeatTrigram]float32
		for biR.ok || triR.ok {
			if biR.ok && (!triR.ok || biR.k <= (triR.k>>shift)) {
				k, c := biR.k, biR.c
				a, b := int(k>>shift), int(k&idMask)
				rec := atBi.get(k).add(atWd.get(wordHash2(a, b)))
				if rec.cntTr > 0 || rec.cntVa > 0 {
					inf := fillBigramFeat(meta, a, b, c, bf[:])
					biBuf.appendRow(bf[:], rec, 1.0, c, inf)
				} else {
					den := negSampleDenom(c, bkh.n)
					if hashSampleKeep(k, den) {
						inf := fillBigramFeat(meta, a, b, c, bf[:])
						biBuf.appendRow(bf[:], attrRec{}, float32(den), c, inf)
					}
				}
				for triR.ok && (triR.k>>shift) == k {
					tk, tc := triR.k, triR.c
					w := int(tk & idMask)
					trec := atWd.get(wordHash3(a, b, w))
					if trec.cntTr > 0 || trec.cntVa > 0 {
						inf := fillTrigramFeat(meta, a, b, w, tc, c, tf[:])
						triBuf.appendRow(tf[:], trec, 1.0, tc, inf)
					} else {
						den := negSampleDenom(tc, tkh.n)
						if hashSampleKeep(tk, den) {
							inf := fillTrigramFeat(meta, a, b, w, tc, c, tf[:])
							triBuf.appendRow(tf[:], attrRec{}, float32(den), tc, inf)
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
				trec := atWd.get(wordHash3(a, b, w))
				if trec.cntTr > 0 || trec.cntVa > 0 {
					inf := fillTrigramFeat(meta, a, b, w, tc, cab, tf[:])
					triBuf.appendRow(tf[:], trec, 1.0, tc, inf)
				} else {
					den := negSampleDenom(tc, tkh.n)
					if hashSampleKeep(tk, den) {
						inf := fillTrigramFeat(meta, a, b, w, tc, cab, tf[:])
						triBuf.appendRow(tf[:], attrRec{}, float32(den), tc, inf)
					}
				}
				triR.next()
			}
		}
		bkf.Close()
		bcf.Close()
		tkf.Close()
		tcf.Close()
		biBuf.writeNpz(filepath.Join(*outDir, "meta_v2_ds_bigram.npz"), bigramFeatNames)
		triBuf.writeNpz(filepath.Join(*outDir, "meta_v2_ds_trigram.npz"), trigramFeatNames)
		fmt.Printf("[prune-sample-v2] bigram=%d trigram=%d %.1fs\n", len(biBuf.sw), len(triBuf.sw), time.Since(t0).Seconds())
	}

	// 3) cwn (cwn2 + cwn3)
	{
		atCw := loadAttrTable(*attrDir, "cword")
		wHashes := buildWordCwordHashes(meta)
		bkf, bkh := openNpyStream(filepath.Join(*cwnIDDir, "cwn2_keys.npy"))
		bcf, _ := openNpyStream(filepath.Join(*cwnIDDir, "cwn2_counts.npy"))
		tkf, tkh := openNpyStream(filepath.Join(*cwnIDDir, "cwn3_keys.npy"))
		tcf, _ := openNpyStream(filepath.Join(*cwnIDDir, "cwn3_counts.npy"))
		biR := newU64I64Stream(bkf, bcf, bkh.n)
		triR := newU64I64Stream(tkf, tcf, tkh.n)
		var cw2Buf, cw3Buf metaV2Buf
		var bf [nFeatBigram]float32
		var tf [nFeatTrigram]float32
		for biR.ok || triR.ok {
			if biR.ok && (!triR.ok || biR.k <= (triR.k>>shift)) {
				k, c := biR.k, biR.c
				a, b := int(k>>shift), int(k&idMask)
				rec := atCw.get(cwordGramHash2(wHashes[a], wHashes[b]))
				if rec.cntTr > 0 || rec.cntVa > 0 {
					inf := fillBigramFeat(meta, a, b, c, bf[:])
					cw2Buf.appendRow(bf[:], rec, 1.0, c, inf)
				} else {
					den := negSampleDenom(c, bkh.n)
					if hashSampleKeep(k, den) {
						inf := fillBigramFeat(meta, a, b, c, bf[:])
						cw2Buf.appendRow(bf[:], attrRec{}, float32(den), c, inf)
					}
				}
				for triR.ok && (triR.k>>shift) == k {
					tk, tc := triR.k, triR.c
					w := int(tk & idMask)
					trec := atCw.get(cwordGramHash3(wHashes[a], wHashes[b], wHashes[w]))
					if trec.cntTr > 0 || trec.cntVa > 0 {
						inf := fillTrigramFeat(meta, a, b, w, tc, c, tf[:])
						cw3Buf.appendRow(tf[:], trec, 1.0, tc, inf)
					} else {
						den := negSampleDenom(tc, tkh.n)
						if hashSampleKeep(tk, den) {
							inf := fillTrigramFeat(meta, a, b, w, tc, c, tf[:])
							cw3Buf.appendRow(tf[:], attrRec{}, float32(den), tc, inf)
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
				trec := atCw.get(cwordGramHash3(wHashes[a], wHashes[b], wHashes[w]))
				if trec.cntTr > 0 || trec.cntVa > 0 {
					inf := fillTrigramFeat(meta, a, b, w, tc, cab, tf[:])
					cw3Buf.appendRow(tf[:], trec, 1.0, tc, inf)
				} else {
					den := negSampleDenom(tc, tkh.n)
					if hashSampleKeep(tk, den) {
						inf := fillTrigramFeat(meta, a, b, w, tc, cab, tf[:])
						cw3Buf.appendRow(tf[:], attrRec{}, float32(den), tc, inf)
					}
				}
				triR.next()
			}
		}
		bkf.Close()
		bcf.Close()
		tkf.Close()
		tcf.Close()
		cw2Buf.writeNpz(filepath.Join(*outDir, "meta_v2_ds_cwn2.npz"), bigramFeatNames)
		cw3Buf.writeNpz(filepath.Join(*outDir, "meta_v2_ds_cwn3.npz"), trigramFeatNames)
		fmt.Printf("[prune-sample-v2] cwn2=%d cwn3=%d %.1fs\n", len(cw2Buf.sw), len(cw3Buf.sw), time.Since(t0).Seconds())
	}

	// 4) pair
	{
		atP := loadAttrTable(*attrDir, "pair")
		pkf, pkh := openNpyStream(filepath.Join(tDir, "pair_keys.npy"))
		pcf, _ := openNpyStream(filepath.Join(tDir, "pair_counts.npy"))
		const chunk = 1_048_576
		kBuf := make([]byte, chunk*8)
		cBuf := make([]byte, chunk*8)
		var pBuf metaV2Buf
		var pf [nFeatPair]float32
		var pos int64
		for pos < pkh.n {
			take := int(min(int64(chunk), pkh.n-pos))
			_, err := io.ReadFull(pkf, kBuf[:take*8])
			check(err)
			_, err = io.ReadFull(pcf, cBuf[:take*8])
			check(err)
			keys := unsafe.Slice((*uint64)(unsafe.Pointer(&kBuf[0])), take)
			cnts := unsafe.Slice((*int64)(unsafe.Pointer(&cBuf[0])), take)
			for i := 0; i < take; i++ {
				k, c := keys[i], cnts[i]
				rec := atP.get(k)
				if rec.cntTr > 0 || rec.cntVa > 0 {
					inf := fillPairFeat(meta, int(k>>shift), int(k&idMask), c, pf[:])
					pBuf.appendRow(pf[:], rec, 1.0, c, inf)
				} else {
					den := negSampleDenom(c, pkh.n)
					if hashSampleKeep(k, den) {
						inf := fillPairFeat(meta, int(k>>shift), int(k&idMask), c, pf[:])
						pBuf.appendRow(pf[:], attrRec{}, float32(den), c, inf)
					}
				}
			}
			pos += int64(take)
		}
		pkf.Close()
		pcf.Close()
		pBuf.writeNpz(filepath.Join(*outDir, "meta_v2_ds_pair.npz"), pairFeatNames)
		fmt.Printf("[prune-sample-v2] pair=%d %.1fs\n", len(pBuf.sw), time.Since(t0).Seconds())
	}

	// 5) char (char_rev)
	{
		atC := loadAttrTable(*attrDir, "char")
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

		rkf, rkh := openNpyStream(filepath.Join(*charRevDir, "char_rev_keys.npy"))
		rcf, _ := openNpyStream(filepath.Join(*charRevDir, "char_rev_counts.npy"))
		cr := newU64I64Stream(rkf, rcf, rkh.n)
		var cBuf metaV2Buf
		var cf [nFeatChar]float32
		var ids [4]uint16
		var codes [4]uint64
		var parentCnt [5]int64
		for cr.ok {
			ord := charRevOrder(cr.k)
			parentCnt[ord] = cr.c
			if ord >= 2 {
				for j := 0; j < ord; j++ {
					ids[j] = uint16((cr.k >> uint(48-16*j)) & 0xFFFF)
					codes[j] = uint64(allRunes[ids[j]])
				}
				ch := charHash(codes[:ord])
				rec := atC.get(ch)
				if rec.cntTr > 0 || rec.cntVa > 0 {
					inf := fillCharFeat(ord, ids, allRunes, cr.c, parentCnt[ord-1], c1Cnt[ids[ord-1]], meta.charTotal, cf[:])
					cBuf.appendRow(cf[:], rec, 1.0, cr.c, inf)
				} else {
					den := negSampleDenom(cr.c, rkh.n)
					if hashSampleKeep(cr.k, den) {
						inf := fillCharFeat(ord, ids, allRunes, cr.c, parentCnt[ord-1], c1Cnt[ids[ord-1]], meta.charTotal, cf[:])
						cBuf.appendRow(cf[:], attrRec{}, float32(den), cr.c, inf)
					}
				}
			}
			cr.next()
		}
		rkf.Close()
		rcf.Close()
		cBuf.writeNpz(filepath.Join(*outDir, "meta_v2_ds_char.npz"), charFeatNames)
		fmt.Printf("[prune-sample-v2] char=%d %.1fs\n", len(cBuf.sw), time.Since(t0).Seconds())
	}

	fmt.Printf("[prune-sample-v2] ALL DONE %s (%.1fs)\n", *outDir, time.Since(t0).Seconds())
}
