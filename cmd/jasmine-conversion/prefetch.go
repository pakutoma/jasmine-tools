package main

// prefetch.go: 事前クエリ収集 (Pass 1) ＋ シーケンシャル 1 パス merge join (Pass 2) により、
// 200GB 超の mmap テーブルに対するランダム二分探索 I/O を排除し、完全無劣化 (ビット一致) で高速化する。
// -save-cache / -load-cache でミニキャッシュを永続化・再利用でき、-log-hits で Step 4 メタ GBDT 用の
// train 限定 (valid ゼロ接触・8:2 文書分割・誤り重み 4x) 参照ログを Pass 2 後のヒット配列上に
// マップレス (フラット []int64 + atomic) で省メモリ高速記録する。

import (
	"bufio"
	"crypto/md5"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"
)

type keyCollector struct {
	bi        []uint64
	pair      []uint64
	word      []uint64
	char      []uint64
	cword     []uint64
	nextBi    int
	nextPair  int
	nextWord  int
	nextChar  int
	nextCword int
}

const collectorCompactStep = 1_000_000

func compactU64(s []uint64) []uint64 {
	if len(s) <= 1 {
		return s
	}
	slices.Sort(s)
	return slices.Compact(s)
}

func (c *keyCollector) reset() {
	c.bi = c.bi[:0]
	c.pair = c.pair[:0]
	c.word = c.word[:0]
	c.char = c.char[:0]
	c.cword = c.cword[:0]
	c.nextBi = collectorCompactStep
	c.nextPair = collectorCompactStep
	c.nextWord = collectorCompactStep
	c.nextChar = collectorCompactStep
	c.nextCword = collectorCompactStep
}

func (c *keyCollector) addBi(k uint64) {
	c.bi = append(c.bi, k)
	if c.nextBi == 0 {
		c.nextBi = collectorCompactStep
	}
	if len(c.bi) >= c.nextBi {
		c.bi = compactU64(c.bi)
		c.nextBi = len(c.bi) + collectorCompactStep
	}
}

func (c *keyCollector) addPair(k uint64) {
	c.pair = append(c.pair, k)
	if c.nextPair == 0 {
		c.nextPair = collectorCompactStep
	}
	if len(c.pair) >= c.nextPair {
		c.pair = compactU64(c.pair)
		c.nextPair = len(c.pair) + collectorCompactStep
	}
}

func (c *keyCollector) addWord(k uint64) {
	c.word = append(c.word, k)
	if c.nextWord == 0 {
		c.nextWord = collectorCompactStep
	}
	if len(c.word) >= c.nextWord {
		c.word = compactU64(c.word)
		c.nextWord = len(c.word) + collectorCompactStep
	}
}

func (c *keyCollector) addChar(k uint64) {
	c.char = append(c.char, k)
	if c.nextChar == 0 {
		c.nextChar = collectorCompactStep
	}
	if len(c.char) >= c.nextChar {
		c.char = compactU64(c.char)
		c.nextChar = len(c.char) + collectorCompactStep
	}
}

func (c *keyCollector) addCword(k uint64) {
	c.cword = append(c.cword, k)
	if c.nextCword == 0 {
		c.nextCword = collectorCompactStep
	}
	if len(c.cword) >= c.nextCword {
		c.cword = compactU64(c.cword)
		c.nextCword = len(c.cword) + collectorCompactStep
	}
}

func mergeSortedU64(base []uint64, cols []*keyCollector, get func(*keyCollector) []uint64, clear func(*keyCollector)) []uint64 {
	tot := len(base)
	for _, c := range cols {
		s := compactU64(get(c))
		tot += len(s)
	}
	all := make([]uint64, 0, tot)
	all = append(all, base...)
	for _, c := range cols {
		all = append(all, compactU64(get(c))...)
		if clear != nil {
			clear(c)
		}
	}
	return compactU64(all)
}

func mergeCollectors(cols []*keyCollector, get func(*keyCollector) []uint64) []uint64 {
	return mergeSortedU64(nil, cols, get, nil)
}

type npyStreamHeader struct {
	descr   string
	n       int64
	dataOff int64
}

func openNpyStream(path string) (*os.File, npyStreamHeader) {
	f, err := os.Open(path)
	check(err)
	var pre [12]byte
	_, err = io.ReadFull(f, pre[:10])
	check(err)
	if string(pre[:6]) != "\x93NUMPY" {
		panic("not npy: " + path)
	}
	var hl, off int64
	if pre[6] == 1 {
		hl = int64(binary.LittleEndian.Uint16(pre[8:10]))
		off = 10
	} else {
		_, err = io.ReadFull(f, pre[10:12])
		check(err)
		hl = int64(binary.LittleEndian.Uint32(pre[8:12]))
		off = 12
	}
	hdr := make([]byte, hl)
	_, err = io.ReadFull(f, hdr)
	check(err)
	parsed := parseNpy(append(append([]byte{}, pre[:off]...), hdr...), path)
	return f, npyStreamHeader{
		descr:   parsed.descr,
		n:       int64(parsed.n()),
		dataOff: off + hl,
	}
}

// streamMergeJoinNpy: ソート済み queries に対し、keysPath (uint64) と countsPath (int64/int32) を
// 16 MiB チャンクでシーケンシャル走査する。
// keepMisses == false ならヒットのみ、true なら queries 全体 (未ヒットは count=0) を返す。
func streamMergeJoinNpy(label, keysPath, countsPath string, queries []uint64, keepMisses bool) ([]uint64, []int64, int64) {
	if len(queries) == 0 {
		return nil, nil, 0
	}
	t0 := time.Now()
	kf, kh := openNpyStream(keysPath)
	defer kf.Close()
	if kh.descr != "<u8" {
		panic("unexpected keys descr: " + kh.descr)
	}
	cf, ch := openNpyStream(countsPath)
	defer cf.Close()
	if kh.n != ch.n {
		panic(fmt.Sprintf("%s: keys n=%d != counts n=%d", label, kh.n, ch.n))
	}
	var cElemBytes int64
	switch ch.descr {
	case "<i8":
		cElemBytes = 8
	case "<i4":
		cElemBytes = 4
	default:
		panic("unexpected counts descr: " + ch.descr)
	}

	const chunkElems = 2_097_152 // 16 MiB of uint64
	keyBuf := make([]byte, chunkElems*8)
	cntBuf := make([]byte, chunkElems*cElemBytes)

	var outKeys []uint64
	var outCounts []int64
	if keepMisses {
		outKeys = queries
		outCounts = make([]int64, len(queries))
	} else {
		outKeys = make([]uint64, 0, min(len(queries), 1_000_000))
		outCounts = make([]int64, 0, min(len(queries), 1_000_000))
	}

	var localIdx []int
	var localQIdx []int
	var localKeys []uint64

	qi := 0
	hits := 0
	var maxCnt int64
	var elemOff int64
	var keyChunksRead, cntChunksRead int64

	for elemOff < kh.n && qi < len(queries) {
		rem := kh.n - elemOff
		take := int64(chunkElems)
		if rem < take {
			take = rem
		}
		nBytes := take * 8
		_, err := io.ReadFull(kf, keyBuf[:nBytes])
		check(err)
		keyChunksRead++

		keys := unsafe.Slice((*uint64)(unsafe.Pointer(&keyBuf[0])), int(take))
		firstKey := keys[0]
		lastKey := keys[len(keys)-1]

		for qi < len(queries) && queries[qi] < firstKey {
			qi++
		}
		if qi >= len(queries) {
			break
		}
		if queries[qi] > lastKey {
			elemOff += take
			continue
		}

		localIdx = localIdx[:0]
		localQIdx = localQIdx[:0]
		localKeys = localKeys[:0]
		loStart := 0
		for qi < len(queries) && queries[qi] <= lastKey {
			qIdx := qi
			q := queries[qi]
			qi++
			pos := sort.Search(len(keys)-loStart, func(i int) bool {
				return keys[loStart+i] >= q
			}) + loStart
			if pos < len(keys) && keys[pos] == q {
				localIdx = append(localIdx, pos)
				localQIdx = append(localQIdx, qIdx)
				localKeys = append(localKeys, q)
			}
			loStart = pos
		}

		if len(localIdx) > 0 {
			firstPos := int64(localIdx[0])
			lastPos := int64(localIdx[len(localIdx)-1])
			spanElems := lastPos - firstPos + 1
			spanBytes := spanElems * cElemBytes
			readOff := ch.dataOff + (elemOff+firstPos)*cElemBytes
			_, err := cf.ReadAt(cntBuf[:spanBytes], readOff)
			check(err)
			cntChunksRead++

			if cElemBytes == 8 {
				c64 := unsafe.Slice((*int64)(unsafe.Pointer(&cntBuf[0])), int(spanElems))
				for i, p := range localIdx {
					v := c64[int64(p)-firstPos]
					if v > maxCnt {
						maxCnt = v
					}
					hits++
					if keepMisses {
						outCounts[localQIdx[i]] = v
					} else {
						outKeys = append(outKeys, localKeys[i])
						outCounts = append(outCounts, v)
					}
				}
			} else {
				c32 := unsafe.Slice((*int32)(unsafe.Pointer(&cntBuf[0])), int(spanElems))
				for i, p := range localIdx {
					v := int64(c32[int64(p)-firstPos])
					if v > maxCnt {
						maxCnt = v
					}
					hits++
					if keepMisses {
						outCounts[localQIdx[i]] = v
					} else {
						outKeys = append(outKeys, localKeys[i])
						outCounts = append(outCounts, v)
					}
				}
			}
		}
		elemOff += take
	}

	fmt.Printf("[prefetch:%-9s] queries=%d hits=%d (%.1f%%) max=%d keyChunks=%d cntReads=%d %.1fs\n",
		label, len(queries), hits,
		100.0*float64(hits)/float64(max(len(queries), 1)),
		maxCnt, keyChunksRead, cntChunksRead, time.Since(t0).Seconds())
	return outKeys, outCounts, maxCnt
}

func makeCollectorStats(st *Stats, c *keyCollector) *Stats {
	ws := &Stats{
		words:     st.words,
		id:        st.id,
		V:         st.V,
		BOS:       st.BOS,
		EOS:       st.EOS,
		uni:       st.uni,
		df:        st.df,
		isContent: st.isContent,
		N:         st.N,
		own:       st.own,
		segCost:   st.segCost,
		unkCost:   st.unkCost,
		conn:      st.conn,
		cwSeg:     st.cwSeg,
		vec:       nil, // Pass 1 では W2V 計算を省いて高速化 (キー収集に影響しない)
		vecOut:    nil,
		col:       c,
	}
	if st.ng != nil {
		ws.ng = &NGrams{
			st:        ws,
			charTotal: st.ng.charTotal,
			tokens:    st.ng.tokens,
			wordN:     st.ng.wordN,
			charN:     st.ng.charN,
			wordMaxN:  st.ng.wordMaxN,
			col:       c,
		}
	}
	if st.cwng != nil {
		ws.cwng = &CWordNGrams{
			sentences: st.cwng.sentences,
			total:     st.cwng.total,
			meta:      st.cwng.meta,
			col:       c,
		}
	}
	return ws
}

// isMetaVal: Step 4 メタ GBDT の 8:2 文書分割 (train 27k 文のうち 20% を未知文 val とする)。
func isMetaVal(sentenceID string) bool {
	h := md5.Sum([]byte(sentenceID + "#meta"))
	r := 0
	for _, b := range h {
		r = (r*256 + int(b)) % 5
	}
	return r == 0
}

func lookupIndexU64(keys []uint64, key uint64) int {
	lo, hi := 0, len(keys)
	for lo < hi {
		m := int(uint(lo+hi) >> 1)
		if keys[m] < key {
			lo = m + 1
		} else {
			hi = m
		}
	}
	if lo < len(keys) && keys[lo] == key {
		return lo
	}
	return -1
}

// logTrainHitsFlat: Pass 2 完了後のコンパクトなヒット済みキー配列上にフラット []int64 + atomic で
// train 限定 (valid ゼロ接触・8:2 文書分割・誤り重み 4x) 参照ログを省メモリ・高速記録する。
func logTrainHitsFlat(st *Stats, samples, logHitsDir string, threads int) {
	t0 := time.Now()
	check(os.MkdirAll(logHitsDir, 0o755))

	trBi := make([]int64, len(st.bk))
	vaBi := make([]int64, len(st.bk))
	trPair := make([]int64, len(st.pk))
	vaPair := make([]int64, len(st.pk))

	var wk, ck, cwk []uint64
	if st.ng != nil {
		wk = st.ng.wk
		ck = st.ng.ck
	}
	if st.cwng != nil {
		cwk = st.cwng.keys
	}
	trWord := make([]int64, len(wk))
	vaWord := make([]int64, len(wk))
	trChar := make([]int64, len(ck))
	vaChar := make([]int64, len(ck))
	trCword := make([]int64, len(cwk))
	vaCword := make([]int64, len(cwk))

	var trW2V, vaW2V []int64
	if st.vec != nil {
		trW2V = make([]int64, len(st.vec.index))
		vaW2V = make([]int64, len(st.vec.index))
	}

	regions := map[string]*region{}
	forJSONL(filepath.Join(samples, "train_regions.jsonl"), func(b []byte) {
		r := &region{}
		check(json.Unmarshal(b, r))
		regions[r.Region] = r
	})

	type job struct {
		r *region
		d decision
	}

	workerCols := make([]*keyCollector, threads)
	workerSt := make([]*Stats, threads)
	workerSegs := make([]*segmenter, threads)
	workerLastSid := make([]string, threads)
	workerOwn := make([]*Own, threads)
	workerNgo := make([]*ngOwn, threads)
	workerCwo := make([]*CWordOwn, threads)
	for w := 0; w < threads; w++ {
		c := &keyCollector{}
		workerCols[w] = c
		ws := makeCollectorStats(st, c)
		workerSt[w] = ws
		workerSegs[w] = &segmenter{st: ws, cache: map[string][]string{}}
	}

	addFlat := func(sortedKeys []uint64, dst []int64, q []uint64, wt int64) {
		if len(sortedKeys) == 0 || len(q) == 0 {
			return
		}
		ks := compactU64(q)
		for _, k := range ks {
			if pos := lookupIndexU64(sortedKeys, k); pos >= 0 {
				atomic.AddInt64(&dst[pos], wt)
			}
		}
	}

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
		for w := 0; w < threads; w++ {
			wg.Add(1)
			go func(w int) {
				defer wg.Done()
				decCol := workerCols[w]
				ws := workerSt[w]
				seg := workerSegs[w]
				seenW := make([]int, 0, 128)
				for idx := range ch {
					r, d := batch[idx].r, batch[idx].d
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
					decCol.reset()
					f := &fctx{
						st: ws, own: workerOwn[w], ngOwn: workerNgo[w], cwOwn: workerCwo[w],
						ctx: ctx, prefixCtx: prefixCtx,
						prev: prev, prevRid: prevRid, regStart: d.J == 0,
						left: r.Left, leftWords: leftWords, prefix: prefixWords, leftCWords: leftCWords,
					}
					_, d0 := decisionFeatures(f, d.Cands)
					wt := int64(1)
					if d0 != d.Gold {
						wt = 4
					}
					mv := isMetaVal(r.ID)
					if mv {
						addFlat(st.bk, vaBi, decCol.bi, wt)
						addFlat(st.pk, vaPair, decCol.pair, wt)
						addFlat(wk, vaWord, decCol.word, wt)
						addFlat(ck, vaChar, decCol.char, wt)
						addFlat(cwk, vaCword, decCol.cword, wt)
					} else {
						addFlat(st.bk, trBi, decCol.bi, wt)
						addFlat(st.pk, trPair, decCol.pair, wt)
						addFlat(wk, trWord, decCol.word, wt)
						addFlat(ck, trChar, decCol.char, wt)
						addFlat(cwk, trCword, decCol.cword, wt)
					}
					if st.vec != nil {
						seenW = seenW[:0]
						addW := func(s string) {
							if s == "" {
								return
							}
							if wi, ok := st.vec.index[numClass(s)]; ok {
								seenW = append(seenW, wi)
							}
						}
						for _, cw := range ctx {
							addW(cw)
						}
						for _, pw := range prefixCtx {
							addW(pw)
						}
						for _, lw := range leftWords[max(0, len(leftWords)-2):] {
							addW(lw)
						}
						for _, pw := range prefixWords[max(0, len(prefixWords)-2):] {
							addW(pw)
						}
						for _, c := range d.Cands {
							addW(c.surf)
							addW(c.next1)
							addW(c.next2)
							rc := 0
							for _, rw := range c.rest {
								if isContent(rw) {
									addW(rw)
									rc++
									if rc >= maxContext {
										break
									}
								}
							}
							for _, a := range c.alts {
								addW(a[0])
								addW(a[1])
							}
						}
						slices.Sort(seenW)
						seenW = slices.Compact(seenW)
						dst := trW2V
						if mv {
							dst = vaW2V
						}
						for _, wi := range seenW {
							atomic.AddInt64(&dst[wi], wt)
						}
					}
				}
			}(w)
		}
		wg.Wait()
	}

	f, err := os.Open(filepath.Join(samples, "train_decisions.jsonl"))
	check(err)
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<28)
	const batchN = 20_000
	batch := make([]job, 0, batchN)
	total := 0
	for sc.Scan() {
		var d decision
		check(json.Unmarshal(sc.Bytes(), &d))
		r := regions[d.Region]
		if isValid(r.ID) || len(d.Cands) < 2 {
			continue
		}
		batch = append(batch, job{r, d})
		total++
		if len(batch) >= batchN {
			processBatch(batch)
			batch = batch[:0]
			if total%100_000 == 0 {
				fmt.Printf("[log-hits] processed train decisions=%d %.1fs\n", total, time.Since(t0).Seconds())
			}
		}
	}
	check(sc.Err())
	processBatch(batch)

	writeFlat := func(name string, keys []uint64, tr, va []int64) {
		var oK []uint64
		var oTr, oVa []int64
		for i, k := range keys {
			if tr[i] > 0 || va[i] > 0 {
				oK = append(oK, k)
				oTr = append(oTr, tr[i])
				oVa = append(oVa, va[i])
			}
		}
		writeNpy(filepath.Join(logHitsDir, name+"_keys.npy"), "<u8", oK)
		writeNpy(filepath.Join(logHitsDir, name+"_wtrain.npy"), "<i8", oTr)
		writeNpy(filepath.Join(logHitsDir, name+"_wval.npy"), "<i8", oVa)
		fmt.Printf("[log-hits:%-6s] hit_keys=%d / %d\n", name, len(oK), len(keys))
	}
	writeFlat("bi", st.bk, trBi, vaBi)
	writeFlat("pair", st.pk, trPair, vaPair)
	writeFlat("word", wk, trWord, vaWord)
	writeFlat("char", ck, trChar, vaChar)
	writeFlat("cword", cwk, trCword, vaCword)

	if st.vec != nil {
		idxToWord := make([]string, len(st.vec.index))
		for w, wi := range st.vec.index {
			idxToWord[wi] = w
		}
		wf, err := os.Create(filepath.Join(logHitsDir, "w2v_hits.tsv"))
		check(err)
		bw := bufio.NewWriterSize(wf, 1<<20)
		nz := 0
		for wi := range trW2V {
			if trW2V[wi] > 0 || vaW2V[wi] > 0 {
				fmt.Fprintf(bw, "%s\t%d\t%d\n", idxToWord[wi], trW2V[wi], vaW2V[wi])
				nz++
			}
		}
		check(bw.Flush())
		check(wf.Close())
		fmt.Printf("[log-hits:w2v   ] hit_words=%d / %d\n", nz, len(trW2V))
	}
	fmt.Printf("[log-hits:done] train decisions=%d %.1fs\n", total, time.Since(t0).Seconds())
}

// prefetchDecisionSets: Pass 1 で全対象セットの問い合わせキーを RAM のみで収集し、
// Pass 2 で 5 テーブルをシーケンシャル 1 パス走査して st の参照スライスをミニキャッシュに差し替える。
// logHitsDir != "" の場合は、Pass 2 完了後のヒット配列上に train 限定参照ログを記録する。
func prefetchDecisionSets(st *Stats, samples string, names []string, threads int, saveCacheDir, logHitsDir string) map[string]int64 {
	t0 := time.Now()
	type job struct {
		r   *region
		d   decision
		src string
	}

	cols := make([]*keyCollector, threads)
	workerSt := make([]*Stats, threads)
	workerSegs := make([]*segmenter, threads)
	workerLastSid := make([]string, threads)
	workerOwn := make([]*Own, threads)
	workerNgo := make([]*ngOwn, threads)
	workerCwo := make([]*CWordOwn, threads)

	for w := 0; w < threads; w++ {
		c := &keyCollector{}
		cols[w] = c
		ws := makeCollectorStats(st, c)
		workerSt[w] = ws
		workerSegs[w] = &segmenter{st: ws, cache: map[string][]string{}}
	}

	var qBi, qPair, qWord, qChar, qCword []uint64
	flushCollectors := func() {
		qBi = mergeSortedU64(qBi, cols, func(c *keyCollector) []uint64 { return c.bi }, func(c *keyCollector) { c.bi = c.bi[:0]; c.nextBi = collectorCompactStep })
		qPair = mergeSortedU64(qPair, cols, func(c *keyCollector) []uint64 { return c.pair }, func(c *keyCollector) { c.pair = c.pair[:0]; c.nextPair = collectorCompactStep })
		qWord = mergeSortedU64(qWord, cols, func(c *keyCollector) []uint64 { return c.word }, func(c *keyCollector) { c.word = c.word[:0]; c.nextWord = collectorCompactStep })
		qChar = mergeSortedU64(qChar, cols, func(c *keyCollector) []uint64 { return c.char }, func(c *keyCollector) { c.char = c.char[:0]; c.nextChar = collectorCompactStep })
		qCword = mergeSortedU64(qCword, cols, func(c *keyCollector) []uint64 { return c.cword }, func(c *keyCollector) { c.cword = c.cword[:0]; c.nextCword = collectorCompactStep })
		runtime.GC()
	}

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
		for w := 0; w < threads; w++ {
			wg.Add(1)
			go func(w int) {
				defer wg.Done()
				ws := workerSt[w]
				seg := workerSegs[w]
				for idx := range ch {
					r, d, src := batch[idx].r, batch[idx].d, batch[idx].src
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
						st: ws, own: workerOwn[w], ngOwn: workerNgo[w], cwOwn: workerCwo[w],
						ctx: seg.leftContext(r.Left), prefixCtx: prefixCtx,
						prev: prev, prevRid: prevRid, regStart: d.J == 0,
						left: r.Left, leftWords: leftWords, prefix: prefixWords, leftCWords: leftCWords,
					}
					decisionFeatures(f, d.Cands)
				}
			}(w)
		}
		wg.Wait()
	}

	needTrain, needValid := false, false
	var otherNames []string
	for _, nm := range names {
		switch nm {
		case "train":
			needTrain = true
		case "valid":
			needValid = true
		default:
			otherNames = append(otherNames, nm)
		}
	}

	collectSrc := func(src string, filterFn func(id string) bool) {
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
		const batchN = 20_000
		batch := make([]job, 0, batchN)
		total := 0
		for sc.Scan() {
			var d decision
			check(json.Unmarshal(sc.Bytes(), &d))
			r := regions[d.Region]
			if filterFn != nil && !filterFn(r.ID) {
				continue
			}
			if len(d.Cands) < 2 {
				continue
			}
			batch = append(batch, job{r, d, src})
			total++
			if len(batch) >= batchN {
				processBatch(batch)
				batch = batch[:0]
				if total%40_000 == 0 {
					flushCollectors()
					fmt.Printf("[prefetch:collect] src=%s progress=%d (bi=%d pair=%d word=%d char=%d cword=%d) %.1fs\n",
						src, total, len(qBi), len(qPair), len(qWord), len(qChar), len(qCword), time.Since(t0).Seconds())
				}
			}
		}
		check(sc.Err())
		processBatch(batch)
		flushCollectors()
		fmt.Printf("[prefetch:collect] src=%s decisions=%d %.1fs\n", src, total, time.Since(t0).Seconds())
	}

	if needTrain || needValid {
		collectSrc("train", func(id string) bool {
			v := isValid(id)
			return (needValid && v) || (needTrain && !v)
		})
	}
	for _, nm := range otherNames {
		collectSrc(nm, nil)
	}

	cols = nil
	workerSt = nil
	workerSegs = nil
	runtime.GC()

	fmt.Printf("[prefetch:pass1] unique queries: bi=%d pair=%d word=%d char=%d cword=%d (%.1fs)\n",
		len(qBi), len(qPair), len(qWord), len(qChar), len(qCword), time.Since(t0).Seconds())

	maxes := map[string]int64{}
	td := tablesDir()
	st.bk, st.bc64, maxes["bigram"] = streamMergeJoinNpy("bigram",
		filepath.Join(td, "bigram_keys.npy"), filepath.Join(td, "bigram_counts.npy"), qBi, false)
	st.bc = nil
	qBi = nil

	st.pk, st.pc64, maxes["pair"] = streamMergeJoinNpy("pair",
		filepath.Join(td, "pair_keys.npy"), filepath.Join(td, "pair_counts.npy"), qPair, false)
	st.pc = nil
	qPair = nil

	if st.ng != nil {
		st.ng.wk, st.ng.wc64, maxes["wordgram"] = streamMergeJoinNpy("wordgram",
			filepath.Join(td, "wordgram_keys.npy"), filepath.Join(td, "wordgram_counts.npy"), qWord, false)
		st.ng.wc = nil
		qWord = nil

		st.ng.ck, st.ng.cc64, maxes["char"] = streamMergeJoinNpy("char",
			filepath.Join(td, "char_keys.npy"), filepath.Join(td, "char_counts.npy"), qChar, false)
		st.ng.cc = nil
		qChar = nil
	}

	if st.cwng != nil {
		cd := cwordTablesDir()
		st.cwng.keys, st.cwng.counts64, maxes["cwordgram"] = streamMergeJoinNpy("cwordgram",
			filepath.Join(cd, "cwordgram_keys.npy"), filepath.Join(cd, "cwordgram_counts.npy"), qCword, false)
		st.cwng.counts = nil
		qCword = nil
	}

	if saveCacheDir != "" {
		saveMiniCache(saveCacheDir, st, maxes, false)
	}

	if logHitsDir != "" {
		logTrainHitsFlat(st, samples, logHitsDir, threads)
	}

	runtime.GC()
	fmt.Printf("[prefetch:done] total=%.1fs (mini-cache active in RAM)\n", time.Since(t0).Seconds())
	return maxes
}

// prefetchBenchSets: bench / evalset 用に全対象アイテムの d0 経路 + 各位置の上位候補分岐から
// 問い合わせキーを事前収集し、シーケンシャル 1 パスで RAM ミニキャッシュを構築する (未収集キーは mmap へフォールバック)。
func prefetchBenchSets(st *Stats, sets map[string][]*draftItem, runSets []string, threads int, saveCacheDir string) map[string]int64 {
	t0 := time.Now()
	cols := make([]*keyCollector, threads)
	workerSt := make([]*Stats, threads)
	for w := 0; w < threads; w++ {
		c := &keyCollector{}
		cols[w] = c
		workerSt[w] = makeCollectorStats(st, c)
	}

	type benchJob struct {
		name string
		it   *draftItem
	}
	var allJobs []benchJob
	for _, name := range runSets {
		for _, it := range sets[name] {
			allJobs = append(allJobs, benchJob{name, it})
		}
	}
	ch := make(chan int, len(allJobs))
	for i := range allJobs {
		ch <- i
	}
	close(ch)

	var wg sync.WaitGroup
	for w := 0; w < threads; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			ws := workerSt[w]
			seg := &segmenter{st: ws, cache: map[string][]string{}}
			for idx := range ch {
				bj := allJobs[idx]
				d := newItemDecisions(ws, bj.it, bj.name, seg, nil, nil)
				d0Path := bj.it.d0()
				if len(d0Path) == 0 {
					continue
				}
				for j := 0; j < len(d0Path); j++ {
					hf := d.features(d0Path[:j])
					if hf.X == nil {
						continue
					}
					lim := min(len(hf.idx), 4)
					for k := 0; k < lim; k++ {
						if k == hf.d0 {
							continue
						}
						altPath := append(slices.Clone(d0Path[:j]), bj.it.follow(hf.idx[k])...)
						for j2 := j + 1; j2 < len(altPath); j2++ {
							d.features(altPath[:j2])
						}
					}
				}
			}
		}(w)
	}
	wg.Wait()

	qBi := mergeCollectors(cols, func(c *keyCollector) []uint64 { return c.bi })
	qPair := mergeCollectors(cols, func(c *keyCollector) []uint64 { return c.pair })
	qWord := mergeCollectors(cols, func(c *keyCollector) []uint64 { return c.word })
	qChar := mergeCollectors(cols, func(c *keyCollector) []uint64 { return c.char })
	qCword := mergeCollectors(cols, func(c *keyCollector) []uint64 { return c.cword })
	cols = nil
	workerSt = nil
	runtime.GC()

	fmt.Printf("[prefetch-bench:pass1] items=%d queries: bi=%d pair=%d word=%d char=%d cword=%d (%.1fs)\n",
		len(allJobs), len(qBi), len(qPair), len(qWord), len(qChar), len(qCword), time.Since(t0).Seconds())

	maxes := map[string]int64{}
	td := tablesDir()

	st.bkFallback, st.bcFallback, st.bc64Fallback = st.bk, st.bc, st.bc64
	st.bk, st.bc64, maxes["bigram"] = streamMergeJoinNpy("bigram",
		filepath.Join(td, "bigram_keys.npy"), filepath.Join(td, "bigram_counts.npy"), qBi, true)
	st.bc = nil
	qBi = nil

	st.pkFallback, st.pcFallback, st.pc64Fallback = st.pk, st.pc, st.pc64
	st.pk, st.pc64, maxes["pair"] = streamMergeJoinNpy("pair",
		filepath.Join(td, "pair_keys.npy"), filepath.Join(td, "pair_counts.npy"), qPair, true)
	st.pc = nil
	qPair = nil

	if st.ng != nil {
		st.ng.wkFallback, st.ng.wcFallback, st.ng.wc64Fallback = st.ng.wk, st.ng.wc, st.ng.wc64
		st.ng.wk, st.ng.wc64, maxes["wordgram"] = streamMergeJoinNpy("wordgram",
			filepath.Join(td, "wordgram_keys.npy"), filepath.Join(td, "wordgram_counts.npy"), qWord, true)
		st.ng.wc = nil
		qWord = nil

		st.ng.ckFallback, st.ng.ccFallback, st.ng.cc64Fallback = st.ng.ck, st.ng.cc, st.ng.cc64
		st.ng.ck, st.ng.cc64, maxes["char"] = streamMergeJoinNpy("char",
			filepath.Join(td, "char_keys.npy"), filepath.Join(td, "char_counts.npy"), qChar, true)
		st.ng.cc = nil
		qChar = nil
	}

	if st.cwng != nil {
		cd := cwordTablesDir()
		st.cwng.keysFallback, st.cwng.countsFallback, st.cwng.counts64Fallback = st.cwng.keys, st.cwng.counts, st.cwng.counts64
		st.cwng.keys, st.cwng.counts64, maxes["cwordgram"] = streamMergeJoinNpy("cwordgram",
			filepath.Join(cd, "cwordgram_keys.npy"), filepath.Join(cd, "cwordgram_counts.npy"), qCword, true)
		st.cwng.counts = nil
		qCword = nil
	}

	if saveCacheDir != "" {
		saveMiniCache(saveCacheDir, st, maxes, true)
	}

	runtime.GC()
	fmt.Printf("[prefetch-bench:done] total=%.1fs (mini-cache + mmap fallback active)\n", time.Since(t0).Seconds())
	return maxes
}

type cacheMeta struct {
	KeepMisses bool             `json:"keep_misses"`
	Maxes      map[string]int64 `json:"maxes"`
}

func saveMiniCache(dir string, st *Stats, maxes map[string]int64, keepMisses bool) {
	t0 := time.Now()
	check(os.MkdirAll(dir, 0o755))
	writeNpy(filepath.Join(dir, "bi_keys.npy"), "<u8", st.bk)
	writeNpy(filepath.Join(dir, "bi_counts.npy"), "<i8", st.bc64)
	writeNpy(filepath.Join(dir, "pair_keys.npy"), "<u8", st.pk)
	writeNpy(filepath.Join(dir, "pair_counts.npy"), "<i8", st.pc64)
	if st.ng != nil {
		writeNpy(filepath.Join(dir, "word_keys.npy"), "<u8", st.ng.wk)
		writeNpy(filepath.Join(dir, "word_counts.npy"), "<i8", st.ng.wc64)
		writeNpy(filepath.Join(dir, "char_keys.npy"), "<u8", st.ng.ck)
		writeNpy(filepath.Join(dir, "char_counts.npy"), "<i8", st.ng.cc64)
	}
	if st.cwng != nil {
		writeNpy(filepath.Join(dir, "cword_keys.npy"), "<u8", st.cwng.keys)
		writeNpy(filepath.Join(dir, "cword_counts.npy"), "<i8", st.cwng.counts64)
	}
	b, err := json.MarshalIndent(cacheMeta{KeepMisses: keepMisses, Maxes: maxes}, "", "  ")
	check(err)
	check(os.WriteFile(filepath.Join(dir, "cache_meta.json"), b, 0o644))
	fmt.Printf("[cache:save] %s (%.1fs)\n", dir, time.Since(t0).Seconds())
}

func loadMiniCache(dir string, st *Stats, keepFallback bool) map[string]int64 {
	t0 := time.Now()
	var meta cacheMeta
	b, err := os.ReadFile(filepath.Join(dir, "cache_meta.json"))
	check(err)
	check(json.Unmarshal(b, &meta))

	if keepFallback {
		st.bkFallback, st.bcFallback, st.bc64Fallback = st.bk, st.bc, st.bc64
		st.pkFallback, st.pcFallback, st.pc64Fallback = st.pk, st.pc, st.pc64
	}
	st.bk = asSlice[uint64](readNpy(filepath.Join(dir, "bi_keys.npy")), "<u8")
	st.bc64 = asSlice[int64](readNpy(filepath.Join(dir, "bi_counts.npy")), "<i8")
	st.bc = nil
	st.pk = asSlice[uint64](readNpy(filepath.Join(dir, "pair_keys.npy")), "<u8")
	st.pc64 = asSlice[int64](readNpy(filepath.Join(dir, "pair_counts.npy")), "<i8")
	st.pc = nil

	if st.ng != nil {
		if keepFallback {
			st.ng.wkFallback, st.ng.wcFallback, st.ng.wc64Fallback = st.ng.wk, st.ng.wc, st.ng.wc64
			st.ng.ckFallback, st.ng.ccFallback, st.ng.cc64Fallback = st.ng.ck, st.ng.cc, st.ng.cc64
		}
		st.ng.wk = asSlice[uint64](readNpy(filepath.Join(dir, "word_keys.npy")), "<u8")
		st.ng.wc64 = asSlice[int64](readNpy(filepath.Join(dir, "word_counts.npy")), "<i8")
		st.ng.wc = nil
		st.ng.ck = asSlice[uint64](readNpy(filepath.Join(dir, "char_keys.npy")), "<u8")
		st.ng.cc64 = asSlice[int64](readNpy(filepath.Join(dir, "char_counts.npy")), "<i8")
		st.ng.cc = nil
	}
	if st.cwng != nil {
		if keepFallback {
			st.cwng.keysFallback, st.cwng.countsFallback, st.cwng.counts64Fallback = st.cwng.keys, st.cwng.counts, st.cwng.counts64
		}
		st.cwng.keys = asSlice[uint64](readNpy(filepath.Join(dir, "cword_keys.npy")), "<u8")
		st.cwng.counts64 = asSlice[int64](readNpy(filepath.Join(dir, "cword_counts.npy")), "<i8")
		st.cwng.counts = nil
	}
	fmt.Printf("[cache:load] %s bi=%d pair=%d (%.1fs)\n", dir, len(st.bk), len(st.pk), time.Since(t0).Seconds())
	return meta.Maxes
}
