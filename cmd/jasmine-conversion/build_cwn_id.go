package main

// build_cwn_id.go: R2 条件付き分岐 (cwn が RTE 残存時) — FineWeb2 Parquet 175 シャードを
// cwn 専用で 1 パス走査し、trigram と同一の 21-bit 語 ID 連結構造 (cwn1 / cwn2 / cwn3) へ再構築する。
// fw2_pipeline.go と同一の revEngine / bloomFilter / excludeSet / stream_parquet.py を再利用する。

import (
	"bufio"
	"container/heap"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	cwnBuckets    = 64
	cwn2CacheSlot = 1 << 19 // 524,288 slots (~12 MiB / worker)
	cwn3CacheSlot = 1 << 20 // 1,048,576 slots (~24 MiB / worker)
)

type cwnBucketBuf struct {
	mu   sync.Mutex
	recs []rec64
}

type cwnSpill struct {
	vPlus2   uint64
	runsDir  string
	runSeq   int
	b2       [cwnBuckets]cwnBucketBuf
	b3       [cwnBuckets]cwnBucketBuf
	flushLim int
}

func newCwnSpill(vPlus2 uint64, runsDir string, flushLim int) *cwnSpill {
	check(os.MkdirAll(runsDir, 0o755))
	return &cwnSpill{vPlus2: vPlus2, runsDir: runsDir, flushLim: flushLim}
}

func (s *cwnSpill) bucketOf(firstWord uint64) int {
	b := int((firstWord * cwnBuckets) / s.vPlus2)
	if b >= cwnBuckets {
		b = cwnBuckets - 1
	}
	return b
}

func (s *cwnSpill) add2(k uint64, c int64) {
	b := s.bucketOf(k >> shift)
	bb := &s.b2[b]
	bb.mu.Lock()
	bb.recs = append(bb.recs, rec64{k: k, c: c})
	need := len(bb.recs) >= s.flushLim
	var take []rec64
	if need {
		take = bb.recs
		bb.recs = make([]rec64, 0, s.flushLim/4)
	}
	bb.mu.Unlock()
	if need {
		s.flushSlice("cwn2", b, take)
	}
}

func (s *cwnSpill) add3(k uint64, c int64) {
	b := s.bucketOf(k >> (2 * shift))
	bb := &s.b3[b]
	bb.mu.Lock()
	bb.recs = append(bb.recs, rec64{k: k, c: c})
	need := len(bb.recs) >= s.flushLim
	var take []rec64
	if need {
		take = bb.recs
		bb.recs = make([]rec64, 0, s.flushLim/4)
	}
	bb.mu.Unlock()
	if need {
		s.flushSlice("cwn3", b, take)
	}
}

var cwnRunSeqMu sync.Mutex

func (s *cwnSpill) nextRunSeq() int {
	cwnRunSeqMu.Lock()
	s.runSeq++
	v := s.runSeq
	cwnRunSeqMu.Unlock()
	return v
}

func (s *cwnSpill) flushSlice(kind string, b int, recs []rec64) {
	if len(recs) == 0 {
		return
	}
	tmp := make([]rec64, len(recs))
	merged := radixSortMergeRec64(recs, tmp)
	seq := s.nextRunSeq()
	path := filepath.Join(s.runsDir, fmt.Sprintf("%s_%03d_%06d.bin", kind, b, seq))
	f, err := os.Create(path)
	check(err)
	bw := bufio.NewWriterSize(f, 1<<20)
	var vbuf [20]byte
	var prev uint64
	for _, r := range merged {
		n1 := binary.PutUvarint(vbuf[:], r.k-prev)
		n2 := binary.PutUvarint(vbuf[n1:], uint64(r.c))
		_, err := bw.Write(vbuf[:n1+n2])
		check(err)
		prev = r.k
	}
	check(bw.Flush())
	check(f.Close())
}

func (s *cwnSpill) flushAll(threads int) {
	var wg sync.WaitGroup
	sem := make(chan struct{}, threads)
	for b := 0; b < cwnBuckets; b++ {
		for kindIdx := 0; kindIdx < 2; kindIdx++ {
			wg.Add(1)
			go func(b, kindIdx int) {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()
				var bb *cwnBucketBuf
				var kind string
				if kindIdx == 0 {
					bb, kind = &s.b2[b], "cwn2"
				} else {
					bb, kind = &s.b3[b], "cwn3"
				}
				bb.mu.Lock()
				take := bb.recs
				bb.recs = nil
				bb.mu.Unlock()
				s.flushSlice(kind, b, take)
			}(b, kindIdx)
		}
	}
	wg.Wait()
}

type cwnWorker struct {
	eng     *revEngine
	rw      *revWorker
	spill   *cwnSpill
	bos     uint64
	eos     uint64
	c2      []cacheSlot2
	c3      []cacheSlot2
	cw1     []int64
	sents   int64
	cwToks  int64
	cwVids  []uint64
	strBuf  []byte
	normBuf []rune
}

func newCwnWorker(eng *revEngine, spill *cwnSpill, V int) *cwnWorker {
	return &cwnWorker{
		eng:     eng,
		rw:      newRevWorker(eng),
		spill:   spill,
		bos:     uint64(V),
		eos:     uint64(V + 1),
		c2:      make([]cacheSlot2, cwn2CacheSlot),
		c3:      make([]cacheSlot2, cwn3CacheSlot),
		cw1:     make([]int64, V+2),
		cwVids:  make([]uint64, 0, 64),
		strBuf:  make([]byte, 0, 256),
		normBuf: make([]rune, 0, 1024),
	}
}

func (w *cwnWorker) push2(k uint64) {
	idx := k & (cwn2CacheSlot - 1)
	s := &w.c2[idx]
	if s.c0 > 0 && s.k0 == k {
		if s.c0 < 0xFFFFFFFF {
			s.c0++
		} else {
			w.spill.add2(k, 0xFFFFFFFF)
			s.c0 = 1
		}
		return
	}
	if s.c1 > 0 && s.k1 == k {
		if s.c1 < 0xFFFFFFFF {
			s.c1++
		} else {
			w.spill.add2(k, 0xFFFFFFFF)
			s.c1 = 1
		}
		if s.c1 > s.c0 {
			s.k0, s.c0, s.k1, s.c1 = s.k1, s.c1, s.k0, s.c0
		}
		return
	}
	if s.c0 == 0 {
		s.k0, s.c0 = k, 1
		return
	}
	if s.c1 == 0 {
		s.k1, s.c1 = k, 1
		return
	}
	w.spill.add2(s.k1, int64(s.c1))
	s.k1, s.c1 = k, 1
}

func (w *cwnWorker) push3(k uint64) {
	idx := k & (cwn3CacheSlot - 1)
	s := &w.c3[idx]
	if s.c0 > 0 && s.k0 == k {
		if s.c0 < 0xFFFFFFFF {
			s.c0++
		} else {
			w.spill.add3(k, 0xFFFFFFFF)
			s.c0 = 1
		}
		return
	}
	if s.c1 > 0 && s.k1 == k {
		if s.c1 < 0xFFFFFFFF {
			s.c1++
		} else {
			w.spill.add3(k, 0xFFFFFFFF)
			s.c1 = 1
		}
		if s.c1 > s.c0 {
			s.k0, s.c0, s.k1, s.c1 = s.k1, s.c1, s.k0, s.c0
		}
		return
	}
	if s.c0 == 0 {
		s.k0, s.c0 = k, 1
		return
	}
	if s.c1 == 0 {
		s.k1, s.c1 = k, 1
		return
	}
	w.spill.add3(s.k1, int64(s.c1))
	s.k1, s.c1 = k, 1
}

func (w *cwnWorker) drain() {
	for i := range w.c2 {
		s := &w.c2[i]
		if s.c0 > 0 {
			w.spill.add2(s.k0, int64(s.c0))
			s.c0 = 0
		}
		if s.c1 > 0 {
			w.spill.add2(s.k1, int64(s.c1))
			s.c1 = 0
		}
	}
	for i := range w.c3 {
		s := &w.c3[i]
		if s.c0 > 0 {
			w.spill.add3(s.k0, int64(s.c0))
			s.c0 = 0
		}
		if s.c1 > 0 {
			w.spill.add3(s.k1, int64(s.c1))
			s.c1 = 0
		}
	}
}

func (w *cwnWorker) processSentence(rs []rune) {
	toks := w.rw.segment(rs)
	if len(toks) == 0 {
		return
	}
	eng := w.eng
	w.sents++
	w.cwVids = w.cwVids[:0]

	for _, tk := range toks {
		var vid int32 = -1
		switch {
		case tk.entIdx >= 0 && tk.kind == 0:
			em := &eng.entries[tk.entIdx]
			if em.isCword {
				vid = em.vocabID
			}
		case tk.kind == 2:
			nw, isCW, _ := normWordRunesEval(runesSlice(rs, tk.start, tk.end), w.strBuf[:0])
			if isCW {
				if x, ok := eng.lookupVocabBytes(nw); ok {
					vid = x
				}
			}
		case tk.kind == 0 && tk.entIdx < 0:
			_, isCW, _ := normWordRunesEval(runesSlice(rs, tk.start, tk.end), w.strBuf[:0])
			if isCW {
				r := rs[tk.start]
				if r >= 0 && r <= 0xFFFF {
					vid = eng.singleCharVocabID[r]
				} else {
					nb := numClassRunesToBuf(rs[tk.start:tk.end], w.strBuf[:0])
					if x, ok := eng.lookupVocabBytes(nb); ok {
						vid = x
					}
				}
			}
		case tk.kind == 1 && tk.entIdx >= 0:
			_, isCW, _ := normWordRunesEval(runesSlice(rs, tk.start, tk.end), w.strBuf[:0])
			if isCW {
				nb := numClassRunesToBuf(rs[tk.start:tk.end], w.strBuf[:0])
				if x, ok := eng.lookupVocabBytes(nb); ok {
					vid = x
				}
			}
		}
		if vid >= 0 && vid != eng.unkVocabID && vid != eng.xVocabID {
			w.cwVids = append(w.cwVids, uint64(vid))
		}
	}

	cws := w.cwVids
	w.cwToks += int64(len(cws)) + 1
	for _, id := range cws {
		w.cw1[id]++
	}
	w.cw1[w.eos]++

	prev := w.bos
	p2, p1 := w.bos, w.bos
	for _, id := range cws {
		w.push2(prev<<shift | id)
		w.push3(p2<<(2*shift) | p1<<shift | id)
		prev = id
		p2, p1 = p1, id
	}
	w.push2(prev<<shift | w.eos)
	w.push3(p2<<(2*shift) | p1<<shift | w.eos)
}

func runesSlice(rs []rune, s, e int16) []rune { return rs[s:e] }

func compactCwnRunsToBlock(runsDir, blkDir string, threads int) {
	check(os.MkdirAll(blkDir, 0o755))
	var wg sync.WaitGroup
	sem := make(chan struct{}, threads)
	for _, kind := range []string{"cwn2", "cwn3"} {
		for b := 0; b < cwnBuckets; b++ {
			wg.Add(1)
			go func(kind string, b int) {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()
				files, _ := filepath.Glob(filepath.Join(runsDir, fmt.Sprintf("%s_%03d_*.bin", kind, b)))
				if len(files) == 0 {
					return
				}
				var h readerHeap
				for _, fn := range files {
					if br := openBlockReaderSize(fn, 256<<10); br != nil {
						h = append(h, br)
					}
				}
				heap.Init(&h)
				outP := filepath.Join(blkDir, fmt.Sprintf("%s_%03d.bin", kind, b))
				f, err := os.Create(outP)
				check(err)
				bw := bufio.NewWriterSize(f, 1<<20)
				var vbuf [20]byte
				var prev uint64
				for len(h) > 0 {
					curK := h[0].cur.k
					var sum int64
					for len(h) > 0 && h[0].cur.k == curK {
						top := h[0]
						sum += top.cur.c
						top.next()
						if top.ok {
							heap.Fix(&h, 0)
						} else {
							top.close()
							heap.Pop(&h)
						}
					}
					n1 := binary.PutUvarint(vbuf[:], curK-prev)
					n2 := binary.PutUvarint(vbuf[n1:], uint64(sum))
					_, err := bw.Write(vbuf[:n1+n2])
					check(err)
					prev = curK
				}
				check(bw.Flush())
				check(f.Close())
				for _, fn := range files {
					_ = os.Remove(fn)
				}
			}(kind, b)
		}
	}
	wg.Wait()
}

func mergeCwnBlocksFinal(blocksDir, outDir string, minCount int64, threads int) (int64, int64) {
	check(os.MkdirAll(outDir, 0o755))
	blkDirs, _ := filepath.Glob(filepath.Join(blocksDir, "block_*"))
	sort.Strings(blkDirs)

	mergeKind := func(kind string) int64 {
		wk := newNpyStreamWriter(filepath.Join(outDir, kind+"_keys.npy"), "<u8")
		wc := newNpyStreamWriter(filepath.Join(outDir, kind+"_counts.npy"), "<i8")
		var kept int64
		for b := 0; b < cwnBuckets; b++ {
			var h readerHeap
			for _, bd := range blkDirs {
				fn := filepath.Join(bd, fmt.Sprintf("%s_%03d.bin", kind, b))
				if br := openBlockReaderSize(fn, 512<<10); br != nil {
					h = append(h, br)
				}
			}
			heap.Init(&h)
			for len(h) > 0 {
				curK := h[0].cur.k
				var sum int64
				for len(h) > 0 && h[0].cur.k == curK {
					top := h[0]
					sum += top.cur.c
					top.next()
					if top.ok {
						heap.Fix(&h, 0)
					} else {
						top.close()
						heap.Pop(&h)
					}
				}
				if sum >= minCount {
					wk.writeU64(curK)
					wc.writeI64(sum)
					kept++
				}
			}
		}
		wk.close()
		wc.close()
		return kept
	}
	n2 := mergeKind("cwn2")
	n3 := mergeKind("cwn3")
	return n2, n3
}

func cmdBuildCwnID(args []string) {
	fs := flag.NewFlagSet("build-cwn-id", flag.ExitOnError)
	parquetDir := fs.String("parquet-dir", os.Getenv("FINEWEB2_TRAIN_DIR"), "FineWeb2 Parquet シャードフォルダ (または FINEWEB2_TRAIN_DIR)")
	dictPath := fs.String("dict", "", "クリーン辞書 rev_dict.bin パス")
	connPath := fs.String("conn", "", "連接行列 connection.bin パス")
	vocabPath := fs.String("vocab", "", "クリーン語彙 fixed_vocab.txt パス")
	assetsDir := fs.String("assets", defaultAssetsDir(), "char_keep.bin / exclude_*.txt を含むアセットフォルダ")
	outDir := fs.String("out", "", "出力フォルダ (cwn1/cwn2/cwn3)")
	workDir := fs.String("work", defaultScratchDir("cwn_id_work"), "一時作業フォルダ (完了後削除)")
	pythonExe := fs.String("python", defaultPythonExe(), "Python 実行ファイル")
	streamPy := fs.String("stream-py", defaultStreamPy(), "stream_parquet.py パス")
	threads := fs.Int("threads", 12, "並列ワーカー数")
	minCount := fs.Int64("min-count", 3, "最小頻度")
	maxShards := fs.Int("max-shards", 0, "ベンチ/デバッグ用: 先頭 N シャードのみ実行 (0=全シャード)")
	check(fs.Parse(args))
	requireFlag(fs, "parquet-dir", *parquetDir)
	requireFlag(fs, "dict", *dictPath)
	requireFlag(fs, "conn", *connPath)
	requireFlag(fs, "vocab", *vocabPath)
	requireFlag(fs, "out", *outDir)
	parquetPythonExe = *pythonExe
	parquetStreamPy = *streamPy

	debug.SetGCPercent(100)
	debug.SetMemoryLimit(26 << 30)
	t0 := time.Now()

	parquets, err := filepath.Glob(filepath.Join(*parquetDir, "*.parquet"))
	check(err)
	sort.Strings(parquets)
	if *maxShards > 0 && *maxShards < len(parquets) {
		parquets = parquets[:*maxShards]
	}

	runsDir := filepath.Join(*workDir, "runs")
	blocksDir := filepath.Join(*workDir, "blocks")
	prefetchDir := filepath.Join(*workDir, "prefetch")
	_ = os.RemoveAll(*workDir)
	check(os.MkdirAll(runsDir, 0o755))
	check(os.MkdirAll(blocksDir, 0o755))
	check(os.MkdirAll(prefetchDir, 0o755))

	fmt.Printf("[cwn-id] using clean_dict: dict=%s vocab=%s conn=%s\n", *dictPath, *vocabPath, *connPath)
	eng := newRevEngine(
		*dictPath,
		*connPath,
		filepath.Join(*assetsDir, "char_keep.bin"),
		*vocabPath,
	)
	words, _ := loadFixedVocab(*vocabPath)
	V := len(words)
	fmt.Printf("[cwn-id] vocab V=%d (BOS=%d EOS=%d)\n", V, V, V+1)
	ex := loadExcludeSet(
		filepath.Join(*assetsDir, "exclude_norm.txt"),
		filepath.Join(*assetsDir, "exclude_keys.txt"),
	)
	bf := newBloomFilter()
	spill := newCwnSpill(uint64(V+2), runsDir, 1_500_000)

	workersArr := make([]*cwnWorker, *threads)
	for t := 0; t < *threads; t++ {
		workersArr[t] = newCwnWorker(eng, spill, V)
	}

	// バックグラウンドプリフェッチ (常に次の2シャードをローカル一時領域へ先読み)
	type pfItem struct {
		idx       int
		name      string
		localPath string
	}
	pfCh := make(chan pfItem, 2)
	go func() {
		for idx, src := range parquets {
			name := filepath.Base(src)
			dst := filepath.Join(prefetchDir, name)
			tmp := dst + ".part"
			copyFileStream(src, tmp)
			check(os.Rename(tmp, dst))
			pfCh <- pfItem{idx: idx, name: name, localPath: dst}
		}
		close(pfCh)
	}()

	blockIdx := 0
	const shardsPerBlock = 20

	for pf := range pfCh {
		ts := time.Now()
		shardKeyMap := ex.keysByShard[strings.TrimSuffix(pf.name, ".parquet")]
		pr := openParquetPipeReader(pf.localPath)

		batchCh := make(chan *rawDocBatch, *threads*2)
		var wg sync.WaitGroup
		for t := 0; t < *threads; t++ {
			wg.Add(1)
			go func(w *cwnWorker) {
				defer wg.Done()
				for b := range batchCh {
					var baseOff uint64
					if b.elemSz == 4 {
						baseOff = uint64(binary.LittleEndian.Uint32(b.offBuf[0:4]))
					} else {
						baseOff = binary.LittleEndian.Uint64(b.offBuf[0:8])
					}
					for k := 0; k < b.cnt; k++ {
						var sOff, eOff uint64
						if b.elemSz == 4 {
							sOff = uint64(binary.LittleEndian.Uint32(b.offBuf[k*4:])) - baseOff
							eOff = uint64(binary.LittleEndian.Uint32(b.offBuf[(k+1)*4:])) - baseOff
						} else {
							sOff = binary.LittleEndian.Uint64(b.offBuf[k*8:]) - baseOff
							eOff = binary.LittleEndian.Uint64(b.offBuf[(k+1)*8:]) - baseOff
						}
						doc := string(b.dataBuf[sOff:eOff])
						docID := b.startDoc + int64(k)
						splitAndNormalizeDoc(doc, eng.charKeep, w.normBuf, func(sentIdx int, rs []rune) {
							if shardKeyMap != nil {
								if _, drop := shardKeyMap[[2]int64{docID, int64(sentIdx)}]; drop {
									return
								}
							}
							h1, h2 := bloomHashesRunes(rs)
							if ex.maybeNorm(h1, h2) {
								if _, drop := ex.norms[[2]uint64{h1, h2}]; drop {
									return
								}
							}
							if bf.checkAndAddHashes(h1, h2) {
								return
							}
							w.processSentence(rs)
						})
					}
				}
			}(workersArr[t])
		}

		var docOff int64
		for {
			b := &rawDocBatch{}
			ok, cnt := pr.readNextBatch(b, docOff)
			if !ok {
				break
			}
			docOff += cnt
			batchCh <- b
		}
		close(batchCh)
		wg.Wait()
		pr.closeAndWait()
		_ = os.Remove(pf.localPath)

		var totSents int64
		for _, w := range workersArr {
			totSents += w.sents
		}
		fmt.Printf("[cwn-id] shard %d/%d (%s) docs=%d uniq_sents=%d (%.1fs, total=%.1fs)\n",
			pf.idx+1, len(parquets), pf.name, docOff, totSents, time.Since(ts).Seconds(), time.Since(t0).Seconds())

		if (pf.idx+1)%shardsPerBlock == 0 || pf.idx+1 == len(parquets) {
			for _, w := range workersArr {
				w.drain()
			}
			spill.flushAll(*threads)
			blkDir := filepath.Join(blocksDir, fmt.Sprintf("block_%03d", blockIdx))
			compactCwnRunsToBlock(runsDir, blkDir, 4)
			blockIdx++
			runtime.GC()
			fmt.Printf("[cwn-id] compacted block_%03d (%.1fs)\n", blockIdx-1, time.Since(t0).Seconds())
		}
	}

	// Bloom と revEngine を解放してから最終マージ
	bf = nil
	eng = nil
	runtime.GC()

	totCw1 := make([]int64, V+2)
	var totSents, totToks int64
	for _, w := range workersArr {
		totSents += w.sents
		totToks += w.cwToks
		for i, c := range w.cw1 {
			totCw1[i] += c
		}
	}
	totCw1[V] = totSents
	workersArr = nil
	runtime.GC()

	check(os.MkdirAll(*outDir, 0o755))
	writeNpy(filepath.Join(*outDir, "cwn1.npy"), "<i8", totCw1)
	n2, n3 := mergeCwnBlocksFinal(blocksDir, *outDir, *minCount, *threads)

	meta := map[string]any{
		"sentences":   totSents,
		"cword_total": totToks,
		"min_count":   *minCount,
		"n_cwn2":      n2,
		"n_cwn3":      n3,
		"elapsed_sec": time.Since(t0).Seconds(),
	}
	mb, _ := json.MarshalIndent(meta, "", "  ")
	check(os.WriteFile(filepath.Join(*outDir, "cwn_id_meta.json"), mb, 0o644))
	_ = os.RemoveAll(*workDir)
	fmt.Printf("[cwn-id] ALL DONE sents=%d cwn2=%d cwn3=%d (%.1fs)\n", totSents, n2, n3, time.Since(t0).Seconds())
}
