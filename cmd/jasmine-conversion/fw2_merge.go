package main

import (
	"bufio"
	"container/heap"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// ---------------------------------------------------------------- 128B 固定ヘッダ .npy ストリームライタ

func npyHeader128(descr string, n int64) []byte {
	dict := fmt.Sprintf("{'descr': '%s', 'fortran_order': False, 'shape': (%d,), }", descr, n)
	if len(dict) > 117 {
		panic(fmt.Sprintf("npyHeader128 overflow: %d", len(dict)))
	}
	var h [128]byte
	copy(h[:8], "\x93NUMPY\x01\x00")
	binary.LittleEndian.PutUint16(h[8:10], 118)
	copy(h[10:], dict)
	for i := 10 + len(dict); i < 127; i++ {
		h[i] = ' '
	}
	h[127] = '\n'
	return h[:]
}

type npyStreamWriter struct {
	f     *os.File
	bw    *bufio.Writer
	descr string
	count int64
	buf   [8]byte
}

func newNpyStreamWriter(path, descr string) *npyStreamWriter {
	check(os.MkdirAll(filepath.Dir(path), 0o755))
	f, err := os.Create(path)
	check(err)
	_, err = f.Write(npyHeader128(descr, 0))
	check(err)
	return &npyStreamWriter{
		f:     f,
		bw:    bufio.NewWriterSize(f, 4<<20),
		descr: descr,
	}
}

func (w *npyStreamWriter) writeU64(v uint64) {
	binary.LittleEndian.PutUint64(w.buf[:], v)
	_, err := w.bw.Write(w.buf[:])
	check(err)
	w.count++
}

func (w *npyStreamWriter) writeI64(v int64) {
	binary.LittleEndian.PutUint64(w.buf[:], uint64(v))
	_, err := w.bw.Write(w.buf[:])
	check(err)
	w.count++
}

func (w *npyStreamWriter) flush() {
	check(w.bw.Flush())
}

func (w *npyStreamWriter) close() int64 {
	check(w.bw.Flush())
	_, err := w.f.Seek(0, io.SeekStart)
	check(err)
	_, err = w.f.Write(npyHeader128(w.descr, w.count))
	check(err)
	check(w.f.Close())
	return w.count
}

// ---------------------------------------------------------------- K-way 最小ヒープ

type blockReader struct {
	f     *os.File
	br    *bufio.Reader
	prevK uint64
	cur   rec64
	ok    bool
}

func openBlockReader(path string) *blockReader {
	return openBlockReaderSize(path, 4<<20)
}

func openBlockReaderSize(path string, bufSize int) *blockReader {
	f, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		panic(err)
	}
	br := &blockReader{
		f:  f,
		br: bufio.NewReaderSize(f, bufSize),
	}
	br.next()
	if !br.ok {
		_ = f.Close()
		return nil
	}
	return br
}

func openSectionBlockReader(r io.Reader, bufSize int) *blockReader {
	br := &blockReader{
		br: bufio.NewReaderSize(r, bufSize),
	}
	br.next()
	if !br.ok {
		return nil
	}
	return br
}

func (r *blockReader) next() {
	dk, err := binary.ReadUvarint(r.br)
	if err == io.EOF {
		r.ok = false
		return
	}
	check(err)
	c, err := binary.ReadUvarint(r.br)
	check(err)
	r.prevK += dk
	r.cur = rec64{
		k: r.prevK,
		c: int64(c),
	}
	r.ok = true
}

func (r *blockReader) close() {
	if r.f != nil {
		_ = r.f.Close()
		r.f = nil
	}
}

type readerHeap []*blockReader

func (h readerHeap) Len() int           { return len(h) }
func (h readerHeap) Less(i, j int) bool { return h[i].cur.k < h[j].cur.k }
func (h readerHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *readerHeap) Push(x any)        { *h = append(*h, x.(*blockReader)) }
func (h *readerHeap) Pop() any {
	old := *h
	n := len(old)
	it := old[n-1]
	*h = old[:n-1]
	return it
}

func mergeHeapToWriter(h readerHeap, bw *bufio.Writer) int64 {
	heap.Init(&h)
	var varBuf [20]byte
	prevK := uint64(0)
	var uniq int64
	for len(h) > 0 {
		minKey := h[0].cur.k
		var sumC int64
		for len(h) > 0 && h[0].cur.k == minKey {
			top := h[0]
			sumC += top.cur.c
			top.next()
			if top.ok {
				heap.Fix(&h, 0)
			} else {
				top.close()
				heap.Pop(&h)
			}
		}
		n1 := binary.PutUvarint(varBuf[:], minKey-prevK)
		n2 := binary.PutUvarint(varBuf[n1:], uint64(sumC))
		_, err := bw.Write(varBuf[:n1+n2])
		check(err)
		prevK = minKey
		uniq++
	}
	return uniq
}

// ---------------------------------------------------------------- ローカル 64 バケットハッシュ集計 (wordgram / charhash 用)

type hashSpill64 struct {
	dir   string
	name  string
	files [spillBuckets]*os.File
	bw    [spillBuckets]*bufio.Writer
	mu    [spillBuckets]sync.Mutex
}

func newHashSpill64(dir, name string) *hashSpill64 {
	check(os.MkdirAll(dir, 0o755))
	return &hashSpill64{dir: dir, name: name}
}

func (hs *hashSpill64) add(k uint64, c int64) {
	b := int(k >> 58)
	var buf [16]byte
	binary.LittleEndian.PutUint64(buf[0:8], k)
	binary.LittleEndian.PutUint64(buf[8:16], uint64(c))
	w := hs.bw[b]
	if w == nil {
		f, err := os.Create(filepath.Join(hs.dir, fmt.Sprintf("%s_%03d.bin", hs.name, b)))
		check(err)
		hs.files[b] = f
		w = bufio.NewWriterSize(f, 1<<20)
		hs.bw[b] = w
	}
	_, err := w.Write(buf[:])
	check(err)
}

func (hs *hashSpill64) finalize(keysPath, countsPath string) int64 {
	for b := 0; b < spillBuckets; b++ {
		if hs.bw[b] != nil {
			check(hs.bw[b].Flush())
			check(hs.files[b].Close())
			hs.bw[b] = nil
			hs.files[b] = nil
		}
	}
	kw := newNpyStreamWriter(keysPath, "<u8")
	cw := newNpyStreamWriter(countsPath, "<i8")

	const window = 6
	jobs := make(chan int, spillBuckets)
	var resCh [spillBuckets]chan []rec64
	for b := 0; b < spillBuckets; b++ {
		resCh[b] = make(chan []rec64, 1)
	}
	initWin := min(window, spillBuckets)
	for b := 0; b < initWin; b++ {
		jobs <- b
	}
	if initWin == spillBuckets {
		close(jobs)
	}

	var wg sync.WaitGroup
	for w := 0; w < window; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for b := range jobs {
				fn := filepath.Join(hs.dir, fmt.Sprintf("%s_%03d.bin", hs.name, b))
				data, err := os.ReadFile(fn)
				if err != nil {
					if os.IsNotExist(err) {
						resCh[b] <- nil
						continue
					}
					panic(err)
				}
				n := len(data) / 16
				recs := make([]rec64, n)
				for i := 0; i < n; i++ {
					recs[i] = rec64{
						k: binary.LittleEndian.Uint64(data[i*16:]),
						c: int64(binary.LittleEndian.Uint64(data[i*16+8:])),
					}
				}
				data = nil
				check(os.Remove(fn))
				tmp := make([]rec64, n)
				merged := radixSortMergeRec64(recs, tmp)
				out := slices.Clone(merged)
				resCh[b] <- out
			}
		}()
	}

	for b := 0; b < spillBuckets; b++ {
		merged := <-resCh[b]
		for _, r := range merged {
			kw.writeU64(r.k)
			cw.writeI64(r.c)
		}
		if nxt := b + window; nxt < spillBuckets {
			jobs <- nxt
			if nxt == spillBuckets-1 {
				close(jobs)
			}
		}
	}
	wg.Wait()
	n := kw.close()
	cw.close()
	return n
}

func wordHash2(a, b int) uint64 {
	h := uint64(2 + 16)
	h = h*mult ^ uint64(a)
	h = h*mult ^ uint64(b)
	return h
}

func wordHash3(a, b, c int) uint64 {
	h := uint64(3 + 16)
	h = h*mult ^ uint64(a)
	h = h*mult ^ uint64(b)
	h = h*mult ^ uint64(c)
	return h
}

type charExtRec struct {
	codes [4]uint32
	cnt   int64
}

func cmpCharExtKey(a, b charExtRec) int {
	for j := 0; j < 4; j++ {
		if a.codes[j] < b.codes[j] {
			return -1
		}
		if a.codes[j] > b.codes[j] {
			return 1
		}
	}
	return 0
}

func writeCharRevExt(path string, recs []charExtRec) {
	if len(recs) == 0 {
		_ = os.Remove(path)
		return
	}
	slices.SortFunc(recs, cmpCharExtKey)
	f, err := os.Create(path)
	check(err)
	bw := bufio.NewWriterSize(f, 1<<20)
	var buf [24]byte
	for _, r := range recs {
		for j := 0; j < 4; j++ {
			binary.LittleEndian.PutUint32(buf[j*4:], r.codes[j])
		}
		binary.LittleEndian.PutUint64(buf[16:24], uint64(r.cnt))
		_, err = bw.Write(buf[:])
		check(err)
	}
	check(bw.Flush())
	check(f.Close())
}

func readCharRevExt(path string) []charExtRec {
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		panic(err)
	}
	n := len(data) / 24
	out := make([]charExtRec, n)
	for i := 0; i < n; i++ {
		for j := 0; j < 4; j++ {
			out[i].codes[j] = binary.LittleEndian.Uint32(data[i*24+j*4:])
		}
		out[i].cnt = int64(binary.LittleEndian.Uint64(data[i*24+16:]))
	}
	return out
}

type blockMeta struct {
	BlockID           int     `json:"block_id"`
	Shards            int     `json:"shards"`
	Sentences         int64   `json:"sentences"`
	UniqueSentences   int64   `json:"unique_sentences"`
	SkippedDup        int64   `json:"skipped_dup"`
	SkippedExcl       int64   `json:"skipped_excl"`
	Tokens            int64   `json:"tokens"`
	Chars             int64   `json:"chars"`
	CWordContentToks  int64   `json:"cword_content_tokens"`
	ElapsedSec        float64 `json:"elapsed_sec"`
}

func runMergeFw2(blocksRoot, outTrainDir, outParentDir, vocabPath, vecSrcPath, scratchDir string, parentMin, trainMin int64, deleteBlocks bool) {
	t0 := time.Now()
	entries, err := os.ReadDir(blocksRoot)
	check(err)
	var blockDirs []string
	for _, e := range entries {
		if e.IsDir() && strings.HasPrefix(e.Name(), "block_") && !strings.HasSuffix(e.Name(), ".tmp") {
			blockDirs = append(blockDirs, filepath.Join(blocksRoot, e.Name()))
		}
	}
	sort.Strings(blockDirs)
	if len(blockDirs) == 0 {
		panic("no block_* directories found in " + blocksRoot)
	}
	fmt.Printf("mergeFw2: found %d blocks, parentMin=%d trainMin=%d deleteBlocks=%v\n",
		len(blockDirs), parentMin, trainMin, deleteBlocks)

	// 1. 固定語彙 & 配列統計合算
	words, _ := loadFixedVocab(vocabPath)
	V := len(words)
	uni := make([]int64, V+2)
	df := make([]int64, V+2)
	content := make([]bool, V)
	for i, w := range words {
		content[i] = isContent(w)
	}

	var totSents, totTokens, totChars, totCwContent int64
	var latestCharMapPath string
	var latestCharMapSize int64
	for _, bd := range blockDirs {
		bMetaBytes, err := os.ReadFile(filepath.Join(bd, "meta.json"))
		check(err)
		var bm blockMeta
		check(json.Unmarshal(bMetaBytes, &bm))
		totSents += bm.UniqueSentences
		totTokens += bm.Tokens
		totChars += bm.Chars
		totCwContent += bm.CWordContentToks

		u, d := loadUniDfBin(filepath.Join(bd, "uni_df.bin"))
		if len(u) != V+2 {
			panic(fmt.Sprintf("uni_df len mismatch in %s: %d vs %d", bd, len(u), V+2))
		}
		for i := range uni {
			uni[i] += u[i]
			df[i] += d[i]
		}
		cmPath := filepath.Join(bd, "chars_map.bin")
		if st, err := os.Stat(cmPath); err == nil && st.Size() >= latestCharMapSize {
			latestCharMapPath = cmPath
			latestCharMapSize = st.Size()
		}
	}
	cwordTotal := totCwContent + totSents

	cm := loadCharIDMapper(latestCharMapPath)
	allRunes := cm.snapshotRunes()

	// 出力フォルダ初期化
	writeBaseDir := func(dir string) {
		check(os.MkdirAll(filepath.Join(dir, "stats"), 0o755))
		check(os.MkdirAll(filepath.Join(dir, "tables"), 0o755))
		check(os.MkdirAll(filepath.Join(dir, "tables_cword"), 0o755))

		writeNpy(filepath.Join(dir, "tables", "uni.npy"), "<i8", uni)
		writeNpy(filepath.Join(dir, "tables", "df.npy"), "<i8", df)
		writeNpyBool(filepath.Join(dir, "tables", "content.npy"), content)
		check(os.WriteFile(filepath.Join(dir, "tables", "char_total.txt"), []byte(strconv.FormatInt(totChars, 10)), 0o644))
		check(os.WriteFile(filepath.Join(dir, "tables", "own.jsonl"), []byte{}, 0o644))
		check(os.WriteFile(filepath.Join(dir, "tables", "own_surface.jsonl"), []byte{}, 0o644))
		check(os.WriteFile(filepath.Join(dir, "tables_cword", "cword_total.txt"), []byte(strconv.FormatInt(cwordTotal, 10)+"\n"), 0o644))
		check(os.WriteFile(filepath.Join(dir, "tables_cword", "own_cword.jsonl"), []byte{}, 0o644))
		cm.save(filepath.Join(dir, "tables", "chars_map.bin"))

		// unigram.tsv (必ず fixed_vocab の 0..V-1 順を厳守!)
		uf, err := os.Create(filepath.Join(dir, "stats", "unigram.tsv"))
		check(err)
		bw := bufio.NewWriterSize(uf, 4<<20)
		for i, w := range words {
			fmt.Fprintf(bw, "%s\t%d\n", w, uni[i])
		}
		check(bw.Flush())
		check(uf.Close())
	}

	writeBaseDir(outTrainDir)
	if outParentDir != "" {
		writeBaseDir(outParentDir)
	}

	// vectors.tsv のコピー (trainDir へ)
	vecCount := 0
	if vecSrcPath != "" {
		if vf, err := os.Open(vecSrcPath); err == nil {
			dstVec := filepath.Join(outTrainDir, "stats", "vectors.tsv")
			dfOut, err := os.Create(dstVec)
			check(err)
			_, err = io.CopyBuffer(dfOut, vf, make([]byte, 4<<20))
			check(err)
			check(dfOut.Close())
			_ = vf.Close()

			// count lines
			vf2, err := os.Open(dstVec)
			check(err)
			sc := bufio.NewScanner(vf2)
			sc.Buffer(make([]byte, 1<<20), 1<<24)
			for sc.Scan() {
				vecCount++
			}
			check(sc.Err())
			_ = vf2.Close()
		}
	}

	// 2. ローカル一時ハッシュ spill (wordgram / charhash)
	localHashDir := filepath.Join(scratchDir, "merge_hash_tmp")
	_ = os.RemoveAll(localHashDir)
	check(os.MkdirAll(localHashDir, 0o755))
	wgTrainSpill := newHashSpill64(localHashDir, "wg_tr")
	chTrainSpill := newHashSpill64(localHashDir, "ch_tr")
	var wgParSpill, chParSpill *hashSpill64
	if outParentDir != "" {
		wgParSpill = newHashSpill64(localHashDir, "wg_pa")
		chParSpill = newHashSpill64(localHashDir, "ch_pa")
	}

	// 3. テーブルごとに b = 0..63 を K-way ストリーミングマージ
	type tableCounts struct {
		parTotal   int64
		trainTotal int64
		trainGe2   int64
		parGe2     int64
	}
	var statsByKind [numKinds]tableCounts

	relPaths := [numKinds][2]string{
		kindBigram:  {filepath.Join("tables", "bigram_keys.npy"), filepath.Join("tables", "bigram_counts.npy")},
		kindTrigram: {filepath.Join("tables", "trigram_keys.npy"), filepath.Join("tables", "trigram_counts.npy")},
		kindPair:    {filepath.Join("tables", "pair_keys.npy"), filepath.Join("tables", "pair_counts.npy")},
		kindChar:    {filepath.Join("tables", "char_rev_keys.npy"), filepath.Join("tables", "char_rev_counts.npy")},
		kindCword:   {filepath.Join("tables_cword", "cwordgram_keys.npy"), filepath.Join("tables_cword", "cwordgram_counts.npy")},
	}

	for kindIdx := 0; kindIdx < numKinds; kindIdx++ {
		kName := kindNames[kindIdx]
		tk0 := time.Now()
		trKW := newNpyStreamWriter(filepath.Join(outTrainDir, relPaths[kindIdx][0]), "<u8")
		trCW := newNpyStreamWriter(filepath.Join(outTrainDir, relPaths[kindIdx][1]), "<i8")
		var paKW, paCW *npyStreamWriter
		if outParentDir != "" {
			paKW = newNpyStreamWriter(filepath.Join(outParentDir, relPaths[kindIdx][0]), "<u8")
			paCW = newNpyStreamWriter(filepath.Join(outParentDir, relPaths[kindIdx][1]), "<i8")
		}

		for b := 0; b < spillBuckets; b++ {
			var h readerHeap
			var openPaths []string
			for _, bd := range blockDirs {
				bp := filepath.Join(bd, fmt.Sprintf("%s_%03d.bin", kName, b))
				if r := openBlockReader(bp); r != nil {
					h = append(h, r)
					openPaths = append(openPaths, bp)
				}
			}
			heap.Init(&h)
			for len(h) > 0 {
				minKey := h[0].cur.k
				var sumC int64
				for len(h) > 0 && h[0].cur.k == minKey {
					top := h[0]
					sumC += top.cur.c
					top.next()
					if top.ok {
						heap.Fix(&h, 0)
					} else {
						top.close()
						heap.Pop(&h)
					}
				}
				if outParentDir != "" && sumC >= parentMin {
					paKW.writeU64(minKey)
					paCW.writeI64(sumC)
					statsByKind[kindIdx].parTotal++
					if sumC >= 2 {
						statsByKind[kindIdx].parGe2++
					}
					switch kindIdx {
					case kindBigram:
						wgParSpill.add(wordHash2(int(minKey>>shift), int(minKey&idMask)), sumC)
					case kindTrigram:
						wgParSpill.add(wordHash3(int(minKey>>(2*shift)), int((minKey>>shift)&idMask), int(minKey&idMask)), sumC)
					case kindChar:
						chParSpill.add(charHash(unpackCharRevCodes(minKey, allRunes)), sumC)
					}
				}
				if sumC >= trainMin {
					trKW.writeU64(minKey)
					trCW.writeI64(sumC)
					statsByKind[kindIdx].trainTotal++
					if sumC >= 2 {
						statsByKind[kindIdx].trainGe2++
					}
					switch kindIdx {
					case kindBigram:
						wgTrainSpill.add(wordHash2(int(minKey>>shift), int(minKey&idMask)), sumC)
					case kindTrigram:
						wgTrainSpill.add(wordHash3(int(minKey>>(2*shift)), int((minKey>>shift)&idMask), int(minKey&idMask)), sumC)
					case kindChar:
						chTrainSpill.add(charHash(unpackCharRevCodes(minKey, allRunes)), sumC)
					}
				}
			}
			trKW.flush()
			trCW.flush()
			if paKW != nil {
				paKW.flush()
				paCW.flush()
			}
			if deleteBlocks {
				for _, bp := range openPaths {
					check(os.Remove(bp))
				}
			}
		}

		// kindChar なら char_ext.bin も処理する
		if kindIdx == kindChar {
			extMap := map[[4]uint32]int64{}
			for _, bd := range blockDirs {
				ep := filepath.Join(bd, "char_ext.bin")
				data, err := os.ReadFile(ep)
				if err != nil {
					continue
				}
				for i := 0; i+24 <= len(data); i += 24 {
					var key [4]uint32
					for j := 0; j < 4; j++ {
						key[j] = binary.LittleEndian.Uint32(data[i+j*4:])
					}
					cnt := int64(binary.LittleEndian.Uint64(data[i+16:]))
					extMap[key] += cnt
				}
				if deleteBlocks {
					_ = os.Remove(ep)
				}
			}
			var parExt, trainExt []charExtRec
			for key, sumC := range extMap {
				var codes []uint64
				for j := 0; j < 4 && key[j] != 0; j++ {
					codes = append(codes, uint64(key[j]))
				}
				h := charHash(codes)
				if outParentDir != "" && sumC >= parentMin {
					chParSpill.add(h, sumC)
					parExt = append(parExt, charExtRec{codes: key, cnt: sumC})
				}
				if sumC >= trainMin {
					chTrainSpill.add(h, sumC)
					trainExt = append(trainExt, charExtRec{codes: key, cnt: sumC})
				}
			}
			writeCharRevExt(filepath.Join(outTrainDir, "tables", "char_rev_ext.bin"), trainExt)
			if outParentDir != "" {
				writeCharRevExt(filepath.Join(outParentDir, "tables", "char_rev_ext.bin"), parExt)
			}
		}

		trKW.close()
		trCW.close()
		if paKW != nil {
			paKW.close()
			paCW.close()
		}
		fmt.Printf("[merge] %-8s done in %.1fs: train=%d parent=%d\n",
			kName, time.Since(tk0).Seconds(), statsByKind[kindIdx].trainTotal, statsByKind[kindIdx].parTotal)
	}

	// 4. wordgram / char_keys のハッシュ表をバケット別ソートして書き出し
	nWordTrain := wgTrainSpill.finalize(
		filepath.Join(outTrainDir, "tables", "wordgram_keys.npy"),
		filepath.Join(outTrainDir, "tables", "wordgram_counts.npy"),
	)
	nCharTrain := chTrainSpill.finalize(
		filepath.Join(outTrainDir, "tables", "char_keys.npy"),
		filepath.Join(outTrainDir, "tables", "char_counts.npy"),
	)
	if outParentDir != "" {
		wgParSpill.finalize(
			filepath.Join(outParentDir, "tables", "wordgram_keys.npy"),
			filepath.Join(outParentDir, "tables", "wordgram_counts.npy"),
		)
		chParSpill.finalize(
			filepath.Join(outParentDir, "tables", "char_keys.npy"),
			filepath.Join(outParentDir, "tables", "char_counts.npy"),
		)
	}
	_ = os.RemoveAll(localHashDir)

	// 5. メタデータ (summary.txt / cword_meta.json)
	writeMetaFiles := func(dir string, st [numKinds]tableCounts, isParent bool) {
		nBi := st[kindBigram].trainTotal
		nPair := st[kindPair].trainTotal
		nPair2 := st[kindPair].trainGe2
		nCw := st[kindCword].trainTotal
		nCw2 := st[kindCword].trainGe2
		if isParent {
			nBi = st[kindBigram].parTotal
			nPair = st[kindPair].parTotal
			nPair2 = st[kindPair].parGe2
			nCw = st[kindCword].parTotal
			nCw2 = st[kindCword].parGe2
		}
		statsSum := fmt.Sprintf("sentences=%d tokens=%d types=%d vectors=%d", totSents, totTokens, V, vecCount)
		check(os.WriteFile(filepath.Join(dir, "stats", "summary.txt"), []byte(statsSum+"\n"), 0o644))

		tabSum := fmt.Sprintf("sentences=%d vocab=%d oov_tokens=0 bigrams=%d pairs=%d pairs>=2=%d own=0/0 elapsed_s=%.0f",
			totSents, V, nBi, nPair, nPair2, time.Since(t0).Seconds())
		check(os.WriteFile(filepath.Join(dir, "tables", "summary.txt"), []byte(tabSum+"\n"), 0o644))

		cmeta := map[string]any{
			"order":          3,
			"sentences":      totSents,
			"content_tokens": totCwContent,
			"cword_total":    cwordTotal,
			"unique_keys":    nCw,
			"ge2_keys":       nCw2,
			"elapsed_sec":    time.Since(t0).Seconds(),
		}
		mb, err := json.MarshalIndent(cmeta, "", "  ")
		check(err)
		check(os.WriteFile(filepath.Join(dir, "tables_cword", "cword_meta.json"), append(mb, '\n'), 0o644))
	}

	writeMetaFiles(outTrainDir, statsByKind, false)
	if outParentDir != "" {
		writeMetaFiles(outParentDir, statsByKind, true)
	}
	fmt.Printf("DONE mergeFw2 in %.1fs: sents=%d tokens=%d wordgram=%d char=%d cword=%d\n",
		time.Since(t0).Seconds(), totSents, totTokens, nWordTrain, nCharTrain, statsByKind[kindCword].trainTotal)
}

func cmdMergeFw2(args []string) {
	fs := flag.NewFlagSet("merge-fw2", flag.ExitOnError)
	blocks := fs.String("blocks", "", "blocks root dir")
	outTrain := fs.String("out-train", "", "train tables output dir")
	outParent := fs.String("out-parent", "", "parent tables output dir (empty to skip)")
	vocab := fs.String("vocab", "", "fixed_vocab.txt")
	vec := fs.String("vec", "", "vectors.tsv to copy (optional)")
	scratch := fs.String("scratch", defaultScratchDir("fw2_merge_scratch"), "local scratch dir")
	parentMin := fs.Int64("parent-min", 3, "min count for parent tables")
	trainMin := fs.Int64("train-min", 10, "min count for train tables")
	deleteBlocks := fs.Bool("delete-blocks", true, "delete merged bucket files from blocks dir")
	check(fs.Parse(args))
	requireFlag(fs, "blocks", *blocks)
	requireFlag(fs, "out-train", *outTrain)
	requireFlag(fs, "vocab", *vocab)

	debug.SetGCPercent(100)
	debug.SetMemoryLimit(27 << 30)

	runMergeFw2(*blocks, *outTrain, *outParent, *vocab, *vec, *scratch, *parentMin, *trainMin, *deleteBlocks)
}

// ---------------------------------------------------------------- filter-parent: 親テーブルから別閾値切り出し

func filterU64I64Pair(inK, inC, outK, outC string, minCount int64, onPass func(k uint64, c int64)) (kept, ge2 int64) {
	fk, err := os.Open(inK)
	check(err)
	defer fk.Close()
	fc, err := os.Open(inC)
	check(err)
	defer fc.Close()

	// NPY ヘッダをスキップして要素数を取得
	skipHdr := func(f *os.File) int64 {
		var pre [12]byte
		_, err := io.ReadFull(f, pre[:10])
		check(err)
		if string(pre[:6]) != "\x93NUMPY" {
			panic("not npy")
		}
		var hl int64
		if pre[6] == 1 {
			hl = int64(binary.LittleEndian.Uint16(pre[8:10]))
		} else {
			_, err := io.ReadFull(f, pre[10:12])
			check(err)
			hl = int64(binary.LittleEndian.Uint32(pre[8:12]))
		}
		hdr := make([]byte, hl)
		_, err = io.ReadFull(f, hdr)
		check(err)
		arr := parseNpy(append(pre[:10], hdr...), f.Name())
		return int64(arr.n())
	}
	nK := skipHdr(fk)
	nC := skipHdr(fc)
	if nK != nC {
		panic(fmt.Sprintf("length mismatch %s (%d) vs %s (%d)", inK, nK, inC, nC))
	}

	rk := bufio.NewReaderSize(fk, 4<<20)
	rc := bufio.NewReaderSize(fc, 4<<20)
	wk := newNpyStreamWriter(outK, "<u8")
	wc := newNpyStreamWriter(outC, "<i8")

	const chunkElems = 65536
	bufK := make([]byte, chunkElems*8)
	bufC := make([]byte, chunkElems*8)
	rem := nK
	for rem > 0 {
		take := min(rem, chunkElems)
		_, err := io.ReadFull(rk, bufK[:take*8])
		check(err)
		_, err = io.ReadFull(rc, bufC[:take*8])
		check(err)
		for i := int64(0); i < take; i++ {
			k := binary.LittleEndian.Uint64(bufK[i*8:])
			c := int64(binary.LittleEndian.Uint64(bufC[i*8:]))
			if c >= minCount {
				wk.writeU64(k)
				wc.writeI64(c)
				kept++
				if c >= 2 {
					ge2++
				}
				if onPass != nil {
					onPass(k, c)
				}
			}
		}
		rem -= take
	}
	wk.close()
	wc.close()
	return kept, ge2
}

func cmdFilterParent(args []string) {
	fs := flag.NewFlagSet("filter-parent", flag.ExitOnError)
	parentDir := fs.String("parent", "", "parent tables dir")
	outDir := fs.String("out", "", "output corpus dir")
	scratch := fs.String("scratch", defaultScratchDir("fw2_filter_scratch"), "local scratch dir")
	minCount := fs.Int64("min-count", 20, "min count threshold")
	vec := fs.String("vec", "", "vectors.tsv path (optional)")
	check(fs.Parse(args))
	requireFlag(fs, "parent", *parentDir)
	requireFlag(fs, "out", *outDir)

	debug.SetGCPercent(100)
	debug.SetMemoryLimit(27 << 30)

	t0 := time.Now()
	check(os.MkdirAll(filepath.Join(*outDir, "stats"), 0o755))
	check(os.MkdirAll(filepath.Join(*outDir, "tables"), 0o755))
	check(os.MkdirAll(filepath.Join(*outDir, "tables_cword"), 0o755))

	for _, rel := range []string{
		filepath.Join("stats", "unigram.tsv"),
		filepath.Join("stats", "summary.txt"),
		filepath.Join("tables", "uni.npy"),
		filepath.Join("tables", "df.npy"),
		filepath.Join("tables", "content.npy"),
		filepath.Join("tables", "char_total.txt"),
		filepath.Join("tables", "chars_map.bin"),
		filepath.Join("tables", "own.jsonl"),
		filepath.Join("tables", "own_surface.jsonl"),
		filepath.Join("tables_cword", "cword_total.txt"),
		filepath.Join("tables_cword", "own_cword.jsonl"),
	} {
		src := filepath.Join(*parentDir, rel)
		if _, err := os.Stat(src); err == nil {
			copyFileStream(src, filepath.Join(*outDir, rel))
		}
	}
	if *vec != "" {
		copyFileStream(*vec, filepath.Join(*outDir, "stats", "vectors.tsv"))
	}

	tmpDir := filepath.Join(*scratch, fmt.Sprintf("filter_c%d_tmp", *minCount))
	_ = os.RemoveAll(tmpDir)
	wgSpill := newHashSpill64(tmpDir, "wg")
	chSpill := newHashSpill64(tmpDir, "ch")

	cm := loadCharIDMapper(filepath.Join(*parentDir, "tables", "chars_map.bin"))
	allRunes := cm.snapshotRunes()

	nBi, _ := filterU64I64Pair(
		filepath.Join(*parentDir, "tables", "bigram_keys.npy"),
		filepath.Join(*parentDir, "tables", "bigram_counts.npy"),
		filepath.Join(*outDir, "tables", "bigram_keys.npy"),
		filepath.Join(*outDir, "tables", "bigram_counts.npy"),
		*minCount,
		func(k uint64, c int64) {
			wgSpill.add(wordHash2(int(k>>shift), int(k&idMask)), c)
		},
	)
	nTri, _ := filterU64I64Pair(
		filepath.Join(*parentDir, "tables", "trigram_keys.npy"),
		filepath.Join(*parentDir, "tables", "trigram_counts.npy"),
		filepath.Join(*outDir, "tables", "trigram_keys.npy"),
		filepath.Join(*outDir, "tables", "trigram_counts.npy"),
		*minCount,
		func(k uint64, c int64) {
			wgSpill.add(wordHash3(int(k>>(2*shift)), int((k>>shift)&idMask), int(k&idMask)), c)
		},
	)
	nPair, nPair2 := filterU64I64Pair(
		filepath.Join(*parentDir, "tables", "pair_keys.npy"),
		filepath.Join(*parentDir, "tables", "pair_counts.npy"),
		filepath.Join(*outDir, "tables", "pair_keys.npy"),
		filepath.Join(*outDir, "tables", "pair_counts.npy"),
		*minCount, nil,
	)
	nCharRev, _ := filterU64I64Pair(
		filepath.Join(*parentDir, "tables", "char_rev_keys.npy"),
		filepath.Join(*parentDir, "tables", "char_rev_counts.npy"),
		filepath.Join(*outDir, "tables", "char_rev_keys.npy"),
		filepath.Join(*outDir, "tables", "char_rev_counts.npy"),
		*minCount,
		func(k uint64, c int64) {
			chSpill.add(charHash(unpackCharRevCodes(k, allRunes)), c)
		},
	)
	if extRecs := readCharRevExt(filepath.Join(*parentDir, "tables", "char_rev_ext.bin")); len(extRecs) > 0 {
		var keptExt []charExtRec
		for _, r := range extRecs {
			if r.cnt >= *minCount {
				var codes []uint64
				for j := 0; j < 4 && r.codes[j] != 0; j++ {
					codes = append(codes, uint64(r.codes[j]))
				}
				chSpill.add(charHash(codes), r.cnt)
				keptExt = append(keptExt, r)
			}
		}
		writeCharRevExt(filepath.Join(*outDir, "tables", "char_rev_ext.bin"), keptExt)
	}
	nCw, nCw2 := filterU64I64Pair(
		filepath.Join(*parentDir, "tables_cword", "cwordgram_keys.npy"),
		filepath.Join(*parentDir, "tables_cword", "cwordgram_counts.npy"),
		filepath.Join(*outDir, "tables_cword", "cwordgram_keys.npy"),
		filepath.Join(*outDir, "tables_cword", "cwordgram_counts.npy"),
		*minCount, nil,
	)

	nWord := wgSpill.finalize(filepath.Join(*outDir, "tables", "wordgram_keys.npy"), filepath.Join(*outDir, "tables", "wordgram_counts.npy"))
	nChar := chSpill.finalize(filepath.Join(*outDir, "tables", "char_keys.npy"), filepath.Join(*outDir, "tables", "char_counts.npy"))
	_ = os.RemoveAll(tmpDir)

	// メタファイル更新
	pMetaBytes, err := os.ReadFile(filepath.Join(*parentDir, "tables_cword", "cword_meta.json"))
	check(err)
	var pm map[string]any
	check(json.Unmarshal(pMetaBytes, &pm))
	pm["unique_keys"] = nCw
	pm["ge2_keys"] = nCw2
	pm["min_count"] = *minCount
	pm["elapsed_sec"] = time.Since(t0).Seconds()
	mb, err := json.MarshalIndent(pm, "", "  ")
	check(err)
	check(os.WriteFile(filepath.Join(*outDir, "tables_cword", "cword_meta.json"), append(mb, '\n'), 0o644))

	pSum, err := os.ReadFile(filepath.Join(*parentDir, "tables", "summary.txt"))
	check(err)
	sentsStr := strings.Fields(strings.SplitN(string(pSum), "sentences=", 2)[1])[0]
	vocabStr := strings.Fields(strings.SplitN(string(pSum), "vocab=", 2)[1])[0]
	tabSum := fmt.Sprintf("sentences=%s vocab=%s oov_tokens=0 bigrams=%d pairs=%d pairs>=2=%d own=0/0 elapsed_s=%.0f",
		sentsStr, vocabStr, nBi, nPair, nPair2, time.Since(t0).Seconds())
	check(os.WriteFile(filepath.Join(*outDir, "tables", "summary.txt"), []byte(tabSum+"\n"), 0o644))

	fmt.Printf("DONE filter-parent minCount=%d in %.1fs: bi=%d tri=%d word=%d pair=%d char_rev=%d char=%d cword=%d\n",
		*minCount, time.Since(t0).Seconds(), nBi, nTri, nWord, nPair, nCharRev, nChar, nCw)
}

func copyFileStream(src, dst string) {
	in, err := os.Open(src)
	check(err)
	defer in.Close()
	out, err := os.Create(dst)
	check(err)
	_, err = io.CopyBuffer(out, in, make([]byte, 4<<20))
	check(err)
	check(out.Close())
}
