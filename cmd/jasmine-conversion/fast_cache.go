package main

// fast_cache.go: ミニキャッシュ学習の抜本高速化基盤 (0-ULP ビット完全一致保証)。
// 1) pack-samples   : samples_yomi4b の JSONL を 1 回だけパース＆左文脈事前分割してバイナリ化 (samples_yomi4b.bin)
// 2) pack-w2v-cache : samples に登場するユニーク語だけを vectors.tsv (in) + vectors_out.tsv (out) から抽出バイナリ化 (origRow 保持)
// 3) loadStatsFast  : 巨大親テーブル mmap を開かずミニキャッシュ＋w2v_minicache だけで ~1 秒起動 (V100 サーバー完結対応)
// 4) featPlan       : -cols-file で指定された任意列 (最大 382 列: w2v_out/w2v_io/w2v_iodot 含む) のみ計算・出力 (不要ブロック自動スキップ)
// 5) -out-raw       : .npz zip 圧縮/解凍を廃止し、Python が 0.01 秒で memmap できるフラット X_<split>.f32 を直接書き出し
// 6) -batch-stdin / -batch-file : 1 プロセス常駐で複数試行の thresh_map を連続高速抽出 (2試行目以降の起動コスト 0 秒)

import (
	"bufio"
	"encoding/binary"
	"encoding/gob"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"
)

// ---------------------------------------------------------------- 1) PackedSamples (samples.bin)

type PackedCand struct {
	Surf     string
	Start    int
	Len      int
	Lid      int
	Rid      int
	Cost     int
	La       int64
	Next1    string
	Next2    string
	Rest     []string
	Alts     [][2]string
	Next1Lid int
}

func toPackedCand(c Cand) PackedCand {
	return PackedCand{
		Surf: c.surf, Start: c.start, Len: c.len,
		Lid: c.lid, Rid: c.rid, Cost: c.cost, La: c.la,
		Next1: c.next1, Next2: c.next2, Rest: c.rest, Alts: c.alts, Next1Lid: c.next1Lid,
	}
}

func fromPackedCand(c PackedCand) Cand {
	return Cand{
		surf: c.Surf, start: c.Start, len: c.Len,
		lid: c.Lid, rid: c.Rid, cost: c.Cost, la: c.La,
		next1: c.Next1, next2: c.Next2, rest: c.Rest, alts: c.Alts, next1Lid: c.Next1Lid,
	}
}

type PackedRegion struct {
	Region     string
	ID         string
	Heldout    bool
	Left       string
	GoldSurfs  []string
	LeftWords  []string
	LeftCWords []string
	LeftCtx    []string
}

type PackedDecision struct {
	RegionIdx int32
	J         int32
	Gold      int32
	HasPrev   bool
	PrevSurf  string
	PrevRid   int32
	Cands     []PackedCand
}

type PackedSplit struct {
	Src       string
	Regions   []PackedRegion
	Decisions []PackedDecision
	TotalRows int64
}

type PackedSamples struct {
	Version int
	Splits  map[string]*PackedSplit
}

func loadSegStatsForPack() *Stats {
	st := &Stats{}
	st.words, _ = loadVocab()
	st.V = len(st.words)
	st.BOS, st.EOS = st.V, st.V+1
	st.id = make(map[string]int32, st.V)
	for i, w := range st.words {
		st.id[w] = int32(i)
	}
	td := tablesDir()
	st.uni = asSlice[int64](readNpy(filepath.Join(td, "uni.npy")), "<i8")
	var total float64
	for _, u := range st.uni[:st.V] {
		total += float64(u)
	}
	st.segCost = make(map[string]float64, st.V)
	for i, w := range st.words {
		if st.uni[i] > 0 && w != "<X>" {
			st.segCost[w] = -math.Log(float64(st.uni[i]) / total)
		}
	}
	st.unkCost = -math.Log(0.1 / total)
	st.cwSeg = loadCwordSegModel(statsDir())
	return st
}

func cmdPackSamples(args []string) {
	fs := flag.NewFlagSet("pack-samples", flag.ExitOnError)
	samples := fs.String("samples", filepath.Join(kkcDir(), "samples_yomi4b"), "samples フォルダ")
	out := fs.String("out", "", "出力バイナリパス (例: samples_yomi4b.bin)")
	namesCSV := fs.String("names", "train,valid", "格納するスプリット名 (カンマ区切り)")
	threads := fs.Int("threads", runtime.NumCPU(), "並列数")
	check(fs.Parse(args))
	if *out == "" {
		panic("-out is required")
	}
	t0 := time.Now()
	st := loadSegStatsForPack()
	fmt.Printf("[pack-samples] seg stats loaded %.1fs V=%d\n", time.Since(t0).Seconds(), st.V)

	names := []string{}
	for _, s := range strings.Split(*namesCSV, ",") {
		if s = strings.TrimSpace(s); s != "" {
			names = append(names, s)
		}
	}

	ps := &PackedSamples{Version: 1, Splits: map[string]*PackedSplit{}}
	// src ごとに 1 回だけ JSONL を読んで該当 split へ振り分ける
	bySrc := map[string][]string{}
	for _, name := range names {
		src := "train"
		if name == "eval" {
			src = "eval"
		} else if name != "train" && name != "valid" {
			src = name
		}
		bySrc[src] = append(bySrc[src], name)
	}

	for src, spNames := range bySrc {
		tSrc := time.Now()
		rawRegs := map[string]*region{}
		var regOrder []string
		forJSONL(filepath.Join(*samples, src+"_regions.jsonl"), func(b []byte) {
			r := &region{}
			check(json.Unmarshal(b, r))
			rawRegs[r.Region] = r
			regOrder = append(regOrder, r.Region)
		})
		// ユニーク r.Left を並列事前分割
		uniqLeft := map[string]int{}
		var leftList []string
		for _, rk := range regOrder {
			lf := rawRegs[rk].Left
			if lf != "" {
				if _, ok := uniqLeft[lf]; !ok {
					uniqLeft[lf] = len(leftList)
					leftList = append(leftList, lf)
				}
			}
		}
		type leftSegRes struct {
			words, cwords, ctx []string
		}
		segRes := make([]leftSegRes, len(leftList))
		var nextIdx atomic.Int64
		var wg sync.WaitGroup
		for w := 0; w < *threads; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				seg := &segmenter{st: st, cache: map[string][]string{}}
				for {
					lo := int(nextIdx.Add(256) - 256)
					if lo >= len(leftList) {
						return
					}
					hi := min(len(leftList), lo+256)
					for i := lo; i < hi; i++ {
						lf := leftList[i]
						lw := seg.segment(lf)
						lcw := seg.cwContentWords(lf)
						lctx := seg.leftContext(lf)
						segRes[i] = leftSegRes{
							words:  slices.Clone(lw),
							cwords: slices.Clone(lcw),
							ctx:    slices.Clone(lctx),
						}
					}
				}
			}()
		}
		wg.Wait()
		fmt.Printf("[pack-samples] src=%s regions=%d uniqLeft=%d segmented %.1fs\n",
			src, len(regOrder), len(leftList), time.Since(tSrc).Seconds())

		// 各 split の PackedSplit を準備
		regIdxMaps := map[string]map[string]int32{}
		for _, nm := range spNames {
			ps.Splits[nm] = &PackedSplit{Src: src}
			regIdxMaps[nm] = map[string]int32{}
		}
		getOrAddReg := func(nm string, r *region) int32 {
			m := regIdxMaps[nm]
			if idx, ok := m[r.Region]; ok {
				return idx
			}
			pr := PackedRegion{
				Region:  r.Region,
				ID:      r.ID,
				Heldout: r.Heldout,
				Left:    r.Left,
			}
			if len(r.GoldWords) > 0 {
				pr.GoldSurfs = make([]string, len(r.GoldWords))
				for i, gw := range r.GoldWords {
					pr.GoldSurfs[i] = gw[0].(string)
				}
			}
			if r.Left != "" {
				sr := segRes[uniqLeft[r.Left]]
				pr.LeftWords = sr.words
				pr.LeftCWords = sr.cwords
				pr.LeftCtx = sr.ctx
			}
			sp := ps.Splits[nm]
			idx := int32(len(sp.Regions))
			sp.Regions = append(sp.Regions, pr)
			m[r.Region] = idx
			return idx
		}

		// decisions JSONL を 1 パス走査
		f, err := os.Open(filepath.Join(*samples, src+"_decisions.jsonl"))
		check(err)
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<28)
		nRead := 0
		for sc.Scan() {
			var d decision
			check(json.Unmarshal(sc.Bytes(), &d))
			if len(d.Cands) < 2 {
				continue
			}
			r := rawRegs[d.Region]
			isVal := isValid(r.ID)
			for _, nm := range spNames {
				if (nm == "train" || nm == "valid") && isVal != (nm == "valid") {
					continue
				}
				rIdx := getOrAddReg(nm, r)
				pd := PackedDecision{
					RegionIdx: rIdx,
					J:         int32(d.J),
					Gold:      int32(d.Gold),
					Cands:     make([]PackedCand, len(d.Cands)),
				}
				if len(d.Prev) > 0 {
					pd.HasPrev = true
					pd.PrevSurf = d.Prev[0].(string)
					pd.PrevRid = int32(d.Prev[4].(float64))
				}
				for k, c := range d.Cands {
					pd.Cands[k] = toPackedCand(c)
				}
				sp := ps.Splits[nm]
				sp.Decisions = append(sp.Decisions, pd)
				sp.TotalRows += int64(len(d.Cands))
			}
			nRead++
			if nRead%100000 == 0 {
				fmt.Printf("[pack-samples] src=%s parsed %d decisions %.1fs\n", src, nRead, time.Since(tSrc).Seconds())
			}
		}
		check(sc.Err())
		f.Close()
		for _, nm := range spNames {
			sp := ps.Splits[nm]
			fmt.Printf("[pack-samples] split=%s regions=%d decisions=%d rows=%d\n",
				nm, len(sp.Regions), len(sp.Decisions), sp.TotalRows)
		}
	}

	check(os.MkdirAll(filepath.Dir(*out), 0o755))
	of, err := os.Create(*out)
	check(err)
	bw := bufio.NewWriterSize(of, 8<<20)
	check(gob.NewEncoder(bw).Encode(ps))
	check(bw.Flush())
	check(of.Close())
	fi, _ := os.Stat(*out)
	fmt.Printf("[pack-samples] DONE -> %s (%.1f MB, %.1fs)\n", *out, float64(fi.Size())/1e6, time.Since(t0).Seconds())
}

func loadPackedSamples(path string) *PackedSamples {
	t0 := time.Now()
	f, err := os.Open(path)
	check(err)
	defer f.Close()
	br := bufio.NewReaderSize(f, 8<<20)
	var ps PackedSamples
	check(gob.NewDecoder(br).Decode(&ps))
	fmt.Printf("[samples:bin] loaded %s splits=%d in %.2fs\n", path, len(ps.Splits), time.Since(t0).Seconds())
	return &ps
}

// ---------------------------------------------------------------- 2) W2V MiniCache (in + out, origRow 保持)

const w2vCacheMagic = "W2VC0001"

func collectWordsFromPackedSamples(ps *PackedSamples) map[string]struct{} {
	words := make(map[string]struct{}, 200_000)
	add := func(w string) {
		if w != "" {
			words[numClass(w)] = struct{}{}
		}
	}
	for _, sp := range ps.Splits {
		for i := range sp.Regions {
			r := &sp.Regions[i]
			for _, w := range r.GoldSurfs {
				add(w)
			}
			for _, w := range r.LeftWords {
				add(w)
			}
			for _, w := range r.LeftCWords {
				add(w)
			}
			for _, w := range r.LeftCtx {
				add(w)
			}
		}
		for i := range sp.Decisions {
			d := &sp.Decisions[i]
			if d.HasPrev {
				add(d.PrevSurf)
			}
			for k := range d.Cands {
				c := &d.Cands[k]
				add(c.Surf)
				add(c.Next1)
				add(c.Next2)
				for _, w := range c.Rest {
					add(w)
				}
				for _, a := range c.Alts {
					add(a[0])
					add(a[1])
				}
			}
		}
	}
	return words
}

func scanFilteredVectorsTSV(path string, want map[string]struct{}) (words []string, origRows []int32, mat []float32, dim int) {
	f, err := os.Open(path)
	check(err)
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	rowIdx := 0
	for sc.Scan() {
		line := sc.Text()
		w, rest, ok := strings.Cut(line, "\t")
		if !ok {
			rowIdx++
			continue
		}
		if dim == 0 {
			dim = len(strings.Split(rest, " "))
		}
		if _, hit := want[w]; hit {
			fs := strings.Split(rest, " ")
			if len(fs) != dim {
				panic(fmt.Sprintf("%s row %d dim %d != %d", path, rowIdx, len(fs), dim))
			}
			words = append(words, w)
			origRows = append(origRows, int32(rowIdx))
			for _, s := range fs {
				x, err := strconv.ParseFloat(s, 64)
				check(err)
				mat = append(mat, float32(x))
			}
		}
		rowIdx++
	}
	check(sc.Err())
	return words, origRows, mat, dim
}

func writeW2VBlock(bw *bufio.Writer, words []string, origRows []int32, mat []float32, dim int) {
	var hdr [8]byte
	binary.LittleEndian.PutUint32(hdr[0:4], uint32(len(words)))
	binary.LittleEndian.PutUint32(hdr[4:8], uint32(dim))
	_, err := bw.Write(hdr[:])
	check(err)
	var b4 [4]byte
	for i, w := range words {
		binary.LittleEndian.PutUint32(b4[:], uint32(len(w)))
		_, err = bw.Write(b4[:])
		check(err)
		_, err = bw.WriteString(w)
		check(err)
		binary.LittleEndian.PutUint32(b4[:], uint32(origRows[i]))
		_, err = bw.Write(b4[:])
		check(err)
	}
	if len(mat) > 0 {
		raw := unsafe.Slice((*byte)(unsafe.Pointer(&mat[0])), len(mat)*4)
		_, err = bw.Write(raw)
		check(err)
	}
}

func readW2VBlock(br *bufio.Reader, load bool) *Vectors {
	var hdr [8]byte
	_, err := io.ReadFull(br, hdr[:])
	check(err)
	n := int(binary.LittleEndian.Uint32(hdr[0:4]))
	dim := int(binary.LittleEndian.Uint32(hdr[4:8]))
	if n == 0 || dim == 0 {
		return nil
	}
	var v *Vectors
	if load {
		v = &Vectors{
			index:   make(map[string]int, n),
			dim:     dim,
			origRow: make([]int32, n),
			mat:     make([]float32, n*dim),
		}
	}
	var b4 [4]byte
	var wbuf []byte
	for i := 0; i < n; i++ {
		_, err = io.ReadFull(br, b4[:])
		check(err)
		wl := int(binary.LittleEndian.Uint32(b4[:]))
		if cap(wbuf) < wl {
			wbuf = make([]byte, wl)
		}
		wbuf = wbuf[:wl]
		_, err = io.ReadFull(br, wbuf)
		check(err)
		_, err = io.ReadFull(br, b4[:])
		check(err)
		if load {
			v.index[string(wbuf)] = i
			v.origRow[i] = int32(binary.LittleEndian.Uint32(b4[:]))
		}
	}
	byteLen := int64(n) * int64(dim) * 4
	if load {
		raw := unsafe.Slice((*byte)(unsafe.Pointer(&v.mat[0])), byteLen)
		_, err = io.ReadFull(br, raw)
		check(err)
		v.rebuildUnit()
		return v
	}
	_, err = io.CopyN(io.Discard, br, byteLen)
	check(err)
	return nil
}

func cmdPackW2VCache(args []string) {
	fs := flag.NewFlagSet("pack-w2v-cache", flag.ExitOnError)
	samplesBin := fs.String("samples-bin", "", "pack-samples が出力したバイナリ")
	out := fs.String("out", "", "出力 w2v ミニキャッシュバイナリパス (例: w2v_minicache.bin)")
	includeOut := fs.Bool("include-out", true, "vectors_out.tsv も同梱する (w2v_out / w2v_io / w2v_iodot 対応)")
	check(fs.Parse(args))
	if *samplesBin == "" || *out == "" {
		panic("-samples-bin and -out are required")
	}
	t0 := time.Now()
	ps := loadPackedSamples(*samplesBin)
	want := collectWordsFromPackedSamples(ps)
	fmt.Printf("[pack-w2v-cache] collected %d unique normalized words\n", len(want))

	inPath := filepath.Join(statsDir(), "vectors.tsv")
	wIn, oIn, mIn, dIn := scanFilteredVectorsTSV(inPath, want)
	fmt.Printf("[pack-w2v-cache] in (%s): matched %d / %d (dim=%d) %.1fs\n", inPath, len(wIn), len(want), dIn, time.Since(t0).Seconds())

	var wOut []string
	var oOut []int32
	var mOut []float32
	var dOut int
	if *includeOut {
		outPath := filepath.Join(statsDir(), "vectors_out.tsv")
		if _, err := os.Stat(outPath); err == nil {
			wOut, oOut, mOut, dOut = scanFilteredVectorsTSV(outPath, want)
			fmt.Printf("[pack-w2v-cache] out (%s): matched %d / %d (dim=%d) %.1fs\n", outPath, len(wOut), len(want), dOut, time.Since(t0).Seconds())
		}
	}

	check(os.MkdirAll(filepath.Dir(*out), 0o755))
	of, err := os.Create(*out)
	check(err)
	bw := bufio.NewWriterSize(of, 8<<20)
	_, err = bw.WriteString(w2vCacheMagic)
	check(err)
	writeW2VBlock(bw, wIn, oIn, mIn, dIn)
	writeW2VBlock(bw, wOut, oOut, mOut, dOut)
	check(bw.Flush())
	check(of.Close())
	fi, _ := os.Stat(*out)
	fmt.Printf("[pack-w2v-cache] DONE -> %s (%.1f MB, %.1fs)\n", *out, float64(fi.Size())/1e6, time.Since(t0).Seconds())
}

func loadW2VMiniCache(path string, loadOut bool) (*Vectors, *Vectors) {
	t0 := time.Now()
	f, err := os.Open(path)
	check(err)
	defer f.Close()
	br := bufio.NewReaderSize(f, 8<<20)
	var magic [8]byte
	_, err = io.ReadFull(br, magic[:])
	check(err)
	if string(magic[:]) != w2vCacheMagic {
		panic("bad w2v cache magic: " + path)
	}
	vIn := readW2VBlock(br, true)
	vOut := readW2VBlock(br, loadOut)
	nIn, nOut := 0, 0
	if vIn != nil {
		nIn = len(vIn.index)
	}
	if vOut != nil {
		nOut = len(vOut.index)
	}
	fmt.Printf("[w2v:cache] loaded %s in=%d out=%d (loadOut=%v) in %.2fs\n", path, nIn, nOut, loadOut, time.Since(t0).Seconds())
	return vIn, vOut
}

// ---------------------------------------------------------------- 3) loadStatsFast (親 mmap ゼロ・~1秒起動)

func loadStatsFast(w2vCachePath string, needOut, needSeg, needConn bool) *Stats {
	t0 := time.Now()
	st := &Stats{}
	st.words, _ = loadVocab()
	st.V = len(st.words)
	st.BOS, st.EOS = st.V, st.V+1
	if st.V+2 >= (1 << shift) {
		panic(fmt.Sprintf("vocab overflow: V+2=%d >= 1<<%d", st.V+2, shift))
	}
	st.id = make(map[string]int32, st.V)
	for i, w := range st.words {
		st.id[w] = int32(i)
	}
	td := tablesDir()
	st.uni = asSlice[int64](readNpy(filepath.Join(td, "uni.npy")), "<i8")
	st.df = asSlice[int64](readNpy(filepath.Join(td, "df.npy")), "<i8")
	c := asSlice[bool](readNpy(filepath.Join(td, "content.npy")), "|b1")
	st.isContent = append(append([]bool{}, c...), false, false)

	sum, err := os.ReadFile(filepath.Join(td, "summary.txt"))
	check(err)
	ns := strings.Fields(strings.SplitN(string(sum), "sentences=", 2)[1])[0]
	st.N, err = strconv.ParseInt(ns, 10, 64)
	check(err)

	st.own = map[string][]string{}
	if _, err := os.Stat(filepath.Join(td, "own.jsonl")); err == nil {
		forJSONL(filepath.Join(td, "own.jsonl"), func(b []byte) {
			var r struct {
				ID    string   `json:"id"`
				Words []string `json:"words"`
			}
			check(jsonUnmarshal(b, &r))
			st.own[r.ID] = r.Words
		})
	}
	if needSeg {
		var total float64
		for _, u := range st.uni[:st.V] {
			total += float64(u)
		}
		st.segCost = make(map[string]float64, st.V)
		for i, w := range st.words {
			if st.uni[i] > 0 && w != "<X>" {
				st.segCost[w] = -math.Log(float64(st.uni[i]) / total)
			}
		}
		st.unkCost = -math.Log(0.1 / total)
	}

	// NGrams のメタ情報のみロード (wk/ck は loadMiniCache で上書きされる)
	if ctBytes, err := os.ReadFile(filepath.Join(td, "char_total.txt")); err == nil {
		ct, err2 := strconv.ParseInt(strings.TrimSpace(string(ctBytes)), 10, 64)
		check(err2)
		ng := &NGrams{
			st:         st,
			wordN:      envInt("KKC_WORD_N", 3),
			charN:      envInt("KKC_CHAR_N", 4),
			wordMaxN:   envInt("KKC_WORD_MAX_N", 3),
			charTotal:  ct,
			ownSurface: map[string]string{},
		}
		for _, u := range st.uni[:st.V] {
			ng.tokens += u
		}
		ng.tokens += st.N
		if _, err := os.Stat(filepath.Join(td, "own_surface.jsonl")); err == nil {
			forJSONL(filepath.Join(td, "own_surface.jsonl"), func(b []byte) {
				var r struct {
					ID      string `json:"id"`
					Surface string `json:"surface"`
				}
				check(jsonUnmarshal(b, &r))
				ng.ownSurface[r.ID] = r.Surface
			})
		}
		st.ng = ng
	}

	if needConn {
		st.conn = loadMatrix()
	}

	// CWordNGrams のメタ (cword_meta.json / cword_total.txt / own_cword.jsonl) のみロード (keys/counts は loadMiniCache で上書き)
	cd := os.Getenv("KKC_CWORD_DIR")
	if cd == "" {
		cd = filepath.Join(corpusDir(), "tables_cword")
	}
	if _, err := os.Stat(cd); err == nil {
		cw := &CWordNGrams{
			ownWords: map[string][]string{},
			ownCache: map[string]*CWordOwn{},
		}
		if b, err := os.ReadFile(filepath.Join(cd, "cword_meta.json")); err == nil {
			check(json.Unmarshal(b, &cw.meta))
			cw.sentences = cw.meta.Sentences
			cw.total = cw.meta.CWordTotal
		}
		if cw.total == 0 {
			if b, err := os.ReadFile(filepath.Join(cd, "cword_total.txt")); err == nil {
				cw.total, err = strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64)
				check(err)
			}
		}
		if _, err := os.Stat(filepath.Join(cd, "own_cword.jsonl")); err == nil {
			forJSONL(filepath.Join(cd, "own_cword.jsonl"), func(b []byte) {
				var r struct {
					ID     string   `json:"id"`
					CWords []string `json:"cwords"`
				}
				check(jsonUnmarshal(b, &r))
				cw.ownWords[r.ID] = r.CWords
			})
		}
		if cw.total > 0 {
			st.cwng = cw
			if needSeg {
				st.cwSeg = loadCwordSegModel(statsDir())
			}
		}
	}

	if w2vCachePath != "" {
		st.vec, st.vecOut = loadW2VMiniCache(w2vCachePath, needOut)
	}
	fmt.Printf("[stats:fast] loaded %.2fs V=%d N=%d cols=%d (needOut=%v needSeg=%v)\n",
		time.Since(t0).Seconds(), st.V, st.N, featureCount(st), needOut, needSeg)
	return st
}

// ---------------------------------------------------------------- 4) featPlan (-cols-file 連動・自動ブロック・スキップ)

type featPlan struct {
	fullNames  []string
	selNames   []string
	selIdx     []int
	outCols    int
	needCooc   bool
	needLnear  bool
	needRight  bool
	needW2VIn  bool
	needNgram  bool
	needCngram bool
	needRfar     bool
	needRalt     bool
	needRaltLp   bool
	needRaltClp  bool
	needRaltPmi  bool
	needRaltCos  bool
	needConn     bool
	needLag    bool
	needLrPmi  bool
	needLrN    bool
	needLrCos  bool
	needCbnd   bool
	needMitPMI bool
	needMitNG  bool
	needMitCNG bool
	needMitLRP bool
	needMitCB  bool
	needMitW2V bool
	needCWN    bool
	needCtype  bool
	needW2VOut bool
	needW2VIO  bool
	needW2VID  bool
}

func loadColsFile(path string) []string {
	b, err := os.ReadFile(path)
	check(err)
	var arr []string
	if err := json.Unmarshal(b, &arr); err == nil && len(arr) > 0 {
		return arr
	}
	var obj map[string]json.RawMessage
	check(json.Unmarshal(b, &obj))
	for _, k := range []string{"cols", "maj2_155", "selected_cols"} {
		if raw, ok := obj[k]; ok {
			if err := json.Unmarshal(raw, &arr); err == nil && len(arr) > 0 {
				return arr
			}
		}
	}
	panic("could not parse column list from " + path)
}

func colsNeedW2VOut(cols []string) bool {
	if len(cols) == 0 {
		return os.Getenv("KKC_NO_W2V_OUT") != "1"
	}
	w2v2Set := make(map[string]bool, len(w2v2Cols))
	for _, c := range w2v2Cols {
		w2v2Set[c] = true
	}
	for _, c := range cols {
		if w2v2Set[c] {
			return true
		}
	}
	return false
}

func colsNeedConn(cols []string) bool {
	if len(cols) == 0 {
		return true
	}
	for _, c := range cols {
		if strings.HasPrefix(c, "conn.") {
			return true
		}
	}
	return false
}

func buildFeatPlan(st *Stats, selCols []string) *featPlan {
	full := featureNames(st)
	if len(selCols) == 0 {
		selCols = full
	}
	idxMap := make(map[string]int, len(full))
	for i, n := range full {
		idxMap[n] = i
	}
	selIdx := make([]int, len(selCols))
	selSet := make(map[string]bool, len(selCols))
	for i, c := range selCols {
		idx, ok := idxMap[c]
		if !ok {
			panic(fmt.Sprintf("requested column not in featureNames (total=%d): %s", len(full), c))
		}
		selIdx[i] = idx
		selSet[c] = true
	}

	hasAny := func(names ...string) bool {
		for _, n := range names {
			if selSet[n] {
				return true
			}
		}
		return false
	}
	hasPrefix := func(pre string) bool {
		for c := range selSet {
			if strings.HasPrefix(c, pre) {
				return true
			}
		}
		return false
	}

	p := &featPlan{
		fullNames: full,
		selNames:  selCols,
		selIdx:    selIdx,
		outCols:   len(selCols),
	}
	p.needCooc = hasAny("cooc.pmi_max", "cooc.pmi_mean", "cooc.pmi_max_n2", "cooc.n_pairs", "cooc.log_n_max",
		"cooc.d_pmi_max", "cooc.d_pmi_mean", "cooc.d_pmi_max_n2", "cooc.d_n_pairs", "cooc.d_log_n_max")
	p.needLnear = hasAny("lnear.pmi_max", "lnear.n_pairs", "lnear.d_pmi_max", "lnear.d_n_pairs")
	p.needRight = hasAny("right.pmi_max", "right.n_pairs", "right.d_pmi_max", "right.d_n_pairs")
	p.needW2VIn = hasPrefix("vec_w2v.")
	p.needNgram = hasAny("ngram.lp_c", "ngram.lp_n1", "ngram.lp_n2", "ngram.lp_mean",
		"ngram.d_lp_mean", "ngram.lp_c_minus_d0", "ngram.d_lp_n1", "ngram.d_lp_n2",
		"ngram.log_tri_c", "ngram.log_tri_n1", "ngram.log_tri_n2",
		"ngram.d_log_tri_c", "ngram.d_log_tri_n1", "ngram.d_log_tri_n2", "ngram.n_terms")
	p.needCngram = hasAny("cngram.lp_first", "cngram.lp_word_mean", "cngram.lp_next_first", "cngram.lp_next_mean",
		"cngram.lp_window_mean", "cngram.lp_window_sum",
		"cngram.d_lp_first", "cngram.d_lp_word_mean", "cngram.d_lp_next_first", "cngram.d_lp_next_mean",
		"cngram.d_lp_window_mean", "cngram.d_lp_window_sum")
	p.needRfar = hasAny("rfar.pmi_max", "rfar.pmi_mean", "rfar.pmi_max_n2", "rfar.n_pairs", "rfar.log_n_max", "rfar.n_words",
		"rfar.d_pmi_max", "rfar.d_pmi_mean", "rfar.d_pmi_max_n2", "rfar.d_n_pairs", "rfar.d_log_n_max")
	p.needRaltLp = hasAny("ralt.lp_max", "ralt.d_lp_max", "ralt.lp_gain")
	p.needRaltClp = hasAny("ralt.clp_max", "ralt.d_clp_max", "ralt.clp_gain")
	p.needRaltPmi = hasAny("ralt.pmi_max", "ralt.d_pmi_max", "ralt.pmi_gain")
	p.needRaltCos = hasAny("ralt.cos_max", "ralt.d_cos_max", "ralt.cos_gain")
	p.needRalt = p.needRaltLp || p.needRaltClp || p.needRaltPmi || p.needRaltCos
	p.needConn = hasPrefix("conn.")
	p.needLag = selSet["lag.la_no_wcost"]
	p.needLrN = selSet["lr.n_words"]
	p.needLrPmi = hasAny(ablLrPmiCols[1:]...)
	p.needLrCos = hasAny(ablLrCosCols...)
	p.needCbnd = hasAny(ablCbndCols...)
	p.needMitPMI = hasAny(
		"cooc.sppmi_max", "cooc.d_sppmi_max", "cooc.sppmi_mean", "cooc.d_sppmi_mean", "cooc.sppmi_decay_sum", "cooc.d_sppmi_decay_sum",
		"lnear.sppmi_max", "lnear.d_sppmi_max",
		"right.sppmi_max", "right.d_sppmi_max",
		"rfar.sppmi_max", "rfar.d_sppmi_max", "rfar.sppmi_mean", "rfar.d_sppmi_mean", "rfar.sppmi_decay_sum", "rfar.d_sppmi_decay_sum",
	)
	p.needMitNG = hasAny(
		"ralt.sppmi_max", "ralt.d_sppmi_max", "ralt.sppmi_gain",
		"ralt.clp_max_full", "ralt.d_clp_max_full", "ralt.clp_gain_z",
		"ralt.wlp_max", "ralt.d_wlp_max", "ralt.lp_max_eos", "ralt.d_lp_max_eos", "ralt.lp_gain_z",
		"ngram.lp_c_safe", "ngram.lp_c_safe_minus_d0",
		"ngram.lp_mean_safe", "ngram.d_lp_mean_safe",
		"ngram.lp_n1_eos", "ngram.d_lp_n1_eos",
		"ngram.lp_chain_eos", "ngram.d_lp_chain_eos",
		"ngram.log_tri_n1_eos", "ngram.d_log_tri_n1_eos",
	)
	p.needMitCNG = hasAny("cngram.lp_next_first_eos", "cngram.d_lp_next_first_eos", "cngram.lp_next_mean_eos", "cngram.d_lp_next_mean_eos")
	p.needMitLRP = hasAny(
		"lr.sppmi_max", "lr.d_sppmi_max", "lr.sppmi_top2_sum", "lr.d_sppmi_top2_sum",
		"lr.sppmi_pos_sum", "lr.d_sppmi_pos_sum", "lr.sppmi_mean", "lr.d_sppmi_mean",
		"lr.sppmi_decay_sum", "lr.d_sppmi_decay_sum", "lr.fpmi_mean", "lr.d_fpmi_mean", "lr.fpmi_min", "lr.d_fpmi_min",
	)
	p.needMitCB = hasAny("cbnd.left_sppmi", "cbnd.d_left_sppmi", "cbnd.right_sppmi", "cbnd.d_right_sppmi", "cbnd.both_sppmi_sum", "cbnd.d_both_sppmi_sum")
	p.needMitW2V = hasAny(ablMitVecCols...)
	p.needCWN = hasAny(cwnCols...)
	p.needCtype = hasAny(ctypeCols...)
	p.needW2VOut = hasAny(w2v2Cols[0:27]...)
	p.needW2VIO = hasAny(w2v2Cols[27:54]...)
	p.needW2VID = hasAny(w2v2Cols[54:81]...)

	fmt.Printf("[feat:plan] outCols=%d/%d skip: conn=%v lag=%v lrPmi=%v rfar=%v ralt=%v mitPMI=%v mitLRP=%v cwn=%v ctype=%v w2v2=(out:%v,io:%v,id:%v)\n",
		p.outCols, len(full), !p.needConn, !p.needLag, !p.needLrPmi, !p.needRfar, !p.needRalt,
		!p.needMitPMI, !p.needMitLRP, !p.needCWN, !p.needCtype, p.needW2VOut, p.needW2VIO, p.needW2VID)
	return p
}

// ---------------------------------------------------------------- 5) -out-raw 直接書き出し + 常駐バッチ

type rawSplitMeta struct {
	NDecs int   `json:"n_decs"`
	NRows int64 `json:"n_rows"`
}

type rawFeatMeta struct {
	Cols   []string                `json:"cols"`
	Splits map[string]rawSplitMeta `json:"splits"`
}

func writeRawSplit(st *Stats, name string, sp *PackedSplit, plan *featPlan, outDir string, threads int, writeLabels bool) rawSplitMeta {
	t0 := time.Now()
	nDecs := len(sp.Decisions)
	outCols := plan.outCols
	xPath := filepath.Join(outDir, fmt.Sprintf("X_%s.f32", name))
	xf, err := os.Create(xPath)
	check(err)
	bw := bufio.NewWriterSize(xf, 8<<20)

	var groups, d0s, golds []int64
	var ys []int8
	if writeLabels {
		groups = make([]int64, nDecs)
		d0s = make([]int64, nDecs)
		golds = make([]int64, nDecs)
		ys = make([]int8, 0, sp.TotalRows)
	}

	const batchSize = 8192
	var totalRows int64
	for start := 0; start < nDecs; start += batchSize {
		end := min(nDecs, start+batchSize)
		bn := end - start
		batchX := make([][]float32, bn)
		batchD0 := make([]int, bn)

		var next atomic.Int64
		var wg sync.WaitGroup
		for w := 0; w < threads; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				var lastSid string
				var wOwn *Own
				var wNgo *ngOwn
				var wCwo *CWordOwn
				var candsBuf []Cand
				var prefixCtx, prefixWords []string
				for {
					lo := int(next.Add(64) - 64)
					if lo >= bn {
						return
					}
					hi := min(bn, lo+64)
					for idx := lo; idx < hi; idx++ {
						pd := &sp.Decisions[start+idx]
						pr := &sp.Regions[pd.RegionIdx]
						sid := ""
						if sp.Src != "eval" {
							sid = pr.ID
						}
						if wOwn == nil || sid != lastSid {
							wOwn = newOwn(st, sid)
							wNgo = nil
							if wOwn.active && st.ng != nil {
								wNgo = st.ng.own(sid)
							}
							wCwo = nil
							if st.cwng != nil && sid != "" {
								wCwo = st.cwng.Own(sid)
							}
							lastSid = sid
						}
						prefixWords = prefixWords[:0]
						prefixCtx = prefixCtx[:0]
						jLim := int(pd.J)
						if jLim > len(pr.GoldSurfs) {
							jLim = len(pr.GoldSurfs)
						}
						for i := 0; i < jLim; i++ {
							s := pr.GoldSurfs[i]
							prefixWords = append(prefixWords, s)
							if isContent(s) {
								prefixCtx = append(prefixCtx, s)
							}
						}
						var prev *string
						prevRid := 0
						if pd.HasPrev {
							p := pd.PrevSurf
							prev = &p
							prevRid = int(pd.PrevRid)
						}
						K := len(pd.Cands)
						if cap(candsBuf) < K {
							candsBuf = make([]Cand, K)
						}
						candsBuf = candsBuf[:K]
						for k := 0; k < K; k++ {
							candsBuf[k] = fromPackedCand(pd.Cands[k])
						}
						fc := &fctx{
							st: st, own: wOwn, ngOwn: wNgo, cwOwn: wCwo,
							ctx: pr.LeftCtx, prefixCtx: prefixCtx,
							prev: prev, prevRid: prevRid, regStart: pd.J == 0,
							left: pr.Left, leftWords: pr.LeftWords, prefix: prefixWords, leftCWords: pr.LeftCWords,
						}
						xOut, d0 := decisionFeaturesPlan(fc, candsBuf, plan)
						batchX[idx] = xOut
						batchD0[idx] = d0
					}
				}
			}()
		}
		wg.Wait()

		for idx := 0; idx < bn; idx++ {
			x := batchX[idx]
			if len(x) > 0 {
				raw := unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), len(x)*4)
				_, err = bw.Write(raw)
				check(err)
			}
			pd := &sp.Decisions[start+idx]
			K := len(pd.Cands)
			totalRows += int64(K)
			if writeLabels {
				gi := start + idx
				groups[gi] = int64(K)
				d0s[gi] = int64(batchD0[idx])
				golds[gi] = int64(pd.Gold)
				for k := 0; k < K; k++ {
					if k == int(pd.Gold) {
						ys = append(ys, 1)
					} else {
						ys = append(ys, 0)
					}
				}
			}
		}
	}
	check(bw.Flush())
	check(xf.Close())

	if writeLabels {
		writeNpy(filepath.Join(outDir, name+"_groups.npy"), "<i8", groups)
		writeNpy(filepath.Join(outDir, name+"_d0.npy"), "<i8", d0s)
		writeNpy(filepath.Join(outDir, name+"_gold.npy"), "<i8", golds)
		writeNpy(filepath.Join(outDir, name+"_y.npy"), "|i1", ys)
	}
	fmt.Printf("[raw:%s] decs=%d rows=%d cols=%d (%.1f MB) in %.2fs\n",
		name, nDecs, totalRows, outCols, float64(totalRows*int64(outCols)*4)/1e6, time.Since(t0).Seconds())
	return rawSplitMeta{NDecs: nDecs, NRows: totalRows}
}

// ---------------------------------------------------------------- 6) 常駐バッチモード用スナップショット管理

type miniCacheSnapshot struct {
	bk, pk, wk, ck, cwk         []uint64
	bc64, pc64, wc64, cc64, cwc []int64
	maxes                       map[string]int64
	biEff, wEff, pEff, cEff     []float32
	cwEff, vEff                 []float32
	vInIndex                    map[string]int
	vInMat                      []float32
	vInOrig                     []int32
	vInDim                      int
	vOutIndex                   map[string]int
	vOutMat                     []float32
	vOutOrig                    []int32
	vOutDim                     int
	symSign                     []float32
}

func loadSymSignF32(path string, expectedDim int) []float32 {
	b, err := os.ReadFile(path)
	check(err)
	if len(b)%4 != 0 {
		panic(fmt.Sprintf("symSign file size %d not multiple of 4", len(b)))
	}
	n := len(b) / 4
	if expectedDim > 0 && n != expectedDim {
		panic(fmt.Sprintf("symSign dim=%d != expected %d", n, expectedDim))
	}
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		v := math.Float32frombits(binary.LittleEndian.Uint32(b[i*4 : i*4+4]))
		if v != 1.0 && v != -1.0 {
			panic(fmt.Sprintf("symSign[%d]=%v not in {+1,-1}", i, v))
		}
		out[i] = v
	}
	return out
}

func buildSymOutVectors(vIn *Vectors, symSign []float32) *Vectors {
	if vIn == nil {
		return nil
	}
	if len(vIn.index) == 0 || len(vIn.mat) == 0 {
		return &Vectors{index: map[string]int{}, dim: vIn.dim}
	}
	d := vIn.dim
	if len(symSign) != d {
		panic(fmt.Sprintf("symSign dim %d != vIn.dim %d", len(symSign), d))
	}
	nRows := len(vIn.mat) / d
	matOut := make([]float32, len(vIn.mat))
	for r := 0; r < nRows; r++ {
		off := r * d
		for k := 0; k < d; k++ {
			matOut[off+k] = vIn.mat[off+k] * symSign[k]
		}
	}
	idxOut := make(map[string]int, len(vIn.index))
	for w, r := range vIn.index {
		idxOut[w] = r
	}
	vOut := &Vectors{
		index:   idxOut,
		dim:     d,
		mat:     matOut,
		origRow: vIn.origRow,
	}
	vOut.rebuildUnit()
	return vOut
}

func captureMiniCacheSnapshot(st *Stats, maxes map[string]int64, scoreDir string) *miniCacheSnapshot {
	snap := &miniCacheSnapshot{
		bk:    slices.Clone(st.bk),
		bc64:  slices.Clone(st.bc64),
		pk:    slices.Clone(st.pk),
		pc64:  slices.Clone(st.pc64),
		maxes: map[string]int64{},
	}
	for k, v := range maxes {
		snap.maxes[k] = v
	}
	if st.ng != nil {
		snap.wk = slices.Clone(st.ng.wk)
		snap.wc64 = slices.Clone(st.ng.wc64)
		snap.ck = slices.Clone(st.ng.ck)
		snap.cc64 = slices.Clone(st.ng.cc64)
	}
	if st.cwng != nil {
		snap.cwk = slices.Clone(st.cwng.keys)
		snap.cwc = slices.Clone(st.cwng.counts64)
	}
	if scoreDir != "" {
		loadOpt := func(fn string) []float32 {
			p := filepath.Join(scoreDir, fn)
			if _, err := os.Stat(p); err == nil {
				return asSlice[float32](readNpy(p), "<f4")
			}
			return nil
		}
		snap.biEff = loadOpt("bi_eff.npy")
		snap.wEff = loadOpt("word_eff.npy")
		snap.pEff = loadOpt("pair_eff.npy")
		snap.cEff = loadOpt("char_eff.npy")
		snap.cwEff = loadOpt("cword_eff.npy")
		snap.vEff = loadOpt("w2v_eff.npy")
	}
	if st.vec != nil {
		snap.vInIndex = make(map[string]int, len(st.vec.index))
		for k, v := range st.vec.index {
			snap.vInIndex[k] = v
		}
		snap.vInMat = slices.Clone(st.vec.mat)
		snap.vInOrig = slices.Clone(st.vec.origRow)
		snap.vInDim = st.vec.dim
	}
	if st.vecOut != nil {
		snap.vOutIndex = make(map[string]int, len(st.vecOut.index))
		for k, v := range st.vecOut.index {
			snap.vOutIndex[k] = v
		}
		snap.vOutMat = slices.Clone(st.vecOut.mat)
		snap.vOutOrig = slices.Clone(st.vecOut.origRow)
		snap.vOutDim = st.vecOut.dim
	}
	return snap
}

func filterCopyByEff(keys []uint64, cnts []int64, eff []float32, th float64) ([]uint64, []int64) {
	if th <= 0 || len(eff) == 0 {
		return slices.Clone(keys), slices.Clone(cnts)
	}
	ok := 0
	for _, e := range eff {
		if float64(e) >= th {
			ok++
		}
	}
	nk := make([]uint64, 0, ok)
	nc := make([]int64, 0, ok)
	for i, e := range eff {
		if float64(e) >= th {
			nk = append(nk, keys[i])
			nc = append(nc, cnts[i])
		}
	}
	return nk, nc
}

func (snap *miniCacheSnapshot) restoreAndFilter(st *Stats, thMap map[string]float64, quantCounts, quantW2V string, w2vDim int) {
	st.biQuant = nil
	st.pairQuant = nil
	st.prob8Mode = false
	st.biHash = nil
	st.pairHash = nil
	st.bk, st.bc64 = filterCopyByEff(snap.bk, snap.bc64, snap.biEff, thMap["wng"])
	st.pk, st.pc64 = filterCopyByEff(snap.pk, snap.pc64, snap.pEff, thMap["pmi"])
	if st.ng != nil {
		st.ng.wordQuant = nil
		st.ng.charQuant = nil
		st.ng.prob8Mode = false
		st.ng.wordHash = nil
		st.ng.charHash = nil
		st.ng.wk, st.ng.wc64 = filterCopyByEff(snap.wk, snap.wc64, snap.wEff, thMap["wng"])
		st.ng.ck, st.ng.cc64 = filterCopyByEff(snap.ck, snap.cc64, snap.cEff, thMap["chr"])
	}
	if st.cwng != nil {
		st.cwng.quant = nil
		st.cwng.prob8Mode = false
		st.cwng.cwHash = nil
		st.cwng.keys, st.cwng.counts64 = filterCopyByEff(snap.cwk, snap.cwc, snap.cwEff, thMap["cwn"])
	}
	w2vTh := thMap["w2v"]
	restoreVec := func(origIdx map[string]int, origMat []float32, origRow []int32, srcDim int, syncWith map[string]int) *Vectors {
		if len(origIdx) == 0 {
			return nil
		}
		useDim := srcDim
		if w2vDim > 0 {
			if w2vDim > srcDim {
				panic(fmt.Sprintf("w2v_dim=%d > source dim=%d", w2vDim, srcDim))
			}
			useDim = w2vDim
		}
		idx := make(map[string]int, len(origIdx))
		for w, r := range origIdx {
			if syncWith != nil {
				// vecOut は pack.go / prune_stream.go と同様に vecIn の語彙集合と単語文字列キーで厳密同期する
				if _, keep := syncWith[w]; !keep {
					continue
				}
			} else if w2vTh > 0 && len(snap.vEff) > 0 {
				orig := r
				if origRow != nil {
					orig = int(origRow[r])
				}
				if orig < 0 || orig >= len(snap.vEff) || float64(snap.vEff[orig]) < w2vTh {
					continue
				}
			}
			idx[w] = r
		}
		if len(idx) == 0 {
			return &Vectors{index: idx, dim: useDim}
		}
		var mat []float32
		if useDim == srcDim {
			mat = slices.Clone(origMat)
		} else {
			// 先頭 useDim 次元へスライスした上で、後段の quantizeVectors によりスライス後次元単位で再量子化
			nRows := len(origMat) / srcDim
			mat = make([]float32, nRows*useDim)
			for r := 0; r < nRows; r++ {
				copy(mat[r*useDim:(r+1)*useDim], origMat[r*srcDim:r*srcDim+useDim])
			}
		}
		v := &Vectors{
			index:   idx,
			dim:     useDim,
			mat:     mat,
			origRow: origRow,
		}
		if quantW2V != "" && quantW2V != "none" {
			quantizeVectors(v, quantW2V)
		} else {
			v.rebuildUnit()
		}
		return v
	}
	if snap.vInIndex != nil {
		st.vec = restoreVec(snap.vInIndex, snap.vInMat, snap.vInOrig, snap.vInDim, nil)
	}
	if len(snap.symSign) > 0 {
		useDim := snap.vInDim
		if w2vDim > 0 {
			useDim = w2vDim
		}
		if len(snap.symSign) < useDim {
			panic(fmt.Sprintf("symSign len=%d < useDim=%d", len(snap.symSign), useDim))
		}
		st.vecOut = buildSymOutVectors(st.vec, snap.symSign[:useDim])
	} else if snap.vOutIndex != nil {
		var syncIdx map[string]int
		if st.vec != nil {
			syncIdx = st.vec.index
		} else {
			syncIdx = map[string]int{}
		}
		st.vecOut = restoreVec(snap.vOutIndex, snap.vOutMat, snap.vOutOrig, snap.vOutDim, syncIdx)
	}
	if quantCounts != "" && quantCounts != "none" {
		applyQuantCounts(st, quantCounts, snap.maxes)
	}
	buildMiniCacheHashes(st)
}

type batchJobReq struct {
	Out         string             `json:"out"`
	Thresh      map[string]float64 `json:"thresh"`
	QuantCounts string             `json:"quant_counts"`
	QuantW2V    string             `json:"quant_w2v"`
	W2VDim      int                `json:"w2v_dim,omitempty"`
	W2VCache    string             `json:"w2v_cache,omitempty"`
	W2VSymSign  string             `json:"w2v_sym_sign,omitempty"`
	Names       []string           `json:"names"`
	WriteLabels *bool              `json:"write_labels,omitempty"`
}

func runBatchRawLoop(
	st *Stats, snap *miniCacheSnapshot, ps *PackedSamples, plan *featPlan,
	defaultNames []string, defaultQC, defaultQW string, threads int, r io.Reader,
) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	curW2VCache := ""
	curW2VSymSign := ""
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var req batchJobReq
		check(json.Unmarshal([]byte(line), &req))
		t0 := time.Now()
		if req.W2VCache != "" && req.W2VCache != curW2VCache {
			vIn, vOut := loadW2VMiniCache(req.W2VCache, false)
			if vIn == nil {
				panic("w2v_cache missing vec_in: " + req.W2VCache)
			}
			snap.vInIndex = vIn.index
			snap.vInMat = vIn.mat
			snap.vInOrig = vIn.origRow
			snap.vInDim = vIn.dim
			if vOut != nil {
				snap.vOutIndex = vOut.index
				snap.vOutMat = vOut.mat
				snap.vOutOrig = vOut.origRow
				snap.vOutDim = vOut.dim
			}
			curW2VCache = req.W2VCache
		}
		if req.W2VSymSign != "" && req.W2VSymSign != curW2VSymSign {
			snap.symSign = loadSymSignF32(req.W2VSymSign, 0)
			curW2VSymSign = req.W2VSymSign
		}
		qc := req.QuantCounts
		if qc == "" {
			qc = defaultQC
		}
		qw := req.QuantW2V
		if qw == "" {
			qw = defaultQW
		}
		nms := req.Names
		if len(nms) == 0 {
			nms = defaultNames
		}
		writeLab := true
		if req.WriteLabels != nil {
			writeLab = *req.WriteLabels
		}
		check(os.MkdirAll(req.Out, 0o755))
		snap.restoreAndFilter(st, req.Thresh, qc, qw, req.W2VDim)
		meta := rawFeatMeta{Cols: plan.selNames, Splits: map[string]rawSplitMeta{}}
		for _, nm := range nms {
			sp, ok := ps.Splits[nm]
			if !ok {
				panic("split not found in samples-bin: " + nm)
			}
			meta.Splits[nm] = writeRawSplit(st, nm, sp, plan, req.Out, threads, writeLab)
		}
		mb, err := json.MarshalIndent(meta, "", "  ")
		check(err)
		check(os.WriteFile(filepath.Join(req.Out, "meta.json"), mb, 0o644))
		resp, _ := json.Marshal(map[string]any{
			"ok":        true,
			"out":       req.Out,
			"elapsed_s": math.Round(time.Since(t0).Seconds()*100) / 100,
		})
		fmt.Println("BATCH_RESULT " + string(resp))
	}
	check(sc.Err())
}

// ---------------------------------------------------------------- 7) Phase 5: CWN ベクトル特徴量用コンテキスト ID ダンプ

const cwnCtxCols = 20

// cmdDumpCwnCtx: samples_yomi4b.bin の全決定点・全候補行について、cword.go と完全同一の内容語文脈を
// cwn_vec_data の compact_id (0=PAD/OOV, 1=BOS, 2=EOS, 3..V-1=頻度降順内容語) へマップしてフラット int32[N, 20] へ書き出す。
// 列定義 (20 int32 / row):
//   0:is_cw, 1:cid, 2:p1, 3:p2, 4:r1_eos, 5:r2_eos, 6:r1_real,
//   7..10:nearL[0..3], 11..14:nearR[0..3], 15..18:ralt_r1[0..3], 19:d0_row
func cmdDumpCwnCtx(args []string) {
	fs := flag.NewFlagSet("dump-cwn-ctx", flag.ExitOnError)
	samplesBin := fs.String("samples-bin", "", "samples_yomi4b.bin パス")
	origToCompactPath := fs.String("orig-to-compact", "", "orig_to_compact_id.npy パス")
	outDir := fs.String("out", "", "出力フォルダ")
	check(fs.Parse(args))
	if *samplesBin == "" || *origToCompactPath == "" || *outDir == "" {
		panic("dump-cwn-ctx requires -samples-bin, -orig-to-compact, -out")
	}
	names := fs.Args()
	if len(names) == 0 {
		names = []string{"train", "valid"}
	}
	t0 := time.Now()
	words, _ := loadVocab()
	V := len(words)
	w2id := make(map[string]int32, V)
	for i, w := range words {
		w2id[w] = int32(i)
	}
	o2c := asSlice[int32](readNpy(*origToCompactPath), "<i4")
	if len(o2c) < V+2 {
		panic(fmt.Sprintf("orig_to_compact len=%d < V+2=%d", len(o2c), V+2))
	}
	const (
		cPad int32 = 0
		cBos int32 = 1
		cEos int32 = 2
	)
	toCompact := func(w string) int32 {
		if w == "" {
			return cPad
		}
		if w == bosTok {
			return cBos
		}
		if w == eosTok {
			return cEos
		}
		orig, ok := w2id[w]
		if !ok || orig < 0 || int(orig) >= V {
			return cPad
		}
		cid := o2c[orig]
		if cid < 0 {
			return cPad
		}
		return cid
	}

	ps := loadPackedSamples(*samplesBin)
	check(os.MkdirAll(*outDir, 0o755))
	meta := map[string]any{
		"cols":       cwnCtxCols,
		"col_names":  []string{"is_cw", "cid", "p1", "p2", "r1_eos", "r2_eos", "r1_real", "nearL0", "nearL1", "nearL2", "nearL3", "nearR0", "nearR1", "nearR2", "nearR3", "ralt0", "ralt1", "ralt2", "ralt3", "d0_row"},
		"pad_id":     cPad,
		"bos_id":     cBos,
		"eos_id":     cEos,
		"v_orig":     V,
		"splits":     map[string]any{},
	}
	splitsMeta := meta["splits"].(map[string]any)

	for _, nm := range names {
		sp, ok := ps.Splits[nm]
		if !ok {
			panic("split not found: " + nm)
		}
		nDecs := len(sp.Decisions)
		totalRows := sp.TotalRows
		outPath := filepath.Join(*outDir, fmt.Sprintf("cwn_ctx_%s.i32", nm))
		f, err := os.Create(outPath)
		check(err)
		bw := bufio.NewWriterSize(f, 8<<20)

		rowOff := int32(0)
		var groupsSum int64
		var d0Sum int64
		rowBuf := make([]int32, cwnCtxCols)
		for di := 0; di < nDecs; di++ {
			pd := &sp.Decisions[di]
			pr := &sp.Regions[pd.RegionIdx]
			K := len(pd.Cands)
			groupsSum += int64(K)
			d0 := 0
			for k := 1; k < K; k++ {
				if pd.Cands[k].La < pd.Cands[d0].La {
					d0 = k
				}
			}
			d0Row := rowOff + int32(d0)
			d0Sum += int64(d0)

			// leftCW: pr.LeftCWords + prefix gold words (cword.go L715-727 と完全同一)
			leftCW := make([]string, 0, len(pr.LeftCWords)+int(pd.J))
			leftCW = append(leftCW, pr.LeftCWords...)
			for i := 0; i < int(pd.J) && i < len(pr.GoldSurfs); i++ {
				nw := normWord(pr.GoldSurfs[i])
				if isContentCword(nw) {
					leftCW = append(leftCW, nw)
				}
			}
			p2s, p1s := bosTok, bosTok
			if len(leftCW) >= 2 {
				p2s, p1s = leftCW[len(leftCW)-2], leftCW[len(leftCW)-1]
			} else if len(leftCW) == 1 {
				p1s = leftCW[0]
			}
			p1Id := toCompact(p1s)
			p2Id := toCompact(p2s)

			var nearL [4]int32
			nL := 0
			seenL := map[string]bool{}
			for i := len(leftCW) - 1; i >= 0 && nL < 4; i-- {
				lw := leftCW[i]
				if !seenL[lw] {
					seenL[lw] = true
					nearL[nL] = toCompact(lw)
					nL++
				}
			}

			for k := 0; k < K; k++ {
				c := &pd.Cands[k]
				cw := normWord(c.Surf)
				isCW := isContentCword(cw)
				for z := range rowBuf {
					rowBuf[z] = 0
				}
				if isCW {
					rowBuf[0] = 1
					rowBuf[1] = toCompact(cw)
				}
				rowBuf[2] = p1Id
				rowBuf[3] = p2Id

				var r1, r2 string
				var nearR [4]int32
				nR := 0
				seenR := map[string]bool{}
				for _, w := range c.Rest {
					rw := normWord(w)
					if !isContentCword(rw) {
						continue
					}
					if r1 == "" {
						r1 = rw
					} else if r2 == "" {
						r2 = rw
					}
					if nR < 4 && !seenR[rw] {
						seenR[rw] = true
						nearR[nR] = toCompact(rw)
						nR++
					}
				}
				if r1 != "" {
					rowBuf[4] = toCompact(r1)
					rowBuf[6] = rowBuf[4]
					if r2 != "" {
						rowBuf[5] = toCompact(r2)
					} else {
						rowBuf[5] = cEos
					}
				} else {
					rowBuf[4] = cEos
					rowBuf[5] = cPad
					rowBuf[6] = cPad
				}
				copy(rowBuf[7:11], nearL[:])
				copy(rowBuf[11:15], nearR[:])

				nAlt := 0
				for _, a := range c.Alts {
					if nAlt >= 4 {
						break
					}
					var a1 string
					for _, w := range a {
						if w != "" {
							nw := normWord(w)
							if isContentCword(nw) {
								a1 = nw
								break
							}
						}
					}
					if a1 != "" {
						rowBuf[15+nAlt] = toCompact(a1)
						nAlt++
					}
				}
				rowBuf[19] = d0Row

				raw := unsafe.Slice((*byte)(unsafe.Pointer(&rowBuf[0])), cwnCtxCols*4)
				_, err = bw.Write(raw)
				check(err)
			}
			rowOff += int32(K)
		}
		check(bw.Flush())
		check(f.Close())
		if int64(rowOff) != totalRows {
			panic(fmt.Sprintf("split %s rowOff=%d != totalRows=%d", nm, rowOff, totalRows))
		}
		splitsMeta[nm] = map[string]any{
			"n_decs":     nDecs,
			"n_rows":     totalRows,
			"groups_sum": groupsSum,
			"d0_sum":     d0Sum,
			"file":       filepath.Base(outPath),
		}
		fmt.Printf("[dump-cwn-ctx:%s] decs=%d rows=%d -> %s\n", nm, nDecs, totalRows, outPath)
	}
	mb, err := json.MarshalIndent(meta, "", "  ")
	check(err)
	check(os.WriteFile(filepath.Join(*outDir, "cwn_ctx_meta.json"), mb, 0o644))
	fmt.Printf("[dump-cwn-ctx] DONE in %.2fs\n", time.Since(t0).Seconds())
}
