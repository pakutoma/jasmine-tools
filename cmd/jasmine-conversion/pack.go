package main

// pack.go: Pack v2 (tongrams 型無劣化高圧縮バイナリ) ビルダー。
// - 後方互換なし (legacy / ovf64 / pair / vec.f32 / vec_out / vec.row / vocab_hash / content.npy を全廃)
// - 語彙 2 セグメント再付番 (ベクトルあり uni 降順 -> ベクトルなし uni 降順; vec.row 廃止)
// - 語彙文字列: 文字頻度順 1〜2B DenseByte + 16 語 Front-Coding + 21-bit 置換表 (vocab.fc)
// - 1-gram 固定表: uni.v2 (RLE+EF), df.v2 (uni-df BlockSparse), cwn1.v2 (BlockSparse)
// - N-gram: ポインタ列 EF (*.ef), 段全体 1 本 PEF (*.id.pef) + 文脈順位付け替え (w3/cw3/c3: order-1, c4: order-2)
// - count 列: ブロック 64 件 Canonical Huffman (*.cnt, log11/log9/log8 対応)
// - Word2Vec: 対称 1 本圧縮 (vec_in.{nf4|i8} + vec_in.scale + vec_sym.sign)

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
	"unsafe"
)

const (
	packVersion = 2
	idMask      = 1<<shift - 1
	charBits    = 16
	charMaxN    = 4
)

func readCountsI64(path string) []int64 {
	a := mmapNpy(path)
	if a.descr == "<i8" {
		return asSlice[int64](a, "<i8")
	}
	c32 := asSlice[int32](a, "<i4")
	out := make([]int64, len(c32))
	for i, v := range c32 {
		out[i] = int64(v)
	}
	return out
}

func makePackSpec(mode string, mx int64) *logQSpec {
	switch mode {
	case "log12":
		return newLog12Spec(mx)
	case "log11":
		return newLog11Spec(mx)
	case "log9":
		return newLogQSpec("log9", 15, 511, mx)
	case "log8":
		return newLog8Spec(mx)
	default:
		panic("unsupported Pack v2 -count-mode: " + mode)
	}
}

func cmdPack(args []string) {
	fs := flag.NewFlagSet("pack", flag.ExitOnError)
	inDir := fs.String("tables", "", "tables フォルダ (既定 <corpus>/tables)")
	cwnIDDir := fs.String("cwn-id-dir", "", "tables_cword_id フォルダ (既定 <corpus>/tables_cword_id)")
	stDir := fs.String("stats", "", "stats フォルダ (既定 <corpus>/stats)")
	outDir := fs.String("out", "", "出力フォルダ (既定 <corpus>/packed)")
	charRevDir := fs.String("char-rev-dir", "", "char_rev_{keys,counts}.npy の探索元 (既定 -tables)")
	countMode := fs.String("count-mode", "log11", "カウント圧縮方式: log12 | log11 | log9 | log8")
	w2vMode := fs.String("w2v-mode", "nf4", "W2V 量子化方式: svdp5_nf4 | nf4 | int8 | none")
	w2vWhich := fs.String("w2v-which", "sym", "W2V 対象: sym | none")
	skipTables := fs.String("skip-tables", "", "スキップするテーブル (カンマ区切り: wng,chr,cwn,w2v)")
	tmpDirFlag := fs.String("tmp-dir", "", "分割ソート・ストリーミング出力用一時フォルダ (既定 <out>/.tmp_pack)")
	doVerify := fs.Bool("verify", true, "pack 後の強化版ラウンドトリップ整合性検証を実行する")
	dumpVecs := fs.String("dump-test-vectors", "", "Go->Kotlin 照合用テストベクタ JSON の出力先 (任意)")
	check(fs.Parse(args))

	if *countMode != "log12" && *countMode != "log11" && *countMode != "log9" && *countMode != "log8" {
		panic("invalid -count-mode: " + *countMode)
	}
	if *w2vWhich != "sym" && *w2vWhich != "none" {
		panic("Pack v2 only supports -w2v-which sym|none, got: " + *w2vWhich)
	}

	t0 := time.Now()
	in := *inDir
	if in == "" {
		in = tablesDir()
	}
	sDir := *stDir
	if sDir == "" {
		sDir = statsDir()
	}
	out := *outDir
	if out == "" {
		out = filepath.Join(corpusDir(), "packed")
	}
	crDir := *charRevDir
	if crDir == "" {
		crDir = in
	}
	cwnDir := *cwnIDDir
	if cwnDir == "" {
		cwnDir = filepath.Join(filepath.Dir(in), "tables_cword_id")
	}
	skip := map[string]bool{}
	for _, s := range strings.Split(*skipTables, ",") {
		s = strings.TrimSpace(s)
		if s != "" {
			skip[s] = true
		}
	}

	_ = os.RemoveAll(out)
	check(os.MkdirAll(out, 0o755))
	tmpWork := *tmpDirFlag
	if tmpWork == "" {
		tmpWork = filepath.Join(out, ".tmp_pack")
	}
	_ = os.RemoveAll(tmpWork)
	check(os.MkdirAll(tmpWork, 0o755))
	defer os.RemoveAll(tmpWork)

	// 1. 語彙・1-gram 読込 + 2 セグメント再付番 (ベクトルあり uni 降順 -> ベクトルなし uni 降順)
	oldWords := loadVocabFrom(filepath.Join(sDir, "unigram.tsv"))
	V := len(oldWords)
	if V+2 >= (1 << shift) {
		panic(fmt.Sprintf("pack vocab overflow: V+2=%d >= 1<<%d", V+2, shift))
	}
	N := summaryInt(filepath.Join(in, "summary.txt"), "sentences")
	oldUni := readCountsI64(filepath.Join(in, "uni.npy"))
	oldDf := readCountsI64(filepath.Join(in, "df.npy"))
	if len(oldUni) < V || len(oldDf) < V {
		panic(fmt.Sprintf("uni/df len (%d/%d) < V (%d)", len(oldUni), len(oldDf), V))
	}

	useW2V := false
	if !skip["w2v"] && *w2vMode != "none" && *w2vWhich != "none" {
		useW2V = fileExists(filepath.Join(sDir, "vectors.tsv"))
	}
	var vIn *Vectors
	hasVecOld := make([]bool, V)
	vecRowOld := make([]int, V)
	for i := range vecRowOld {
		vecRowOld[i] = -1
	}
	var nv, dim int
	if useW2V {
		oldWordToID := make(map[string]int, V)
		for i, w := range oldWords {
			oldWordToID[w] = i
		}
		vIn, _ = loadVectorsOpt(filepath.Join(sDir, "vectors.tsv"), 0, nil, nil)
		if len(vIn.mat) != len(vIn.index)*vIn.dim {
			panic("vectors.tsv duplicate words")
		}
		for w, r := range vIn.index {
			oid, ok := oldWordToID[w]
			if !ok {
				panic("vector word not in vocab: " + w)
			}
			hasVecOld[oid] = true
			vecRowOld[oid] = r
		}
		nv = len(vIn.index)
		dim = vIn.dim
	}

	// 新語彙順: hasVec=true (uni 降順, oldID 昇順) -> hasVec=false (uni 降順, oldID 昇順)
	newToOld := make([]int, V)
	for i := range newToOld {
		newToOld[i] = i
	}
	sort.Slice(newToOld, func(i, j int) bool {
		a, b := newToOld[i], newToOld[j]
		if hasVecOld[a] != hasVecOld[b] {
			return hasVecOld[a]
		}
		if oldUni[a] != oldUni[b] {
			return oldUni[a] > oldUni[b]
		}
		return a < b
	})
	oldToNew := make([]int, V+2)
	for newID, oldID := range newToOld {
		oldToNew[oldID] = newID
	}
	oldToNew[V] = V     // BOS
	oldToNew[V+1] = V+1 // EOS

	// 検証: 新 ID 0..nv-1 がすべて hasVecOld==true であること
	for i := 0; i < nv; i++ {
		if !hasVecOld[newToOld[i]] {
			panic("internal error: segment 0 contains non-vector word")
		}
	}
	for i := nv; i < V; i++ {
		if hasVecOld[newToOld[i]] {
			panic("internal error: segment 1 contains vector word")
		}
	}

	newWords := make([]string, V)
	newUni := make([]uint64, V)
	dfDelta := make([]uint64, V)
	for newID, oldID := range newToOld {
		newWords[newID] = oldWords[oldID]
		u := uint64(oldUni[oldID])
		d := uint64(oldDf[oldID])
		if d > u {
			panic(fmt.Sprintf("df > uni at oldID=%d (%q): df=%d uni=%d", oldID, oldWords[oldID], d, u))
		}
		newUni[newID] = u
		dfDelta[newID] = u - d
	}

	vocBytes := writeVocabV2(filepath.Join(out, "vocab.fc"), newWords)
	uniBytes := writeUniV2(filepath.Join(out, "uni.v2"), newUni, nv)
	dfBytes := writeBlockSparseU64(filepath.Join(out, "df.v2"), dfDelta)
	fmt.Printf("[pack-v2] vocab=%.2fMB uni=%.2fMB df=%.2fMB (V=%d vecs=%d, %.1fs)\n",
		float64(vocBytes)/1e6, float64(uniBytes)/1e6, float64(dfBytes)/1e6, V, nv, time.Since(t0).Seconds())

	// 2. Word2Vec (新 ID 順 0..nv-1 に並び替え、vec.row 廃止)
	if useW2V {
		packVectorsPackV2(sDir, out, vIn, newToOld[:nv], vecRowOld, *w2vMode)
		vIn.mat = nil
		vIn = nil
		fmt.Printf("[pack-v2] w2v=%d dim=%d mode=%s (single-table sym, no vec.row, %.1fs)\n",
			nv, dim, *w2vMode, time.Since(t0).Seconds())
	}

	// 3. 語 N-gram (wng)
	logMax := map[string]int64{}
	var nW2, nW3, nW2Phantom int
	var w2Phantoms []uint64
	if !skip["wng"] && fileExists(filepath.Join(in, "bigram_keys.npy")) {
		var mx2, mx3 int64
		nW2, nW3, mx2, mx3, w2Phantoms = packWordTreeV2Stream(
			filepath.Join(in, "bigram_keys.npy"),
			filepath.Join(in, "bigram_counts.npy"),
			filepath.Join(in, "trigram_keys.npy"),
			filepath.Join(in, "trigram_counts.npy"),
			out, tmpWork, "w", V, N, *countMode, oldToNew,
		)
		nW2Phantom = len(w2Phantoms)
		logMax["w2"] = mx2
		logMax["w3"] = mx3
		fmt.Printf("[pack-v2] wng w2=%d (phantom=%d) w3=%d max=(%d,%d) (%.1fs)\n",
			nW2, nW2Phantom, nW3, mx2, mx3, time.Since(t0).Seconds())
	}

	// 4. 内容語 N-gram (cwn)
	var nCw2, nCw3, nCw2Phantom int
	var cw2Phantoms []uint64
	cwordTotalStr := "0"
	if !skip["cwn"] && fileExists(filepath.Join(cwnDir, "cwn2_keys.npy")) {
		oldCwn1 := readCountsI64(filepath.Join(cwnDir, "cwn1.npy"))
		cwn1Len := V
		if len(oldCwn1) >= V+2 {
			cwn1Len = V + 2
		}
		newCwn1 := make([]uint64, cwn1Len)
		for newID, oldID := range newToOld {
			if oldID < len(oldCwn1) {
				newCwn1[newID] = uint64(oldCwn1[oldID])
			}
		}
		if cwn1Len >= V+2 {
			// BOS (V), EOS (V+1) の内容語 1-gram 回数も無劣化で保持 (EOS の 1-gram backoff で必須)
			newCwn1[V] = uint64(oldCwn1[V])
			newCwn1[V+1] = uint64(oldCwn1[V+1])
		}
		cwn1Bytes := writeBlockSparseU64(filepath.Join(out, "cwn1.v2"), newCwn1)
		var mx2, mx3 int64
		nCw2, nCw3, mx2, mx3, cw2Phantoms = packWordTreeV2Stream(
			filepath.Join(cwnDir, "cwn2_keys.npy"),
			filepath.Join(cwnDir, "cwn2_counts.npy"),
			filepath.Join(cwnDir, "cwn3_keys.npy"),
			filepath.Join(cwnDir, "cwn3_counts.npy"),
			out, tmpWork, "cw", V, N, *countMode, oldToNew,
		)
		nCw2Phantom = len(cw2Phantoms)
		logMax["cw2"] = mx2
		logMax["cw3"] = mx3
		cwordTotalSrc := filepath.Join(filepath.Dir(in), "tables_cword", "cword_total.txt")
		if b, err := os.ReadFile(cwordTotalSrc); err == nil {
			cwordTotalStr = strings.TrimSpace(string(b))
		}
		fmt.Printf("[pack-v2] cwn cwn1=%.2fMB cw2=%d (phantom=%d) cw3=%d max=(%d,%d) (%.1fs)\n",
			float64(cwn1Bytes)/1e6, nCw2, nCw2Phantom, nCw3, mx2, mx3, time.Since(t0).Seconds())
	}

	// 5. 文字 N-gram (chr: c1 降順付番 + c3 order-1 + c4 order-2)
	var nc [4]int
	var c2Phantoms, c3Phantoms []uint64
	if !skip["chr"] && fileExists(filepath.Join(crDir, "char_rev_keys.npy")) {
		var mxCh int64
		nc, mxCh, c2Phantoms, c3Phantoms = packCharsPackV2Stream(in, crDir, out, tmpWork, *countMode)
		logMax["char"] = mxCh
		fmt.Printf("[pack-v2] chr=%v (c2_phantom=%d c3_phantom=%d) max=%d (%.1fs)\n",
			nc, len(c2Phantoms), len(c3Phantoms), mxCh, time.Since(t0).Seconds())
	}

	charTotal := "0"
	if b, err := os.ReadFile(filepath.Join(in, "char_total.txt")); err == nil {
		charTotal = strings.TrimSpace(string(b))
	}

	var meta strings.Builder
	fmt.Fprintf(&meta, "pack_version=%d\nV=%d\nN=%d\nchar_total=%s\ncword_total=%s\n", packVersion, V, N, charTotal, cwordTotalStr)
	fmt.Fprintf(&meta, "id_bits=%d\nchar_bits=%d\nchars=%d\n", shift, charBits, nc[0])
	fmt.Fprintf(&meta, "count_mode=%s\nw2v_mode=%s\nw2v_which=%s\n", *countMode, *w2vMode, *w2vWhich)
	fmt.Fprintf(&meta, "w2=%d\nw3=%d\ncw2=%d\ncw3=%d\nc2=%d\nc3=%d\nc4=%d\nvecs=%d\ndim=%d\n",
		nW2, nW3, nCw2, nCw3, nc[1], nc[2], nc[3], nv, dim)
	for _, k := range []string{"w2", "w3", "cw2", "cw3", "char"} {
		if mx, ok := logMax[k]; ok {
			fmt.Fprintf(&meta, "log_max_%s=%d\n", k, mx)
		}
	}
	check(os.WriteFile(filepath.Join(out, "meta.txt"), []byte(meta.String()), 0o644))

	// 6. 強化版 verify + テストベクタ出力
	if *doVerify || *dumpVecs != "" {
		verifyPackV2All(in, cwnDir, sDir, out, oldWords, oldToNew, newToOld, *countMode, *w2vMode, *w2vWhich,
			w2Phantoms, cw2Phantoms, c2Phantoms, c3Phantoms, *dumpVecs)
	}

	// 7. レポート出力
	files := map[string]int64{}
	var total int64
	ents, _ := os.ReadDir(out)
	for _, e := range ents {
		if info, err := e.Info(); err == nil && !e.IsDir() {
			files[e.Name()] = info.Size()
			total += info.Size()
		}
	}
	rep := map[string]any{
		"pack_version": packVersion,
		"out_dir":      out,
		"count_mode":   *countMode,
		"w2v_mode":     *w2vMode,
		"w2v_which":    *w2vWhich,
		"total_bytes":  total,
		"total_gb":     float64(total) / 1e9,
		"total_mib":    float64(total) / (1024 * 1024),
		"counts": map[string]int{
			"V": V, "w2": nW2, "w3": nW3, "w2_phantom": nW2Phantom,
			"cw2": nCw2, "cw3": nCw3, "cw2_phantom": nCw2Phantom,
			"c1": nc[0], "c2": nc[1], "c3": nc[2], "c4": nc[3],
			"c2_phantom": len(c2Phantoms), "c3_phantom": len(c3Phantoms),
			"vecs": nv, "dim": dim,
		},
		"log_max":     logMax,
		"files":       files,
		"verified":    *doVerify,
		"elapsed_sec": time.Since(t0).Seconds(),
	}
	rb, err := json.MarshalIndent(rep, "", "  ")
	check(err)
	check(os.WriteFile(filepath.Join(out, "pack_report.json"), rb, 0o644))
	fmt.Printf("[pack-v2] DONE total=%.3fGB (%.2fMiB) %.1fs\n",
		float64(total)/1e9, float64(total)/(1024*1024), time.Since(t0).Seconds())
}

// ---------------------------------------------------------------- 共通ユーティリティ

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

func loadVocabFrom(path string) []string {
	f, err := os.Open(path)
	check(err)
	defer f.Close()
	var words []string
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	for sc.Scan() {
		line := sc.Text()
		if i := strings.IndexByte(line, '\t'); i >= 0 {
			line = line[:i]
		}
		words = append(words, line)
	}
	check(sc.Err())
	return words
}

func summaryInt(path, key string) int64 {
	data, err := os.ReadFile(path)
	check(err)
	for _, f := range strings.Fields(string(data)) {
		if v, ok := strings.CutPrefix(f, key+"="); ok {
			n, err := strconv.ParseInt(v, 10, 64)
			check(err)
			return n
		}
	}
	panic(key + " not in " + path)
}

func writeRaw[T any](path string, data []T) {
	f, err := os.Create(path)
	check(err)
	w := bufio.NewWriterSize(f, 1<<22)
	_, err = w.Write(toBytes(data))
	check(err)
	check(w.Flush())
	check(f.Close())
}

func readRaw[T any](path string) []T {
	data, err := os.ReadFile(path)
	check(err)
	var zero T
	size := int(unsafe.Sizeof(zero))
	if len(data) == 0 {
		return nil
	}
	return unsafe.Slice((*T)(unsafe.Pointer(&data[0])), len(data)/size)
}

func maxI64(xs []int64) int64 {
	var mx int64
	for _, v := range xs {
		if v > mx {
			mx = v
		}
	}
	return mx
}

// ---------------------------------------------------------------- 語・内容語木 (tongrams: wng / cwn 共通)

type gramKV struct {
	k uint64
	c int64
}

func packWordTreeV2(
	biKeysPath, biCntsPath, triKeysPath, triCntsPath string,
	out, prefix string,
	V int, N int64, countMode string, oldToNew []int,
) (int, int, int64, int64, []uint64) {
	rawBK := asSlice[uint64](mmapNpy(biKeysPath), "<u8")
	rawBC := readCountsI64(biCntsPath)
	rawTK := asSlice[uint64](mmapNpy(triKeysPath), "<u8")
	rawTC := readCountsI64(triCntsPath)

	// 1. 新語彙 ID へ写像して昇順ソート
	biList := make([]gramKV, len(rawBK))
	for i, k := range rawBK {
		a := uint64(oldToNew[int(k>>shift)])
		b := uint64(oldToNew[int(k&idMask)])
		biList[i] = gramKV{k: a<<shift | b, c: rawBC[i]}
	}
	sort.Slice(biList, func(i, j int) bool { return biList[i].k < biList[j].k })

	triList := make([]gramKV, len(rawTK))
	for i, k := range rawTK {
		a := uint64(oldToNew[int(k>>(2*shift))])
		b := uint64(oldToNew[int((k>>shift)&idMask)])
		c := uint64(oldToNew[int(k&idMask)])
		triList[i] = gramKV{k: a<<(2*shift) | b<<shift | c, c: rawTC[i]}
	}
	sort.Slice(triList, func(i, j int) bool { return triList[i].k < triList[j].k })

	// 2. Prefix Closure + Suffix Closure + (BOS, BOS) の 2-gram キー集合を収集
	bos := uint64(V)
	bb := bos<<shift | bos
	extraBi := make([]uint64, 0, len(triList)/8+1)
	extraBi = append(extraBi, bb)
	biKeySetLookup := func(k uint64) bool {
		idx := sort.Search(len(biList), func(i int) bool { return biList[i].k >= k })
		return idx < len(biList) && biList[idx].k == k
	}
	for _, t := range triList {
		pref := t.k >> shift
		suff := t.k & ((uint64(1) << (2 * shift)) - 1)
		if !biKeySetLookup(pref) {
			extraBi = append(extraBi, pref)
		}
		if !biKeySetLookup(suff) {
			extraBi = append(extraBi, suff)
		}
	}
	sort.Slice(extraBi, func(i, j int) bool { return extraBi[i] < extraBi[j] })
	// ユニーク化
	uniqExtra := extraBi[:0]
	for _, k := range extraBi {
		if len(uniqExtra) == 0 || uniqExtra[len(uniqExtra)-1] != k {
			uniqExtra = append(uniqExtra, k)
		}
	}

	// biList と uniqExtra をマージして完全閉包済み 2-gram リストを構築
	grams2 := make([]gramKV, 0, len(biList)+len(uniqExtra))
	phantoms := make([]uint64, 0, len(uniqExtra))
	i1, i2 := 0, 0
	for i1 < len(biList) || i2 < len(uniqExtra) {
		if i1 < len(biList) && (i2 >= len(uniqExtra) || biList[i1].k < uniqExtra[i2]) {
			g := biList[i1]
			if g.k == bb {
				g.c = N
			}
			grams2 = append(grams2, g)
			i1++
		} else if i1 < len(biList) && biList[i1].k == uniqExtra[i2] {
			g := biList[i1]
			if g.k == bb {
				g.c = N
			}
			grams2 = append(grams2, g)
			i1++
			i2++
		} else {
			k := uniqExtra[i2]
			if k == bb {
				grams2 = append(grams2, gramKV{k: bb, c: N})
			} else {
				grams2 = append(grams2, gramKV{k: k, c: 0})
				phantoms = append(phantoms, k)
			}
			i2++
		}
	}

	// 3. logQ スペック & 2-gram 書き出し (w1.off.ef, w2.id.pef, w2.cnt)
	var mx2 int64
	for _, g := range grams2 {
		if g.k != bb && g.c > mx2 {
			mx2 = g.c
		}
	}
	var mx3 int64
	for _, t := range triList {
		if t.c > mx3 {
			mx3 = t.c
		}
	}
	spec2 := makePackSpec(countMode, mx2)
	spec3 := makePackSpec(countMode, mx3)

	w1Off := make([]uint64, V+3)
	w2Vals := make([]uint64, len(grams2))
	w2Codes := make([]uint16, len(grams2))
	U2 := uint64(V + 2)
	for i, g := range grams2 {
		a := int(g.k >> shift)
		b := g.k & idMask
		w1Off[a+1]++
		w2Vals[i] = uint64(a)*U2 + b
		if g.k == bb {
			w2Codes[i] = uint16(spec2.MaxCode)
		} else {
			w2Codes[i] = uint16(spec2.encodeInt(g.c))
		}
	}
	for i := 1; i < len(w1Off); i++ {
		w1Off[i] += w1Off[i-1]
	}

	writeEF(filepath.Join(out, prefix+"1.off.ef"), w1Off)
	writePEF(filepath.Join(out, prefix+"2.id.pef"), w2Vals)
	writeHuffCount(filepath.Join(out, prefix+"2.cnt"), w2Codes, spec2.MaxCode+1)

	// 4. 3-gram の文脈順位付け替え (c -> b の 2-gram 子リスト内順位) + w2.child.ef + w3.base.ef + w3.id.pef + w3.cnt
	// grams2 内で (b, c) の位置を二分探索するヘルパー
	findBiPos := func(b, c uint64) uint64 {
		lo := int(w1Off[b])
		hi := int(w1Off[b+1])
		k := b<<shift | c
		rel := sort.Search(hi-lo, func(i int) bool { return grams2[lo+i].k >= k })
		if lo+rel >= hi || grams2[lo+rel].k != k {
			panic(fmt.Sprintf("packWordTreeV2(%s): missing suffix (%d,%d)", prefix, b, c))
		}
		return uint64(rel)
	}

	child := make([]uint64, len(grams2)+1)
	w3Base := make([]uint64, len(grams2)+1)
	w3Vals := make([]uint64, len(triList))
	w3Codes := make([]uint16, len(triList))
	p := 0
	var curBase uint64
	for i, g := range grams2 {
		child[i] = uint64(p)
		w3Base[i] = curBase
		b := g.k & idMask
		startP := p
		var maxRank uint64
		for p < len(triList) && triList[p].k>>shift == g.k {
			c := triList[p].k & idMask
			rank := findBiPos(b, c)
			w3Vals[p] = curBase + rank
			w3Codes[p] = uint16(spec3.encodeInt(triList[p].c))
			maxRank = rank
			p++
		}
		if p > startP {
			curBase += maxRank + 1
		}
	}
	child[len(grams2)] = uint64(p)
	w3Base[len(grams2)] = curBase
	if p != len(triList) {
		panic(fmt.Sprintf("packWordTreeV2(%s): 3-grams left over %d != %d", prefix, p, len(triList)))
	}

	writeEF(filepath.Join(out, prefix+"2.child.ef"), child)
	writeEF(filepath.Join(out, prefix+"3.base.ef"), w3Base)
	writePEF(filepath.Join(out, prefix+"3.id.pef"), w3Vals)
	writeHuffCount(filepath.Join(out, prefix+"3.cnt"), w3Codes, spec3.MaxCode+1)
	return len(grams2), len(triList), mx2, mx3, phantoms
}

// ---------------------------------------------------------------- 文字の木 (c1 降順 + c3 order-1 + c4 order-2)

func charRevOrder(k uint64) int {
	if (k & 0xFFFF) != 0 {
		return 4
	}
	if ((k >> 16) & 0xFFFF) != 0 {
		return 3
	}
	if ((k >> 32) & 0xFFFF) != 0 {
		return 2
	}
	return 1
}

func packCharsPackV2(in, crDir, out, countMode string) ([4]int, int64, []uint64, []uint64) {
	cm := loadCharIDMapper(filepath.Join(in, "chars_map.bin"))
	allRunes := cm.snapshotRunes() // index 1..M (index 0 は予約)
	oldM := len(allRunes)

	keys := asSlice[uint64](mmapNpy(filepath.Join(crDir, "char_rev_keys.npy")), "<u8")
	counts := readCountsI64(filepath.Join(crDir, "char_rev_counts.npy"))

	// 1-gram 頻度と 2..4-gram max_count 集計
	oldC1 := make([]uint64, oldM)
	var mx24 int64
	var lvCnt [5]int
	for i, k := range keys {
		n := charRevOrder(k)
		lvCnt[n]++
		if n == 1 {
			oldC1[(k>>48)&0xFFFF] = uint64(counts[i])
		} else if counts[i] > mx24 {
			mx24 = counts[i]
		}
	}
	spec := makePackSpec(countMode, mx24)

	// c1 降順で新文字 ID 0..M-1 へ再付番 (予約スロット 0 [cp==0 && c1==0] は除外)
	validOld := make([]int, 0, oldM)
	for oid := 0; oid < oldM; oid++ {
		if oid == 0 && allRunes[0] == 0 && oldC1[0] == 0 {
			continue
		}
		validOld = append(validOld, oid)
	}
	sort.Slice(validOld, func(i, j int) bool {
		a, b := validOld[i], validOld[j]
		if oldC1[a] != oldC1[b] {
			return oldC1[a] > oldC1[b]
		}
		return allRunes[a] < allRunes[b]
	})
	M := len(validOld)
	if M >= 1<<charBits {
		panic(fmt.Sprintf("too many chars: %d >= 1<<%d", M, charBits))
	}
	old2new := make([]int, oldM)
	for i := range old2new {
		old2new[i] = -1
	}
	newRunes := make([]uint32, M)
	newC1 := make([]uint64, M)
	for nid, oid := range validOld {
		old2new[oid] = nid
		newRunes[nid] = uint32(allRunes[oid])
		newC1[nid] = oldC1[oid]
	}
	writeRaw(filepath.Join(out, "chars.bin"), newRunes)
	writeRaw(filepath.Join(out, "c1.cnt"), newC1)

	// 2..4-gram を新文字 ID (16 bit × n, 上位詰め) へ写像してソート
	// pack4: a<<48 | b<<32 | c<<16 | d (未使用下位は 0。全要素固定長キーで次数別なので 0 衝突なし!)
	lv := [5][]gramKV{
		2: make([]gramKV, 0, lvCnt[2]),
		3: make([]gramKV, 0, lvCnt[3]),
		4: make([]gramKV, 0, lvCnt[4]),
	}
	for i, k := range keys {
		n := charRevOrder(k)
		if n < 2 {
			continue
		}
		var nk uint64
		for p := 0; p < n; p++ {
			oid := int((k >> uint(48-16*p)) & 0xFFFF)
			nid := old2new[oid]
			if nid < 0 {
				panic(fmt.Sprintf("packCharsPackV2: unmapped old char id %d", oid))
			}
			nk |= uint64(nid) << uint(48-16*p)
		}
		lv[n] = append(lv[n], gramKV{k: nk, c: counts[i]})
	}
	for n := 2; n <= 4; n++ {
		sort.Slice(lv[n], func(i, j int) bool { return lv[n][i].k < lv[n][j].k })
	}

	// ボトムアップ完全閉包 (Prefix + Suffix): c4 -> c3, その後 c3 -> c2
	closeLevel := func(parent []gramKV, child []gramKV, parentN int) ([]gramKV, []uint64) {
		prefMask := ^uint64(0) << uint(64-16*parentN)
		parentHas := func(k uint64) bool {
			idx := sort.Search(len(parent), func(i int) bool { return parent[i].k >= k })
			return idx < len(parent) && parent[idx].k == k
		}
		extra := make([]uint64, 0, len(child)/16+64)
		for _, ch := range child {
			pref := ch.k & prefMask
			suff := (ch.k << 16) & prefMask
			if !parentHas(pref) {
				extra = append(extra, pref)
			}
			if !parentHas(suff) {
				extra = append(extra, suff)
			}
		}
		if len(extra) == 0 {
			return parent, nil
		}
		sort.Slice(extra, func(i, j int) bool { return extra[i] < extra[j] })
		uniq := extra[:0]
		for _, k := range extra {
			if len(uniq) == 0 || uniq[len(uniq)-1] != k {
				uniq = append(uniq, k)
			}
		}
		merged := make([]gramKV, 0, len(parent)+len(uniq))
		i1, i2 := 0, 0
		for i1 < len(parent) || i2 < len(uniq) {
			if i1 < len(parent) && (i2 >= len(uniq) || parent[i1].k < uniq[i2]) {
				merged = append(merged, parent[i1])
				i1++
			} else if i1 < len(parent) && parent[i1].k == uniq[i2] {
				merged = append(merged, parent[i1])
				i1++
				i2++
			} else {
				merged = append(merged, gramKV{k: uniq[i2], c: 0})
				i2++
			}
		}
		return merged, uniq
	}

	var c3Phantoms, c2Phantoms []uint64
	lv[3], c3Phantoms = closeLevel(lv[3], lv[4], 3)
	lv[2], c2Phantoms = closeLevel(lv[2], lv[3], 2)

	// c1.child.ef + c2.id.pef + c2.cnt
	c1Child := make([]uint64, M+1)
	c2Vals := make([]uint64, len(lv[2]))
	c2Codes := make([]uint16, len(lv[2]))
	MU := uint64(M)
	for i, g := range lv[2] {
		a := int(g.k >> 48)
		b := (g.k >> 32) & 0xFFFF
		c1Child[a+1]++
		c2Vals[i] = uint64(a)*MU + b
		c2Codes[i] = uint16(spec.encodeInt(g.c))
	}
	for i := 1; i < len(c1Child); i++ {
		c1Child[i] += c1Child[i-1]
	}
	writeEF(filepath.Join(out, "c1.child.ef"), c1Child)
	writePEF(filepath.Join(out, "c2.id.pef"), c2Vals)
	writeHuffCount(filepath.Join(out, "c2.cnt"), c2Codes, spec.MaxCode+1)

	findC2Rel := func(b, c uint64) uint64 {
		lo := int(c1Child[b])
		hi := int(c1Child[b+1])
		k := b<<48 | c<<32
		rel := sort.Search(hi-lo, func(i int) bool { return lv[2][lo+i].k >= k })
		if lo+rel >= hi || lv[2][lo+rel].k != k {
			panic(fmt.Sprintf("packCharsPackV2: missing c2 suffix (%d,%d)", b, c))
		}
		return uint64(rel)
	}

	// c3 (order-1: c -> b の c2 子リスト内順位)
	c2Child := make([]uint64, len(lv[2])+1)
	c3Base := make([]uint64, len(lv[2])+1)
	c3Vals := make([]uint64, len(lv[3]))
	c3Codes := make([]uint16, len(lv[3]))
	p := 0
	var curBase uint64
	mask2 := uint64(0xFFFFFFFF) << 32
	for i, g2 := range lv[2] {
		c2Child[i] = uint64(p)
		c3Base[i] = curBase
		b := (g2.k >> 32) & 0xFFFF
		startP := p
		var maxRank uint64
		for p < len(lv[3]) && (lv[3][p].k&mask2) == g2.k {
			c := (lv[3][p].k >> 16) & 0xFFFF
			rank := findC2Rel(b, c)
			c3Vals[p] = curBase + rank
			c3Codes[p] = uint16(spec.encodeInt(lv[3][p].c))
			maxRank = rank
			p++
		}
		if p > startP {
			curBase += maxRank + 1
		}
	}
	c2Child[len(lv[2])] = uint64(p)
	c3Base[len(lv[2])] = curBase
	if p != len(lv[3]) {
		panic(fmt.Sprintf("packCharsPackV2: c3 left over %d != %d", p, len(lv[3])))
	}
	writeEF(filepath.Join(out, "c2.child.ef"), c2Child)
	writeEF(filepath.Join(out, "c3.base.ef"), c3Base)
	writePEF(filepath.Join(out, "c3.id.pef"), c3Vals)
	writeHuffCount(filepath.Join(out, "c3.cnt"), c3Codes, spec.MaxCode+1)

	findC3Rel := func(b, c, d uint64) uint64 {
		// まず c2 で (b,c) の位置を引く
		lo2 := int(c1Child[b])
		hi2 := int(c1Child[b+1])
		k2 := b<<48 | c<<32
		rel2 := sort.Search(hi2-lo2, func(i int) bool { return lv[2][lo2+i].k >= k2 })
		if lo2+rel2 >= hi2 || lv[2][lo2+rel2].k != k2 {
			panic(fmt.Sprintf("packCharsPackV2: missing c2 for c3 suffix (%d,%d)", b, c))
		}
		p2 := lo2 + rel2
		lo3 := int(c2Child[p2])
		hi3 := int(c2Child[p2+1])
		k3 := b<<48 | c<<32 | d<<16
		rel3 := sort.Search(hi3-lo3, func(i int) bool { return lv[3][lo3+i].k >= k3 })
		if lo3+rel3 >= hi3 || lv[3][lo3+rel3].k != k3 {
			panic(fmt.Sprintf("packCharsPackV2: missing c3 suffix (%d,%d,%d)", b, c, d))
		}
		return uint64(rel3)
	}

	// c4 (order-2: d -> (b,c) の c3 子リスト内順位)
	c3Child := make([]uint64, len(lv[3])+1)
	c4Base := make([]uint64, len(lv[3])+1)
	c4Vals := make([]uint64, len(lv[4]))
	c4Codes := make([]uint16, len(lv[4]))
	p = 0
	curBase = 0
	mask3 := uint64(0xFFFFFFFFFFFF) << 16
	for i, g3 := range lv[3] {
		c3Child[i] = uint64(p)
		c4Base[i] = curBase
		b := (g3.k >> 32) & 0xFFFF
		c := (g3.k >> 16) & 0xFFFF
		startP := p
		var maxRank uint64
		for p < len(lv[4]) && (lv[4][p].k&mask3) == g3.k {
			d := lv[4][p].k & 0xFFFF
			rank := findC3Rel(b, c, d)
			c4Vals[p] = curBase + rank
			c4Codes[p] = uint16(spec.encodeInt(lv[4][p].c))
			maxRank = rank
			p++
		}
		if p > startP {
			curBase += maxRank + 1
		}
	}
	c3Child[len(lv[3])] = uint64(p)
	c4Base[len(lv[3])] = curBase
	if p != len(lv[4]) {
		panic(fmt.Sprintf("packCharsPackV2: c4 left over %d != %d", p, len(lv[4])))
	}
	writeEF(filepath.Join(out, "c3.child.ef"), c3Child)
	writeEF(filepath.Join(out, "c4.base.ef"), c4Base)
	writePEF(filepath.Join(out, "c4.id.pef"), c4Vals)
	writeHuffCount(filepath.Join(out, "c4.cnt"), c4Codes, spec.MaxCode+1)

	return [4]int{M, len(lv[2]), len(lv[3]), len(lv[4])}, mx24, c2Phantoms, c3Phantoms
}

// ---------------------------------------------------------------- Word2Vec (対称 1 本圧縮、新語彙 ID 0..nv-1 順)

// computeSvdP5Weight: svdp5_nf4 (alpha=0.5) 用の次元別重み weight[j] = max(rms[j]^0.5, 1e-8) を float64 累積で算出する。
func computeSvdP5Weight(vIn *Vectors, seg0NewToOld []int, vecRowOld []int) []float32 {
	dim := vIn.dim
	nv := len(seg0NewToOld)
	sumSq := make([]float64, dim)
	for _, oldID := range seg0NewToOld {
		oldRow := vecRowOld[oldID]
		src := vIn.mat[oldRow*dim : (oldRow+1)*dim]
		for j, x := range src {
			xf := float64(x)
			sumSq[j] += xf * xf
		}
	}
	w := make([]float32, dim)
	if nv == 0 {
		for j := range w {
			w[j] = 1.0
		}
		return w
	}
	invN := 1.0 / float64(nv)
	for j := 0; j < dim; j++ {
		rms := math.Sqrt(sumSq[j] * invN)
		wj := math.Sqrt(rms) // rms^0.5
		if wj < 1e-8 {
			wj = 1e-8
		}
		w[j] = float32(wj)
	}
	return w
}

func loadSymWeightF32(path string, dim int) []float32 {
	w := readRaw[float32](path)
	if len(w) != dim {
		panic(fmt.Sprintf("vec_sym.weight len=%d != dim=%d (%s)", len(w), dim, path))
	}
	for i, v := range w {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || !(v > 0) {
			panic(fmt.Sprintf("invalid vec_sym.weight[%d]=%v (%s)", i, v, path))
		}
	}
	return w
}

func packVectorsPackV2(sDir, out string, vIn *Vectors, seg0NewToOld []int, vecRowOld []int, mode string) {
	dim := vIn.dim
	nv := len(seg0NewToOld)
	switch mode {
	case "int8":
		q := make([]int8, nv*dim)
		sc := make([]float32, nv)
		for newID, oldID := range seg0NewToOld {
			oldRow := vecRowOld[oldID]
			src := vIn.mat[oldRow*dim : (oldRow+1)*dim]
			var amax float32
			for _, x := range src {
				if ax := float32(math.Abs(float64(x))); ax > amax {
					amax = ax
				}
			}
			sc[newID] = amax
			if !(amax > 0) {
				continue
			}
			inv := float32(127.0) / amax
			for i, x := range src {
				v := math.Round(float64(x * inv))
				if v < -127 {
					v = -127
				} else if v > 127 {
					v = 127
				}
				q[newID*dim+i] = int8(v)
			}
		}
		writeRaw(filepath.Join(out, "vec_in.i8"), q)
		writeRaw(filepath.Join(out, "vec_in.scale"), sc)
	case "nf4":
		if dim%2 != 0 {
			panic("nf4 requires even dim")
		}
		half := dim / 2
		q := make([]byte, nv*half)
		sc := make([]float32, nv)
		for newID, oldID := range seg0NewToOld {
			oldRow := vecRowOld[oldID]
			src := vIn.mat[oldRow*dim : (oldRow+1)*dim]
			var amax float32
			for _, x := range src {
				if ax := float32(math.Abs(float64(x))); ax > amax {
					amax = ax
				}
			}
			sc[newID] = amax
			if !(amax > 0) {
				continue
			}
			inv := float32(1.0) / amax
			for i := 0; i < half; i++ {
				lo := nf4Encode(src[2*i] * inv)
				hi := nf4Encode(src[2*i+1] * inv)
				q[newID*half+i] = lo | (hi << 4)
			}
		}
		writeRaw(filepath.Join(out, "vec_in.nf4"), q)
		writeRaw(filepath.Join(out, "vec_in.scale"), sc)
	case "svdp5_nf4":
		if dim%2 != 0 {
			panic("svdp5_nf4 requires even dim")
		}
		weightPath := filepath.Join(sDir, "w2v_sym_weight.f32")
		var weight []float32
		if fileExists(weightPath) {
			weight = loadSymWeightF32(weightPath, dim)
		} else {
			weight = computeSvdP5Weight(vIn, seg0NewToOld, vecRowOld)
		}
		half := dim / 2
		q := make([]byte, nv*half)
		sc := make([]float32, nv)
		z := make([]float32, dim)
		for newID, oldID := range seg0NewToOld {
			oldRow := vecRowOld[oldID]
			src := vIn.mat[oldRow*dim : (oldRow+1)*dim]
			var amax float32
			for j, x := range src {
				zj := x / weight[j]
				z[j] = zj
				if ax := float32(math.Abs(float64(zj))); ax > amax {
					amax = ax
				}
			}
			sc[newID] = amax
			if !(amax > 0) {
				continue
			}
			inv := float32(1.0) / amax
			for i := 0; i < half; i++ {
				lo := nf4Encode(z[2*i] * inv)
				hi := nf4Encode(z[2*i+1] * inv)
				q[newID*half+i] = lo | (hi << 4)
			}
		}
		writeRaw(filepath.Join(out, "vec_in.nf4"), q)
		writeRaw(filepath.Join(out, "vec_in.scale"), sc)
		writeRaw(filepath.Join(out, "vec_sym.weight"), weight)
	default:
		panic("Pack v2 unsupported w2v-mode: " + mode)
	}

	signPath := filepath.Join(sDir, "w2v_sym_sign.f32")
	if !fileExists(signPath) {
		panic("packVectorsPackV2: w2v_sym_sign.f32 missing: " + signPath)
	}
	sign := loadSymSignF32(signPath, dim)
	writeRaw(filepath.Join(out, "vec_sym.sign"), sign)
}
