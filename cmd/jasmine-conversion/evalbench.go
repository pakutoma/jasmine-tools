package main

// evalbench: 公式評価プロトコル (AJIMEE-Bench utils.py 準拠: 正規化なし・Acc@1・MinCER) で
// Pack v2 実パックまたは素の Mozc (D0) を評価するサブコマンド。
//
// Third-party metric specification references (independent Go re-implementation; evaluation only):
//   - azooKey/AJIMEE-Bench utils.py (https://github.com/azooKey/AJIMEE-Bench, CC-BY-SA 3.0)
//   - Zenzai paper (NLP2025 P1-19 p.3) Acc@1 / micro-CER metric definitions

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"
)

// levenshteinRunes は Unicode コードポイント (rune) 単位の Levenshtein 距離を返す。
func levenshteinRunes(a, b string) int {
	ra := []rune(a)
	rb := []rune(b)
	la, lb := len(ra), len(rb)
	if la == 0 {
		return lb
	}
	if lb == 0 {
		return la
	}
	prev := make([]int, lb+1)
	cur := make([]int, lb+1)
	for j := 0; j <= lb; j++ {
		prev[j] = j
	}
	for i := 1; i <= la; i++ {
		cur[0] = i
		ai := ra[i-1]
		for j := 1; j <= lb; j++ {
			cost := 1
			if ai == rb[j-1] {
				cost = 0
			}
			del := prev[j] + 1
			ins := cur[j-1] + 1
			sub := prev[j-1] + cost
			m := del
			if ins < m {
				m = ins
			}
			if sub < m {
				m = sub
			}
			cur[j] = m
		}
		prev, cur = cur, prev
	}
	return prev[lb]
}

// calcCER は AJIMEE-Bench/utils.py の calculate_CER と同一の定義で CER を返す (正規化なし)。
func calcCER(reference, hypothesis string) float64 {
	refLen := len([]rune(reference))
	if refLen == 0 {
		return math.Inf(1)
	}
	return float64(levenshteinRunes(reference, hypothesis)) / float64(refLen)
}

// calcMinCERDetail は複数許容解のうち CER が最小となる正解の (minCER, editDistance, refLen) を返す。
// Zenzai 原論文 (NLP2025 P1-19 p.3) の全体 micro CER: sum(EditDistance) / sum(Length(ref))
// および AJIMEE-Bench utils.py の 1 件あたり MinCER の両方を厳密に算出するために使う。
func calcMinCERDetail(references []string, hypothesis string) (float64, int, int) {
	bestCER := math.Inf(1)
	bestDist := 0
	bestLen := 0
	for _, ref := range references {
		rl := len([]rune(ref))
		if rl == 0 {
			continue
		}
		d := levenshteinRunes(ref, hypothesis)
		c := float64(d) / float64(rl)
		if c < bestCER {
			bestCER = c
			bestDist = d
			bestLen = rl
		}
	}
	return bestCER, bestDist, bestLen
}

// calcMinCER は複数許容解のうち最小の CER を返す (AJIMEE-Bench/utils.py の calculate_MinCER と同一)。
func calcMinCER(references []string, hypothesis string) float64 {
	c, _, _ := calcMinCERDetail(references, hypothesis)
	return c
}

// calcAcc1 は正規化なしの完全一致判定 (AJIMEE-Bench/utils.py の calculate_accuracy_at1 と同一)。
func calcAcc1(references []string, hypothesis string) bool {
	return slices.Contains(references, hypothesis)
}

func loadMatrixFrom(connBinPath string) *matrix {
	dir := filepath.Dir(connBinPath)
	metaPath := filepath.Join(dir, "connection.json")
	var meta struct {
		Size int `json:"size"`
	}
	b, err := os.ReadFile(metaPath)
	check(err)
	check(json.Unmarshal(b, &meta))
	raw, err := os.ReadFile(connBinPath)
	check(err)
	m := make([]int32, len(raw)/4)
	for i := range m {
		m[i] = int32(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return &matrix{meta.Size, m}
}

// loadRawAnswers は正規化を一切行わずに正解リスト (id -> []expected) を読み込む。
// 対応形式:
//   - *.json: AJIMEE-Bench 公式 evaluation_items.json ([{"index": "...", "expected_output": ["..."]}])
//   - *.jsonl: {"id": "...", "expected": ["..."]}
//   - *.tsv: AJIMEE-Bench 形式 (index \t has_ctx \t katakana \t left \t exp1|exp2...)
func loadRawAnswers(path, prefix string) map[string][]string {
	out := map[string][]string{}
	ext := strings.ToLower(filepath.Ext(path))
	if ext == ".json" {
		b, err := os.ReadFile(path)
		check(err)
		var arr []struct {
			Index          json.RawMessage `json:"index"`
			ExpectedOutput []string        `json:"expected_output"`
		}
		check(json.Unmarshal(b, &arr))
		for _, r := range arr {
			id := strings.Trim(string(r.Index), `"`)
			if prefix != "" {
				id = prefix + "-" + id
			}
			out[id] = r.ExpectedOutput
		}
		return out
	}
	if ext == ".jsonl" {
		forJSONL(path, func(b []byte) {
			var r struct {
				ID       string   `json:"id"`
				Expected []string `json:"expected"`
			}
			check(json.Unmarshal(b, &r))
			out[r.ID] = r.Expected
		})
		return out
	}
	// TSV (AJIMEE-Bench 形式)
	b, err := os.ReadFile(path)
	check(err)
	for _, line := range strings.Split(strings.ReplaceAll(string(b), "\r\n", "\n"), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		c := strings.Split(line, "\t")
		if len(c) < 5 {
			continue
		}
		var es []string
		for _, e := range strings.Split(c[4], "|") {
			es = append(es, unescPy(e, nil))
		}
		id := c[0]
		if prefix != "" {
			id = prefix + "-" + id
		}
		out[id] = es
	}
	return out
}

func loadBenchItemsRaw(latticesPath string, ans map[string][]string, conn *matrix) []*draftItem {
	var items []*draftItem
	forJSONL(latticesPath, func(b []byte) {
		it := &draftItem{conn: conn, byStart: map[int][]int{}}
		check(json.Unmarshal(b, it))
		exp, ok := ans[it.ID]
		if !ok {
			panic("missing expected answer for id: " + it.ID)
		}
		it.expected = exp
		for i, w := range it.Words {
			it.byStart[w.start] = append(it.byStart[w.start], i)
		}
		items = append(items, it)
	})
	return items
}

type benchMetrics struct {
	N             int     `json:"n"`
	Correct       int     `json:"correct"`
	Acc1          float64 `json:"acc_at_1"`
	CER           float64 `json:"cer"` // micro CER: sum(EditDistance) / sum(Length(ref)) (NLP2025 Zenzai 原論文準拠)
	MacroCER      float64 `json:"macro_cer"`
	TotalEditDist int     `json:"total_edit_distance"`
	TotalRefChars int     `json:"total_ref_chars"`
}

func summarizeMetrics(n, correct, totalDist, totalRef int, sumMacroCER float64) benchMetrics {
	if n == 0 {
		return benchMetrics{}
	}
	micro := 0.0
	if totalRef > 0 {
		micro = float64(totalDist) / float64(totalRef)
	}
	return benchMetrics{
		N:             n,
		Correct:       correct,
		Acc1:          float64(correct) / float64(n),
		CER:           micro,
		MacroCER:      sumMacroCER / float64(n),
		TotalEditDist: totalDist,
		TotalRefChars: totalRef,
	}
}

type evalBenchItemOut struct {
	ID         string   `json:"id"`
	HasContext bool     `json:"has_context"`
	Left       string   `json:"left"`
	Reading    string   `json:"reading"`
	Expected   []string `json:"expected"`
	Output     string   `json:"output"`
	Exact      bool     `json:"exact"`
	MinCER     float64  `json:"min_cer"`
	EditDist   int      `json:"edit_distance"`
	RefLen     int      `json:"ref_len"`
	Fixes      int      `json:"fixes"`
}

func cmdEvalBench(args []string) {
	fs := flag.NewFlagSet("evalbench", flag.ExitOnError)
	packedDir := fs.String("packed-dir", "", "Pack v2 実パックフォルダ (model.txt を含む)")
	modelPath := fs.String("model", "", "LightGBM model.txt のパス (省略時は <packed-dir>/model.txt)")
	d0Only := fs.Bool("d0-only", false, "素の Mozc (D0) のみを評価する (パック不要)")
	connPath := fs.String("conn", "", "connection.bin のパス (省略時は <kkcDir>/draft/connection.bin)")
	latticesPath := fs.String("lattices", "", "評価対象の *_lattices.jsonl のパス")
	answersPath := fs.String("answers", "", "正解ファイル (.tsv または .jsonl) のパス")
	answerPrefix := fs.String("answer-prefix", "", "TSV 正解の ID 接頭辞 (例: ajimee)")
	name := fs.String("name", "", "レポートに記録する評価セット名")
	label := fs.String("label", "", "レポートに記録するモデル名")
	outPath := fs.String("out", "", "出力レポート JSON のパス")
	threads := fs.Int("threads", runtime.NumCPU(), "並列数")
	check(fs.Parse(args))

	if *latticesPath == "" || *answersPath == "" {
		fmt.Fprintln(os.Stderr, "usage: evalbench -lattices <file> -answers <file> [-d0-only | -packed-dir <dir>] [-out <report.json>]")
		os.Exit(2)
	}
	if !*d0Only && *packedDir == "" {
		fmt.Fprintln(os.Stderr, "error: either -d0-only or -packed-dir must be specified")
		os.Exit(2)
	}
	cp := *connPath
	if cp == "" {
		cp = filepath.Join(kkcDir(), "draft", "connection.bin")
	}
	conn := loadMatrixFrom(cp)
	ans := loadRawAnswers(*answersPath, *answerPrefix)
	items := loadBenchItemsRaw(*latticesPath, ans, conn)

	var st *Stats
	var models map[string]*lgbModel
	var cols map[string][]int
	const vkey = "model"
	if !*d0Only {
		st = loadStatsFromPackV2WithConn(*packedDir, conn)
		mp := *modelPath
		if mp == "" {
			mp = filepath.Join(*packedDir, "model.txt")
		}
		m := loadLGBM(mp)
		models = map[string]*lgbModel{vkey: m}
		cols = map[string][]int{vkey: modelCols(st, m, vkey)}
	}

	t0 := time.Now()
	rows := make([]evalBenchItemOut, len(items))
	next := make(chan int, len(items))
	for i := range items {
		next <- i
	}
	close(next)

	var wg sync.WaitGroup
	for w := 0; w < *threads; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var seg *segmenter
			if st != nil {
				seg = &segmenter{st: st, cache: map[string][]string{}}
			}
			for i := range next {
				it := items[i]
				var outStr string
				var fixes int
				if *d0Only {
					p := it.d0()
					if len(p) == 0 {
						outStr = it.Reading
					} else {
						outStr = it.surface(p)
					}
				} else {
					d := newItemDecisions(st, it, *name, seg, models, cols)
					outStr, fixes = d.convert(vkey, 0, -1)
				}
				mc, ed, rl := calcMinCERDetail(it.expected, outStr)
				rows[i] = evalBenchItemOut{
					ID:         it.ID,
					HasContext: it.Left != "",
					Left:       it.Left,
					Reading:    it.Reading,
					Expected:   it.expected,
					Output:     outStr,
					Exact:      calcAcc1(it.expected, outStr),
					MinCER:     mc,
					EditDist:   ed,
					RefLen:     rl,
					Fixes:      fixes,
				}
			}
		}()
	}
	wg.Wait()
	elapsed := time.Since(t0).Seconds()

	var allN, allC, allD, allL int
	var ctxN, ctxC, ctxD, ctxL int
	var noCtxN, noCtxC, noCtxD, noCtxL int
	var allCER, ctxCER, noCtxCER float64
	for _, r := range rows {
		allN++
		allCER += r.MinCER
		allD += r.EditDist
		allL += r.RefLen
		if r.Exact {
			allC++
		}
		if r.HasContext {
			ctxN++
			ctxCER += r.MinCER
			ctxD += r.EditDist
			ctxL += r.RefLen
			if r.Exact {
				ctxC++
			}
		} else {
			noCtxN++
			noCtxCER += r.MinCER
			noCtxD += r.EditDist
			noCtxL += r.RefLen
			if r.Exact {
				noCtxC++
			}
		}
	}

	allM := summarizeMetrics(allN, allC, allD, allL, allCER)
	ctxM := summarizeMetrics(ctxN, ctxC, ctxD, ctxL, ctxCER)
	noCtxM := summarizeMetrics(noCtxN, noCtxC, noCtxD, noCtxL, noCtxCER)

	lbl := *label
	if lbl == "" {
		if *d0Only {
			lbl = "mozc_d0"
		} else {
			lbl = filepath.Base(*packedDir)
		}
	}
	dsName := *name
	if dsName == "" {
		dsName = strings.TrimSuffix(filepath.Base(*latticesPath), "_lattices.jsonl")
	}

	fmt.Printf("[%s | %s] (no normalization) Acc@1: %.2f%% (%d/%d), CER(micro): %.2f%% (macro: %.2f%%) [%.2fs]\n",
		dsName, lbl, allM.Acc1*100, allM.Correct, allM.N, allM.CER*100, allM.MacroCER*100, elapsed)
	if ctxN > 0 && noCtxN > 0 {
		fmt.Printf("  with_context   : Acc@1 %.2f%% (%d/%d), CER %.2f%% (macro %.2f%%)\n",
			ctxM.Acc1*100, ctxM.Correct, ctxM.N, ctxM.CER*100, ctxM.MacroCER*100)
		fmt.Printf("  without_context: Acc@1 %.2f%% (%d/%d), CER %.2f%% (macro %.2f%%)\n",
			noCtxM.Acc1*100, noCtxM.Correct, noCtxM.N, noCtxM.CER*100, noCtxM.MacroCER*100)
	}

	if *outPath != "" {
		check(os.MkdirAll(filepath.Dir(*outPath), 0o755))
		report := map[string]any{
			"dataset":       dsName,
			"label":         lbl,
			"normalization": "none",
			"overall":       allM,
			"elapsed_sec":   elapsed,
			"items":         rows,
		}
		if ctxN > 0 && noCtxN > 0 {
			report["with_context"] = ctxM
			report["without_context"] = noCtxM
		}
		b, err := json.MarshalIndent(report, "", "  ")
		check(err)
		check(os.WriteFile(*outPath, b, 0o644))
	}
}
