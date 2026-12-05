package main

// explain: 読みに指定の文字列を含む件について、モデルごとに convert がたどる判断の点を書き出す
// (候補の表記・la・特徴量の全列・各モデルの点)。特徴量の寄与 (SHAP) は Python 側で出す。
//   kkcgo explain [-out f] <組> <読みに含む文字列> <モデル | 名前=組@ファイル>... → draft/explain.json

import (
	"encoding/json"
	"flag"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

func cmdExplain(args []string) {
	fs := flag.NewFlagSet("explain", flag.ExitOnError)
	models := fs.String("models", filepath.Join(outDir(), "models"), "モデルのフォルダ")
	out := fs.String("out", filepath.Join(outDir(), "explain.json"), "出力")
	check(fs.Parse(args))
	name, sub, vnames := fs.Arg(0), fs.Arg(1), fs.Args()[2:]
	st := loadStats()
	conn := loadMatrix()
	ms, cols := map[string]*lgbModel{}, map[string][]int{}
	// モデルは「名前=組@ファイル」でも渡せる (同じ組の 2 つのモデルを並べるとき)
	for k, v := range vnames {
		label, variant, file := v, v, filepath.Join(*models, v+".txt")
		if l, rest, ok := strings.Cut(v, "="); ok {
			label = l
			variant, file, _ = strings.Cut(rest, "@")
		}
		vnames[k] = label
		ms[label] = loadLGBM(file)
		cols[label] = modelCols(st, ms[label], variant)
	}
	all := featureCount(st)
	seg := &segmenter{st: st, cache: map[string][]string{}}
	var items []map[string]any
	for _, it := range loadItems(name, conn) {
		if !strings.Contains(it.Reading, sub) {
			continue
		}
		d := newItemDecisions(st, it, name, seg, ms, cols)
		walks := map[string]any{}
		for _, v := range vnames {
			// convert と同じ進め方 (tau = 0、上限なし) で、通った判断の点を全部残す
			path := it.d0()
			var steps []map[string]any
			for j := 0; j < len(path); j++ {
				hf := d.features(path[:j])
				if hf.X == nil {
					continue
				}
				var surfs, conts []string
				var las []int64
				prev := -1
				if j > 0 {
					prev = path[j-1]
				}
				for _, i := range hf.idx {
					surfs = append(surfs, it.Words[i].surf)
					conts = append(conts, it.surface(it.follow(i)))
					las = append(las, it.la(prev, i))
				}
				scores := map[string][]float64{}
				for _, u := range vnames {
					scores[u] = d.score(u, hf)
				}
				s := scores[v]
				best := 0
				for k := range s {
					if s[k] > s[best] {
						best = k
					}
				}
				rows := make([][]any, len(hf.idx)) // NaN (値なし) は null で書く
				for k := range hf.idx {
					for _, x := range hf.X[k*all : (k+1)*all] {
						if x != x {
							rows[k] = append(rows[k], nil)
						} else {
							rows[k] = append(rows[k], x)
						}
					}
				}
				steps = append(steps, map[string]any{"j": j, "head": it.surface(path[:j]), "cands": surfs, "rest": conts, "la": las,
					"d0": hf.d0, "best": best, "scores": scores, "X": rows})
				if best != hf.d0 && s[best]-s[hf.d0] > 0 {
					path = append(slices.Clone(path[:j]), it.follow(hf.idx[best])...)
				}
			}
			walks[v] = map[string]any{"output": it.surface(path), "steps": steps}
		}
		items = append(items, map[string]any{"id": it.ID, "left": it.Left, "reading": it.Reading, "expected": it.expected, "walks": walks})
	}
	b, err := json.Marshal(map[string]any{"names": featureNames(st), "items": items})
	check(err)
	check(os.WriteFile(*out, b, 0o644))
	println("items", len(items), "->", *out)
}
