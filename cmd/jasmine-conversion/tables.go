package main

// tables: 共起などの表 (tools/jasmine_conversion_tables.py と同じ出力)。
//   uni.npy / df.npy / content.npy、bigram_keys.npy / bigram_counts.npy (前 << 21 | 後)、
//   pair_keys.npy / pair_counts.npy (同じ文の内容語の組、小さい番号 << 21 | 大きい番号、両方が出た文の数)、own.jsonl、summary.txt

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"time"
)

func cmdTables(args []string) {
	t0 := time.Now()
	out := tablesDir()
	check(os.MkdirAll(out, 0o755))
	spillDir := filepath.Join(out, "spill")
	words, vocab := loadVocab()
	V := len(words)
	bos, eos := uint64(V), uint64(V+1)
	content := make([]bool, V)
	for i, w := range words {
		content[i] = isContent(w)
	}
	ownIDs := loadOwnIDs()
	gold := goldPath()

	keysOf := func(cols []string) (ids []uint64, bi, pair []uint64, oov int) {
		for _, w := range surfaces(cols[3]) {
			if i, ok := vocab[w]; ok {
				ids = append(ids, uint64(i))
			} else {
				oov++
			}
		}
		prev := bos
		for _, i := range ids {
			bi = append(bi, prev<<shift|i)
			prev = i
		}
		bi = append(bi, prev<<shift|eos)
		u := slices.Clone(ids)
		slices.Sort(u)
		u = slices.Compact(u)
		var cs []uint64
		for _, i := range u {
			if content[i] {
				cs = append(cs, i)
			}
		}
		for a := 0; a < len(cs); a++ {
			for b := a + 1; b < len(cs); b++ {
				pair = append(pair, cs[a]<<shift|cs[b])
			}
		}
		return
	}

	// 桶の境目は頭の chunk 文の鍵から決める
	var sb, sp []uint64
	n0 := 0
	readRange(gold, 0, fileSize(gold), func(cols []string) bool {
		_, bi, pair, _ := keysOf(cols)
		sb = append(sb, bi...)
		sp = append(sp, pair...)
		n0++
		return n0 < chunk
	})
	fmt.Printf("sampled %.0fs\n", time.Since(t0).Seconds())
	spillBi := newSpill(spillDir, "bigram", quantileBounds(sb, spillBuckets))
	spillPair := newSpill(spillDir, "pair", quantileBounds(sp, spillBuckets))
	sb, sp = nil, nil

	c := cuts(0, fileSize(gold), workers)
	type result struct {
		uni, df  []int64
		n, oov   int
		ownOrder []string
		own      map[string][]string
	}
	results := make([]result, workers)
	var wg sync.WaitGroup
	for k := 0; k < workers; k++ {
		wg.Add(1)
		go func(k int) {
			defer wg.Done()
			r := result{uni: make([]int64, V+2), df: make([]int64, V+2), own: map[string][]string{}}
			var bufBi, bufPair []uint64
			readRange(gold, c[k], c[k+1], func(cols []string) bool {
				if ownIDs[cols[0]] {
					if _, ok := r.own[cols[0]]; !ok {
						r.ownOrder = append(r.ownOrder, cols[0])
					}
					r.own[cols[0]] = surfaces(cols[3])
				}
				ids, bi, pair, oov := keysOf(cols)
				r.oov += oov
				for _, i := range ids {
					r.uni[i]++
				}
				u := slices.Clone(ids)
				slices.Sort(u)
				for _, i := range slices.Compact(u) {
					r.df[i]++
				}
				bufBi = append(bufBi, bi...)
				bufPair = append(bufPair, pair...)
				r.n++
				if r.n%chunk == 0 {
					spillBi.add(k, bufBi)
					spillPair.add(k, bufPair)
					bufBi, bufPair = bufBi[:0], bufPair[:0]
				}
				return true
			})
			spillBi.add(k, bufBi)
			spillPair.add(k, bufPair)
			results[k] = r
			fmt.Printf("[w%d] done %d %.0fs\n", k, r.n, time.Since(t0).Seconds())
		}(k)
	}
	wg.Wait()
	uni := make([]int64, V+2)
	df := make([]int64, V+2)
	n, oov := 0, 0
	var ownOrder []string
	own := map[string][]string{}
	for _, r := range results {
		for i := range uni {
			uni[i] += r.uni[i]
			df[i] += r.df[i]
		}
		n += r.n
		oov += r.oov
		for _, id := range r.ownOrder {
			if _, ok := own[id]; !ok {
				ownOrder = append(ownOrder, id)
			}
			own[id] = r.own[id]
		}
	}
	fmt.Printf("counted: sentences=%d oov=%d %.0fs\n", n, oov, time.Since(t0).Seconds())
	nBi, _ := spillBi.merge(filepath.Join(out, "bigram_keys.npy"), filepath.Join(out, "bigram_counts.npy"))
	nPair, nPair2 := spillPair.merge(filepath.Join(out, "pair_keys.npy"), filepath.Join(out, "pair_counts.npy"))
	writeNpy(filepath.Join(out, "uni.npy"), "<i8", uni)
	writeNpy(filepath.Join(out, "df.npy"), "<i8", df)
	writeNpyBool(filepath.Join(out, "content.npy"), content)
	f, err := os.Create(filepath.Join(out, "own.jsonl"))
	check(err)
	w := bufio.NewWriter(f)
	for _, id := range ownOrder {
		fmt.Fprintf(w, "{\"id\": %s, \"words\": %s}\n", pyString(id), pyStringList(own[id]))
	}
	check(w.Flush())
	check(f.Close())
	summary := fmt.Sprintf("sentences=%d vocab=%d oov_tokens=%d bigrams=%d pairs=%d pairs>=2=%d own=%d/%d elapsed_s=%.0f",
		n, V, oov, nBi, nPair, nPair2, len(own), len(ownIDs), time.Since(t0).Seconds())
	check(os.WriteFile(filepath.Join(out, "summary.txt"), []byte(summary+"\n"), 0o644))
	fmt.Println(summary)
}
