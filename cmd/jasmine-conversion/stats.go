package main

// stats: 語の数え上げ (tools/jasmine_conversion_stats.py の数える部分)。正解経路をバイトの範囲で workers 個に分けて並べて数え、
// unigram.tsv (表記 \t 回数、回数の多い順、同じ回数は表記の順) と、word2vec 用の 1 文 1 行のファイル (w2v_corpus.txt) を書く。
// word2vec の学習は Python (tools/jasmine_conversion_w2v.py、gensim) で行う (ユーザー決定 10/28)。

import (
	"bufio"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
)

func cmdStats(args []string) {
	fs := flag.NewFlagSet("stats", flag.ExitOnError)
	gold := fs.String("gold", goldPath(), "正解経路 (gold.tsv)")
	out := fs.String("out", statsDir(), "出力のフォルダ")
	skip := fs.Int("skip", 0, "数えない先頭の文の数")
	check(fs.Parse(args))
	check(os.MkdirAll(*out, 0o755))

	start := int64(0)
	if *skip > 0 {
		f, err := os.Open(*gold)
		check(err)
		r := bufio.NewReaderSize(f, 1<<20)
		for i := 0; i < *skip; i++ {
			line, err := r.ReadBytes('\n')
			check(err)
			start += int64(len(line))
		}
		f.Close()
	}
	c := cuts(start, fileSize(*gold), workers)
	counts := make([]map[string]int64, workers)
	sents := make([]int64, workers)
	var wg sync.WaitGroup
	for k := 0; k < workers; k++ {
		wg.Add(1)
		go func(k int) {
			defer wg.Done()
			uni := map[string]int64{}
			pf, err := os.Create(filepath.Join(*out, fmt.Sprintf("w2v_corpus_%d.txt", k)))
			check(err)
			w := bufio.NewWriterSize(pf, 1<<22)
			readRange(*gold, c[k], c[k+1], func(cols []string) bool {
				ws := surfaces(cols[3])
				for _, x := range ws {
					uni[x]++
				}
				w.WriteString(strings.Join(ws, " "))
				w.WriteByte('\n')
				sents[k]++
				return true
			})
			check(w.Flush())
			check(pf.Close())
			counts[k] = uni
		}(k)
	}
	wg.Wait()
	uni := map[string]int64{}
	var nSent, tokens int64
	for k := range counts {
		for x, n := range counts[k] {
			uni[x] += n
			tokens += n
		}
		nSent += sents[k]
	}
	type wc struct {
		w string
		c int64
	}
	list := make([]wc, 0, len(uni))
	for x, n := range uni {
		list = append(list, wc{x, n})
	}
	slices.SortFunc(list, func(a, b wc) int {
		if a.c != b.c {
			if a.c > b.c {
				return -1
			}
			return 1
		}
		return strings.Compare(a.w, b.w)
	})
	f, err := os.Create(filepath.Join(*out, "unigram.tsv"))
	check(err)
	bw := bufio.NewWriterSize(f, 1<<22)
	for _, x := range list {
		fmt.Fprintf(bw, "%s\t%d\n", x.w, x.c)
	}
	check(bw.Flush())
	check(f.Close())
	fmt.Printf("sentences=%d tokens=%d types=%d\n", nSent, tokens, len(list))

	// word2vec 用のファイルをつなぐ
	cf, err := os.Create(filepath.Join(*out, "w2v_corpus.txt"))
	check(err)
	for k := 0; k < workers; k++ {
		p := filepath.Join(*out, fmt.Sprintf("w2v_corpus_%d.txt", k))
		pf, err := os.Open(p)
		check(err)
		_, err = bufio.NewReaderSize(pf, 1<<22).WriteTo(cf)
		check(err)
		pf.Close()
		check(os.Remove(p))
	}
	check(cf.Close())
	summary := fmt.Sprintf("sentences=%d tokens=%d types=%d", nSent, tokens, len(list))
	check(os.WriteFile(filepath.Join(*out, "summary.txt"), []byte(summary+"\n"), 0o644))
}
