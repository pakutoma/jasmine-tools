package main

// ngrams: n-gram の表 (tools/jasmine_conversion_ngrams.py と同じ出力)。
//   trigram_keys.npy / trigram_counts.npy (語の 3-gram、a << 42 | b << 21 | c)
//   wordgram_keys.npy / wordgram_counts.npy (語の 2〜KKC_WORD_MAX_N-gram のハッシュ)
//   char_keys.npy / char_counts.npy (表記の文字の 1〜KKC_CHAR_MAX_N-gram のハッシュ)、char_total.txt、own_surface.jsonl

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"time"
	"unicode/utf8"
)

const (
	bosChar = 0x02
	eosChar = 0x03
	mult    = 0x9E3779B97F4A7C15
)

// charKeys: 文字コードの列の、長さ n の窓ごとのハッシュ。
func charKeys(codes []uint64, n int, out []uint64) []uint64 {
	for i := 0; i+n <= len(codes); i++ {
		h := uint64(n)
		for j := 0; j < n; j++ {
			h = h*mult ^ codes[i+j]
		}
		out = append(out, h)
	}
	return out
}

// wordKeys: 語の番号の列の、長さ n の窓ごとのハッシュ (文字のハッシュと混ざらないように次数に 16 を足す)。
func wordKeys(ids []uint64, n int, out []uint64) []uint64 {
	for i := 0; i+n <= len(ids); i++ {
		h := uint64(n + 16)
		for j := 0; j < n; j++ {
			h = h*mult ^ ids[i+j]
		}
		out = append(out, h)
	}
	return out
}

// wordNgramKeys: 1 文の語の 2〜maxN-gram のハッシュ。n-gram ごとに頭に <BOS> を n-1 個付ける。
func wordNgramKeys(ids []uint64, bos, eos uint64, maxN int, out []uint64) []uint64 {
	for n := 2; n <= maxN; n++ {
		seq := make([]uint64, 0, len(ids)+n)
		for i := 0; i < n-1; i++ {
			seq = append(seq, bos)
		}
		seq = append(seq, ids...)
		seq = append(seq, eos)
		out = wordKeys(seq, n, out)
	}
	return out
}

// charNgramKeys: 1 文の文字の 1〜maxN-gram のハッシュ (文頭・文末の印を含む)。
func charNgramKeys(text string, maxN int, out []uint64) []uint64 {
	codes := make([]uint64, 0, len(text)+2)
	codes = append(codes, bosChar)
	for _, r := range text {
		codes = append(codes, uint64(r))
	}
	codes = append(codes, eosChar)
	for n := 1; n <= maxN; n++ {
		if len(codes) >= n {
			out = charKeys(codes, n, out)
		}
	}
	return out
}

func cmdNgrams(args []string) {
	t0 := time.Now()
	charMaxN := envInt("KKC_CHAR_MAX_N", 4)
	wordMaxN := envInt("KKC_WORD_MAX_N", 3)
	out := tablesDir()
	spillDir := filepath.Join(out, "spill")
	ownIDs := loadOwnIDs()
	_, vocab := loadVocab()
	V := len(vocab)
	bos, eos := uint64(V), uint64(V+1)
	gold := goldPath()
	idsOf := func(cols []string) []uint64 {
		ws := surfaces(cols[3])
		ids := make([]uint64, len(ws))
		for i, w := range ws {
			if x, ok := vocab[w]; ok {
				ids[i] = uint64(x)
			} else {
				ids[i] = bos
			}
		}
		return ids
	}
	trigrams := func(ids []uint64, out []uint64) []uint64 {
		seq := append(append([]uint64{bos, bos}, ids...), eos)
		for i := 0; i+2 < len(seq); i++ {
			out = append(out, seq[i]<<(2*shift)|seq[i+1]<<shift|seq[i+2])
		}
		return out
	}
	// 語の 3-gram の桶の境目は頭の chunk 文の鍵から決める
	var sample []uint64
	n0 := 0
	readRange(gold, 0, fileSize(gold), func(cols []string) bool {
		sample = trigrams(idsOf(cols), sample)
		n0++
		return n0 < chunk
	})
	spillTri := newSpill(spillDir, "trigram", quantileBounds(sample, spillBuckets))
	spillChar := newSpill(spillDir, "char", equalBounds(spillBuckets))
	spillWord := newSpill(spillDir, "wordgram", equalBounds(spillBuckets))
	sample = nil

	c := cuts(0, fileSize(gold), workers)
	type result struct {
		chars    int64
		ownOrder []string
		own      map[string]string
	}
	results := make([]result, workers)
	var wg sync.WaitGroup
	for k := 0; k < workers; k++ {
		wg.Add(1)
		go func(k int) {
			defer wg.Done()
			r := result{own: map[string]string{}}
			var tri, ch, wd []uint64
			n := 0
			readRange(gold, c[k], c[k+1], func(cols []string) bool {
				text := numClass(cols[2])
				if ownIDs[cols[0]] {
					if _, ok := r.own[cols[0]]; !ok {
						r.ownOrder = append(r.ownOrder, cols[0])
					}
					r.own[cols[0]] = text
				}
				ids := idsOf(cols)
				tri = trigrams(ids, tri)
				wd = wordNgramKeys(ids, bos, eos, wordMaxN, wd)
				ch = charNgramKeys(text, charMaxN, ch)
				r.chars += int64(utf8.RuneCountInString(cols[2])) + 2
				n++
				if n%chunk == 0 {
					spillTri.add(k, tri)
					spillChar.add(k, ch)
					spillWord.add(k, wd)
					tri, ch, wd = tri[:0], ch[:0], wd[:0]
				}
				return true
			})
			spillTri.add(k, tri)
			spillChar.add(k, ch)
			spillWord.add(k, wd)
			results[k] = r
		}(k)
	}
	wg.Wait()
	var chars int64
	var ownOrder []string
	own := map[string]string{}
	for _, r := range results {
		chars += r.chars
		for _, id := range r.ownOrder {
			if _, ok := own[id]; !ok {
				ownOrder = append(ownOrder, id)
			}
			own[id] = r.own[id]
		}
	}
	check(os.WriteFile(filepath.Join(out, "char_total.txt"), []byte(strconv.FormatInt(chars, 10)), 0o644))
	fmt.Printf("workers done %.0fs\n", time.Since(t0).Seconds())
	nTri, _ := spillTri.merge(filepath.Join(out, "trigram_keys.npy"), filepath.Join(out, "trigram_counts.npy"))
	fmt.Printf("trigrams: %d %.0fs\n", nTri, time.Since(t0).Seconds())
	nChar, _ := spillChar.merge(filepath.Join(out, "char_keys.npy"), filepath.Join(out, "char_counts.npy"))
	nWord, _ := spillWord.merge(filepath.Join(out, "wordgram_keys.npy"), filepath.Join(out, "wordgram_counts.npy"))
	fmt.Printf("word 2-%d-grams: %d\n", wordMaxN, nWord)
	f, err := os.Create(filepath.Join(out, "own_surface.jsonl"))
	check(err)
	w := bufio.NewWriter(f)
	for _, id := range ownOrder {
		fmt.Fprintf(w, "{\"id\": %s, \"surface\": %s}\n", pyString(id), pyString(own[id]))
	}
	check(w.Flush())
	check(f.Close())
	fmt.Printf("trigrams and char n-grams done: char keys=%d own=%d %.0fs\n", nChar, len(own), time.Since(t0).Seconds())
}
