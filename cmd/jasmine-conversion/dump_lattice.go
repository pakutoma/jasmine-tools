package main

// dump-lattice: 評価データセット (AJIMEE-Bench JSON/TSV, Anthy corpus.1 JSONL, *_items.jsonl) から
// evalbench 入力用の *_lattices.jsonl を生成するサブコマンド (旧 Jasmine KkcDraftLatticeDumpTest の Go 再実装)。

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

type latticeInputItem struct {
	ID      string
	Left    string
	Reading string
}

func kataToHira(s string) string {
	return strings.Map(func(r rune) rune {
		if r >= 'ァ' && r <= 'ヶ' {
			return r - 0x60
		}
		return r
	}, s)
}

// loadLatticeInputItems reads AJIMEE-Bench (.json/.tsv), Anthy corpus.1 / *_items (.jsonl),
// or 2-column TSV (expected \t reading).
func loadLatticeInputItems(path, prefix string) ([]latticeInputItem, error) {
	ext := strings.ToLower(filepath.Ext(path))
	switch ext {
	case ".json":
		b, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		var arr []struct {
			Index       json.RawMessage `json:"index"`
			Input       string          `json:"input"`
			ContextText string          `json:"context_text"`
			LeftContext string          `json:"left_context"`
		}
		if err := json.Unmarshal(b, &arr); err != nil {
			return nil, fmt.Errorf("parse %s: %w", path, err)
		}
		out := make([]latticeInputItem, 0, len(arr))
		for _, r := range arr {
			id := strings.Trim(string(r.Index), `"`)
			if prefix != "" {
				id = prefix + "-" + id
			}
			left := r.ContextText
			if left == "" {
				left = r.LeftContext
			}
			out = append(out, latticeInputItem{
				ID:      id,
				Left:    left,
				Reading: kataToHira(r.Input),
			})
		}
		return out, nil

	case ".jsonl":
		var out []latticeInputItem
		forJSONL(path, func(b []byte) {
			b = bytes.TrimSpace(b)
			if len(b) == 0 {
				return
			}
			var r struct {
				ID          string `json:"id"`
				Left        string `json:"left"`
				LeftContext string `json:"left_context"`
				Reading     string `json:"reading"`
				Input       string `json:"input"`
			}
			check(json.Unmarshal(b, &r))
			left := r.Left
			if left == "" {
				left = r.LeftContext
			}
			reading := r.Reading
			if reading == "" {
				reading = kataToHira(r.Input)
			}
			id := r.ID
			if prefix != "" && !strings.HasPrefix(id, prefix+"-") {
				id = prefix + "-" + id
			}
			out = append(out, latticeInputItem{ID: id, Left: left, Reading: reading})
		})
		return out, nil

	default:
		// TSV: 5-column AJIMEE format (index \t has_ctx \t katakana \t left \t expected)
		// or 2-column format (expected \t reading).
		b, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		var out []latticeInputItem
		idx := 0
		for _, line := range strings.Split(strings.ReplaceAll(string(b), "\r\n", "\n"), "\n") {
			if strings.TrimSpace(line) == "" {
				continue
			}
			cols := strings.Split(line, "\t")
			if len(cols) >= 5 {
				id := cols[0]
				if prefix != "" {
					id = prefix + "-" + id
				}
				out = append(out, latticeInputItem{
					ID:      id,
					Left:    unescPy(cols[3], nil),
					Reading: kataToHira(unescPy(cols[2], nil)),
				})
			} else if len(cols) == 2 && cols[0] != "" && cols[1] != "" {
				id := strconv.Itoa(idx)
				idx++
				if prefix != "" {
					id = prefix + "-" + id
				}
				out = append(out, latticeInputItem{
					ID:      id,
					Left:    "",
					Reading: cols[1],
				})
			}
		}
		return out, nil
	}
}

func formatLatticeLine(item latticeInputItem, lb *latticeBuilder, conn *matrix) (string, int) {
	words := lb.build(item.Reading)
	readingLen := len([]rune(item.Reading))
	bw := backwardLattice(readingLen, words, conn)

	keep := make([]int, 0, len(words))
	newIndex := make([]int, len(words))
	for i := range newIndex {
		newIndex[i] = -1
	}
	for i := range words {
		if bw.g[i] != backwardInf {
			newIndex[i] = len(keep)
			keep = append(keep, i)
		}
	}

	var sb strings.Builder
	sb.WriteString(`{"id":`)
	writeJSONString(&sb, item.ID)
	sb.WriteString(`,"left":`)
	writeJSONString(&sb, item.Left)
	sb.WriteString(`,"reading":`)
	writeJSONString(&sb, item.Reading)
	sb.WriteString(`,"words":[`)
	for k, i := range keep {
		if k > 0 {
			sb.WriteByte(',')
		}
		w := words[i]
		nxt := -1
		if bw.next[i] >= 0 {
			nxt = newIndex[bw.next[i]]
		}
		sb.WriteByte('[')
		writeJSONString(&sb, w.surf)
		sb.WriteByte(',')
		sb.WriteString(strconv.Itoa(w.start))
		sb.WriteByte(',')
		sb.WriteString(strconv.Itoa(w.len))
		sb.WriteByte(',')
		sb.WriteString(strconv.Itoa(w.lid))
		sb.WriteByte(',')
		sb.WriteString(strconv.Itoa(w.rid))
		sb.WriteByte(',')
		sb.WriteString(strconv.Itoa(w.cost))
		sb.WriteByte(',')
		sb.WriteString(strconv.FormatInt(bw.g[i], 10))
		sb.WriteByte(',')
		sb.WriteString(strconv.Itoa(nxt))
		sb.WriteByte(']')
	}
	sb.WriteString("]}\n")
	return sb.String(), len(keep)
}

func writeJSONString(sb *strings.Builder, s string) {
	sb.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			sb.WriteString(`\"`)
		case '\\':
			sb.WriteString(`\\`)
		case '\n':
			sb.WriteString(`\n`)
		case '\t':
			sb.WriteString(`\t`)
		default:
			if r < 0x20 {
				fmt.Fprintf(sb, `\u%04x`, r)
			} else {
				sb.WriteRune(r)
			}
		}
	}
	sb.WriteByte('"')
}

func dumpLattices(items []latticeInputItem, lb *latticeBuilder, conn *matrix, outPath string, threads int) (int, int64, error) {
	if threads <= 0 {
		threads = 1
	}
	lines := make([]string, len(items))
	counts := make([]int, len(items))
	jobs := make(chan int, len(items))
	for i := range items {
		jobs <- i
	}
	close(jobs)

	var wg sync.WaitGroup
	for t := 0; t < threads; t++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				lines[i], counts[i] = formatLatticeLine(items[i], lb, conn)
			}
		}()
	}
	wg.Wait()

	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return 0, 0, err
	}
	f, err := os.Create(outPath)
	if err != nil {
		return 0, 0, err
	}
	bw := bufio.NewWriterSize(f, 1<<20)
	var totalWords int64
	for i, l := range lines {
		if _, err := bw.WriteString(l); err != nil {
			_ = f.Close()
			return 0, 0, err
		}
		totalWords += int64(counts[i])
	}
	if err := bw.Flush(); err != nil {
		_ = f.Close()
		return 0, 0, err
	}
	return len(items), totalWords, f.Close()
}

func cmdDumpLattice(args []string) {
	fs := flag.NewFlagSet("dump-lattice", flag.ExitOnError)
	assetsDir := fs.String("assets", "", "Jasmine Android assets ディレクトリ (system/sudachi/neologd/symbol_lattice を直接読み込み)")
	sysPath := fs.String("sys", "", "mozc_system.tsv のパス (-assets 未指定時に必須)")
	extPaths := fs.String("ext", "", "拡張辞書 TSV のパス (任意、カンマ区切りで複数可)")
	symbolPath := fs.String("symbol", "", "symbol.tsv のパス (任意)")
	idDefPath := fs.String("id-def", "", "id.def のパス (-symbol 指定時に必須)")
	connPath := fs.String("conn", "", "connection.bin のパス (必須)")
	inputPath := fs.String("input", "", "評価入力ファイル (.json / .jsonl / .tsv) のパス (必須)")
	prefix := fs.String("prefix", "", "ID 接頭辞 (例: ajimee)")
	outPath := fs.String("out", "", "出力 *_lattices.jsonl のパス (必須)")
	threads := fs.Int("threads", runtime.NumCPU(), "並列数")
	check(fs.Parse(args))

	if (*assetsDir == "" && *sysPath == "") || *connPath == "" || *inputPath == "" || *outPath == "" {
		fmt.Fprintln(os.Stderr, "usage: dump-lattice (-assets <jasmine/app/src/main/assets> | -sys <mozc_system.tsv> [-ext <ext.tsv>] [-symbol <symbol.tsv> -id-def <id.def>]) -conn <connection.bin> -input <items> [-prefix <prefix>] -out <lattices.jsonl>")
		os.Exit(2)
	}

	t0 := time.Now()
	conn := loadMatrixFrom(*connPath)
	var lb *latticeBuilder
	var err error
	if *assetsDir != "" {
		lb, err = loadLatticeBuilderFromAssets(*assetsDir)
	} else {
		lb, err = loadLatticeBuilder(*sysPath, *extPaths, *symbolPath, *idDefPath)
	}
	check(err)
	items, err := loadLatticeInputItems(*inputPath, *prefix)
	check(err)
	n, totalWords, err := dumpLattices(items, lb, conn, *outPath, *threads)
	check(err)
	fmt.Printf("dump-lattice: items=%d words=%d out=%s [%.2fs]\n", n, totalWords, *outPath, time.Since(t0).Seconds())
}
