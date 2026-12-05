package main

// JasmineConversion の学習の段で共有するもの: 置き場、数字のまとめ (num_class)、正解経路の読み、.npy の読み書き、桶に分けた数え (Spill)。
// Python 版 (tools/jasmine_conversion_tables.py ほか) と同じ出力を作る。

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"unicode/utf8"
)

const (
	defaultCorpus = "corpus_natfull" // 自然な文 8,394 万文 (10/28 から既定)
	shift         = 21 // 語の番号のビット数。自然な文の語彙 (107 万語) は 2^20 を超える (20 では組の鍵が重なっていた、10/29)
	spillBuckets  = 64
	workers       = 10
	chunk         = 200_000
)

var root = func() string {
	if env := os.Getenv("KKC_WORK_DIR"); env != "" {
		return env
	}
	if wd, err := os.Getwd(); err == nil {
		for d := wd; ; d = filepath.Dir(d) {
			if _, err := os.Stat(filepath.Join(d, ".tmp", "kkc")); err == nil {
				return d
			}
			if filepath.Dir(d) == d {
				break
			}
		}
	}
	if wd, err := os.Getwd(); err == nil {
		return wd
	}
	return "."
}()

func envOr(name, def string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	return def
}

func defaultPythonExe() string {
	if v := os.Getenv("PYTHON_EXE"); v != "" {
		return v
	}
	for _, cand := range []string{"python3", "python"} {
		if p, err := exec.LookPath(cand); err == nil {
			return p
		}
	}
	return "python3"
}

func defaultStreamPy() string {
	if v := os.Getenv("JASMINE_STREAM_PY"); v != "" {
		return v
	}
	if wd, err := os.Getwd(); err == nil {
		p := filepath.Join(wd, "scripts", "stream_parquet.py")
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	if exe, err := os.Executable(); err == nil {
		for d := filepath.Dir(exe); ; d = filepath.Dir(d) {
			p := filepath.Join(d, "scripts", "stream_parquet.py")
			if _, err := os.Stat(p); err == nil {
				return p
			}
			if filepath.Dir(d) == d {
				break
			}
		}
	}
	return filepath.Join(root, "scripts", "stream_parquet.py")
}

func defaultAssetsDir() string {
	if v := os.Getenv("JASMINE_ASSETS_DIR"); v != "" {
		return v
	}
	return filepath.Join(kkcDir(), "fw2_assets")
}

func defaultScratchDir(sub string) string {
	return filepath.Join(os.TempDir(), "jasmine-conversion", sub)
}

func requireFlag(fs *flag.FlagSet, name, val string) {
	if strings.TrimSpace(val) == "" {
		fmt.Fprintf(os.Stderr, "error: required flag -%s is not set\n", name)
		if fs != nil {
			fs.Usage()
		}
		os.Exit(2)
	}
}

func kkcDir() string { return filepath.Join(root, ".tmp", "kkc") }

func corpusName() string {
	if v := os.Getenv("KKC_CORPUS"); v != "" {
		return v
	}
	return defaultCorpus
}

func corpusDir() string   { return filepath.Join(kkcDir(), corpusName()) }
func goldPath() string    { return filepath.Join(corpusDir(), "gold", "gold.tsv") }
func statsDir() string    { return filepath.Join(corpusDir(), "stats") }
func tablesDir() string   { return filepath.Join(corpusDir(), "tables") }
func trainRegions() string { return filepath.Join(kkcDir(), "samples", "train_regions.jsonl") }

func envInt(name string, def int) int {
	if v := os.Getenv(name); v != "" {
		n, err := strconv.Atoi(v)
		check(err)
		return n
	}
	return def
}

func check(err error) {
	if err != nil {
		panic(err)
	}
}

// numClass: 数字は 1 字ずつ 0 にまとめる (半角・全角とも)。
func numClass(s string) string {
	if !strings.ContainsFunc(s, isDigit) {
		return s
	}
	var b strings.Builder
	for _, r := range s {
		if isDigit(r) {
			b.WriteByte('0')
		} else {
			b.WriteRune(r)
		}
	}
	return b.String()
}

func isDigit(r rune) bool { return r >= '0' && r <= '9' || r >= '０' && r <= '９' }

// isContent: 内容語 (漢字を含む、または 2 字以上でカタカナ・゠ を含む)。
func isContent(w string) bool {
	kata := false
	for _, r := range w {
		if r >= '一' && r <= '鿿' {
			return true
		}
		if r >= '゠' && r <= 'ヿ' {
			kata = true
		}
	}
	return kata && utf8.RuneCountInString(w) >= 2
}

// surfaces: 正解経路の語の欄 (4 列目) を語の表記の列にする。kind 2 (英字などの連なり) は <X>、数字は 0 にまとめる。
func surfaces(col string) []string {
	ws := strings.Split(col, "\x1e")
	out := make([]string, len(ws))
	for i, w := range ws {
		f := strings.Split(w, "\x1f")
		if len(f) > 6 && f[6] == "2" {
			out[i] = "<X>"
		} else {
			out[i] = numClass(f[5])
		}
	}
	return out
}

// readRange: path の [start, end) バイトで始まる行を、タブで分けた欄にして fn に渡す。fn が false を返したらやめる。
func readRange(path string, start, end int64, fn func(cols []string) bool) {
	f, err := os.Open(path)
	check(err)
	defer f.Close()
	pos := start
	if start > 0 {
		_, err = f.Seek(start-1, io.SeekStart)
		check(err)
	}
	r := bufio.NewReaderSize(f, 1<<20)
	if start > 0 {
		// 1 バイト前から読み捨てる (start がちょうど行の頭なら改行 1 字だけ捨てる)
		line, err := r.ReadBytes('\n')
		if err != nil && err != io.EOF {
			panic(err)
		}
		pos += int64(len(line)) - 1
	}
	for pos < end {
		line, err := r.ReadBytes('\n')
		if len(line) == 0 {
			break
		}
		pos += int64(len(line))
		if !fn(strings.Split(strings.TrimSuffix(string(line), "\n"), "\t")) {
			return
		}
		if err == io.EOF {
			break
		}
	}
}

func fileSize(path string) int64 {
	st, err := os.Stat(path)
	check(err)
	return st.Size()
}

func cuts(start, size int64, n int) []int64 {
	out := make([]int64, n+1)
	for k := 0; k <= n; k++ {
		out[k] = start + (size-start)*int64(k)/int64(n)
	}
	return out
}

func loadVocab() ([]string, map[string]int) {
	f, err := os.Open(filepath.Join(statsDir(), "unigram.tsv"))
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
	index := make(map[string]int, len(words))
	for i, w := range words {
		index[w] = i
	}
	return words, index
}

func loadOwnIDs() map[string]bool {
	ids := map[string]bool{}
	f, err := os.Open(trainRegions())
	check(err)
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<26)
	for sc.Scan() {
		// {"id": "...", ...} の id だけを取る
		var v struct{ ID string `json:"id"` }
		check(jsonUnmarshal(sc.Bytes(), &v))
		ids[v.ID] = true
	}
	check(sc.Err())
	return ids
}

// ---------------------------------------------------------------- .npy

func npyHeader(descr string, n int) []byte {
	dict := fmt.Sprintf("{'descr': '%s', 'fortran_order': False, 'shape': (%d,), }", descr, n)
	total := 10 + len(dict) + 1
	pad := (64 - total%64) % 64
	h := dict + strings.Repeat(" ", pad) + "\n"
	var b bytes.Buffer
	b.WriteString("\x93NUMPY\x01\x00")
	check(binary.Write(&b, binary.LittleEndian, uint16(len(h))))
	b.WriteString(h)
	return b.Bytes()
}

func writeNpy[T uint64 | int64 | int32 | int8 | uint8 | float32](path string, descr string, data []T) {
	f, err := os.Create(path)
	check(err)
	w := bufio.NewWriterSize(f, 1<<22)
	_, err = w.Write(npyHeader(descr, len(data)))
	check(err)
	check(binary.Write(w, binary.LittleEndian, data))
	check(w.Flush())
	check(f.Close())
}

func writeNpyBool(path string, data []bool) {
	b := make([]uint8, len(data))
	for i, v := range data {
		if v {
			b[i] = 1
		}
	}
	writeNpy(path, "|b1", b)
}

// ---------------------------------------------------------------- 桶に分けた数え

type rec struct {
	k uint64
	c uint32
}

// uniqueCounts: keys を整列して同じ鍵の回数をまとめる (counts が nil なら 1 回ずつ)。
func uniqueCounts(keys []uint64) []rec {
	radixSort(keys, nil)
	out := make([]rec, 0, len(keys)/2)
	for i := 0; i < len(keys); {
		j := i + 1
		for j < len(keys) && keys[j] == keys[i] {
			j++
		}
		out = append(out, rec{keys[i], uint32(j - i)})
		i = j
	}
	return out
}

// Spill: 数えた (鍵, 回数) を、鍵の範囲で分けた桶ごとにディスクへ書き足し、最後に桶ごとにまとめる (Python の Spill と同じ考え)。
type Spill struct {
	dir, kind string
	bounds    []uint64
	mu        sync.Mutex
	files     map[[2]int]*spillFile // (桶, 書き手) ごとに開いたままにする (開き直すたびにウイルス対策の検査が走って遅い)
}

type spillFile struct {
	f *os.File
	w *bufio.Writer
}

func newSpill(dir, kind string, bounds []uint64) *Spill {
	check(os.MkdirAll(dir, 0o755))
	return &Spill{dir: dir, kind: kind, bounds: bounds, files: map[[2]int]*spillFile{}}
}

func (s *Spill) path(b, wid int) string {
	return filepath.Join(s.dir, fmt.Sprintf("%s_%03d_%d.bin", s.kind, b, wid))
}

// add: keys (整列していなくてよい) を数えて桶ごとのファイルに書き足す。
func (s *Spill) add(wid int, keys []uint64) {
	recs := uniqueCounts(keys)
	start := 0
	for b := 0; b <= len(s.bounds); b++ {
		end := len(recs)
		if b < len(s.bounds) {
			end = start + sortSearch(recs[start:], s.bounds[b])
		}
		if end > start {
			sf := s.file(b, wid)
			var buf [12]byte
			for _, r := range recs[start:end] {
				binary.LittleEndian.PutUint64(buf[:], r.k)
				binary.LittleEndian.PutUint32(buf[8:], r.c)
				_, err := sf.w.Write(buf[:])
				check(err)
			}
		}
		start = end
	}
}

func (s *Spill) file(b, wid int) *spillFile {
	s.mu.Lock()
	defer s.mu.Unlock()
	sf := s.files[[2]int{b, wid}]
	if sf == nil {
		f, err := os.OpenFile(s.path(b, wid), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
		check(err)
		sf = &spillFile{f, bufio.NewWriterSize(f, 1<<20)}
		s.files[[2]int{b, wid}] = sf
	}
	return sf
}

func (s *Spill) closeAll() {
	for _, sf := range s.files {
		check(sf.w.Flush())
		check(sf.f.Close())
	}
	s.files = map[[2]int]*spillFile{}
}

func sortSearch(recs []rec, bound uint64) int {
	lo, hi := 0, len(recs)
	for lo < hi {
		m := (lo + hi) / 2
		if recs[m].k < bound {
			lo = m + 1
		} else {
			hi = m
		}
	}
	return lo
}

// merge: 桶ごとにまとめて keysPath (uint64) と countsPath (int32) に書く。返り値は (種類の数, 2 回以上の種類の数)。
func (s *Spill) merge(keysPath, countsPath string) (int, int) {
	s.closeAll()
	type part struct{ k []uint64; c []int32 }
	nb := len(s.bounds) + 1
	parts := make([]part, nb)
	var wg sync.WaitGroup
	sem := make(chan struct{}, 4) // 桶をまとめるのは 4 本まで (メモリ)
	for b := 0; b < nb; b++ {
		wg.Add(1)
		go func(b int) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			files, _ := filepath.Glob(filepath.Join(s.dir, fmt.Sprintf("%s_%03d_*.bin", s.kind, b)))
			var ks []uint64
			var cs []uint32
			for _, fn := range files {
				data, err := os.ReadFile(fn)
				check(err)
				for i := 0; i+12 <= len(data); i += 12 {
					ks = append(ks, binary.LittleEndian.Uint64(data[i:]))
					cs = append(cs, binary.LittleEndian.Uint32(data[i+8:]))
				}
				check(os.Remove(fn))
			}
			radixSort(ks, cs)
			var p part
			for i := 0; i < len(ks); {
				j, c := i, int64(0)
				for j < len(ks) && ks[j] == ks[i] {
					c += int64(cs[j])
					j++
				}
				p.k = append(p.k, ks[i])
				p.c = append(p.c, int32(c))
				i = j
			}
			parts[b] = p
		}(b)
	}
	wg.Wait()
	var keys []uint64
	var counts []int32
	ge2 := 0
	for _, p := range parts {
		keys = append(keys, p.k...)
		counts = append(counts, p.c...)
		for _, c := range p.c {
			if c >= 2 {
				ge2++
			}
		}
	}
	writeNpy(keysPath, "<u8", keys)
	writeNpy(countsPath, "<i4", counts)
	return len(keys), ge2
}

// quantileBounds: 見本の鍵から桶の境目 (buckets - 1 個まで、重複なし) を決める。
func quantileBounds(keys []uint64, buckets int) []uint64 {
	k := slices.Clone(keys)
	radixSort(k, nil)
	var out []uint64
	for i := 1; i < buckets; i++ {
		out = append(out, k[i*len(k)/buckets])
	}
	return slices.Compact(out)
}

func equalBounds(buckets int) []uint64 {
	out := make([]uint64, buckets-1)
	step := uint64(math.MaxUint64)/uint64(buckets) + 1 // 2^64 / buckets
	for i := range out {
		out[i] = uint64(i+1) * step
	}
	return out
}
