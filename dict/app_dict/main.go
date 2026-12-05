// dict/app_dict builds Jasmine Android LOUDS dictionary assets directly in Go,
// replacing JVM/JUnit build tests (SymbolDictionaryBuildTest / CleanDictToolTest.buildApp).
//
// Modes:
//   - symbol:    tools/dictionary/symbol.tsv + id.def + pos_table.dat
//                -> {yomi,tango,token}_symbol.dat (raw Java ObjectOutputStream)
//   - extension: clean_{sudachi,neologd}.tsv (or clean_selected.tsv with -src-filter) + pos_table.dat
//                -> {yomi,tango,token}_<suffix>.dat.zip (zipped Java ObjectOutputStream)
package main

import (
	"bufio"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode/utf16"

	"golang.org/x/text/unicode/norm"
)

type posKey struct {
	lid int16
	rid int16
}

type posTable struct {
	leftIDs  []int16
	rightIDs []int16
	index    map[posKey]int16
}

func loadPosTable(path string) (*posTable, error) {
	if !strings.HasSuffix(strings.ToLower(path), ".dat") {
		return nil, fmt.Errorf("pos-table %q must be a binary pos_table.dat file (TSV files are not supported because posTableIndex must match app/src/main/assets/pos_table.dat row indices)", path)
	}
	var leftIDs, rightIDs []int16
	err := readRawJavaObjects(path, func(jr *javaObjectReader) error {
		var err error
		leftIDs, err = jr.readShortArray()
		if err != nil {
			return fmt.Errorf("read leftIds: %w", err)
		}
		rightIDs, err = jr.readShortArray()
		if err != nil {
			return fmt.Errorf("read rightIds: %w", err)
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("load pos_table.dat %s: %w", path, err)
	}
	if len(leftIDs) != len(rightIDs) {
		return nil, fmt.Errorf("pos_table.dat length mismatch: left=%d right=%d", len(leftIDs), len(rightIDs))
	}
	if len(leftIDs) > 32767 {
		return nil, fmt.Errorf("pos_table.dat too large: %d entries (exceeds int16 max)", len(leftIDs))
	}
	idx := make(map[posKey]int16, len(leftIDs))
	for i := range leftIDs {
		k := posKey{lid: leftIDs[i], rid: rightIDs[i]}
		if _, exists := idx[k]; !exists {
			idx[k] = int16(i)
		}
	}
	return &posTable{leftIDs: leftIDs, rightIDs: rightIDs, index: idx}, nil
}

func loadIDDef(path string) (map[string]int16, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	out := make(map[string]int16, 4096)
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimRight(sc.Text(), "\r\n")
		if strings.TrimSpace(line) == "" {
			continue
		}
		sp := strings.IndexByte(line, ' ')
		if sp <= 0 {
			continue
		}
		id, err := strconv.Atoi(line[:sp])
		if err != nil || id < -32768 || id > 32767 {
			return nil, fmt.Errorf("id.def bad id in %q: %w", line, err)
		}
		name := line[sp+1:]
		out[name] = int16(id)
	}
	return out, sc.Err()
}

func loadSymbolTSV(tsvPath string, posIDs map[string]int16) ([]dictEntry, error) {
	f, err := os.Open(tsvPath)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var entries []dictEntry
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimRight(sc.Text(), "\r\n")
		if strings.TrimSpace(line) == "" || strings.HasPrefix(line, "# ") {
			continue
		}
		cols := strings.Split(line, "\t")
		if len(cols) != 4 {
			return nil, fmt.Errorf("%s:%d: expected 4 columns, got %d (%q)", tsvPath, lineNo, len(cols), line)
		}
		id, ok := posIDs[cols[2]]
		if !ok {
			return nil, fmt.Errorf("%s:%d: unknown POS %q", tsvPath, lineNo, cols[2])
		}
		cost, err := strconv.Atoi(cols[3])
		if err != nil || cost < -32768 || cost > 32767 {
			return nil, fmt.Errorf("%s:%d: invalid cost %q", tsvPath, lineNo, cols[3])
		}
		entries = append(entries, dictEntry{
			yomi:  cols[0],
			tango: norm.NFC.String(cols[1]),
			lid:   id,
			rid:   id,
			cost:  int16(cost),
		})
	}
	return entries, sc.Err()
}

// loadExtensionTSV reads either:
//   - 5-column TSV: yomi \t surface \t lid \t rid \t cost
//   - 10-column clean_selected.tsv: src \t yomi \t surface \t lid \t rid \t cost \t ...
//
// When srcFilter is non-empty (e.g. "sudachi" or "neologd"), only matching rows from 10-col input are kept.
func loadExtensionTSV(tsvPath, srcFilter string) ([]dictEntry, error) {
	f, err := os.Open(tsvPath)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var entries []dictEntry
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 256*1024), 16*1024*1024)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimRight(sc.Text(), "\r\n")
		if strings.TrimSpace(line) == "" {
			continue
		}
		cols := strings.Split(line, "\t")
		var yomi, tango, lidS, ridS, costS string
		if srcFilter != "" {
			if len(cols) < 6 {
				return nil, fmt.Errorf("%s:%d: expected >=6 cols with -src-filter, got %d", tsvPath, lineNo, len(cols))
			}
			src := cols[0]
			switch srcFilter {
			case "sudachi":
				if !strings.HasPrefix(src, "sudachi") {
					continue
				}
			default:
				if src != srcFilter {
					continue
				}
			}
			yomi, tango, lidS, ridS, costS = cols[1], cols[2], cols[3], cols[4], cols[5]
		} else {
			if len(cols) < 5 {
				return nil, fmt.Errorf("%s:%d: expected >=5 cols, got %d", tsvPath, lineNo, len(cols))
			}
			yomi, tango, lidS, ridS, costS = cols[0], cols[1], cols[2], cols[3], cols[4]
		}
		lid, err := strconv.Atoi(lidS)
		if err != nil || lid < -32768 || lid > 32767 {
			return nil, fmt.Errorf("%s:%d: lid out of int16 range: %q", tsvPath, lineNo, lidS)
		}
		rid, err := strconv.Atoi(ridS)
		if err != nil || rid < -32768 || rid > 32767 {
			return nil, fmt.Errorf("%s:%d: rid out of int16 range: %q", tsvPath, lineNo, ridS)
		}
		cost, err := strconv.Atoi(costS)
		if err != nil || cost < -32768 || cost > 32767 {
			return nil, fmt.Errorf("%s:%d: cost out of int16 range: %q", tsvPath, lineNo, costS)
		}
		entries = append(entries, dictEntry{
			yomi:  yomi,
			tango: norm.NFC.String(tango),
			lid:   int16(lid),
			rid:   int16(rid),
			cost:  int16(cost),
		})
	}
	return entries, sc.Err()
}

type buildOptions struct {
	outDir   string
	suffix   string
	zipped   bool
	posTable *posTable
}

func buildAndVerifyTriple(entries []dictEntry, opts buildOptions) error {
	if len(entries) == 0 {
		return fmt.Errorf("no dictionary entries to build")
	}
	t0 := time.Now()

	byReading := make(map[string][]dictEntry)
	for _, e := range entries {
		if _, ok := opts.posTable.index[posKey{lid: e.lid, rid: e.rid}]; !ok {
			return fmt.Errorf("POS (%d, %d) missing from pos_table for (%q -> %q)", e.lid, e.rid, e.yomi, e.tango)
		}
		byReading[e.yomi] = append(byReading[e.yomi], e)
	}

	readings := make([]string, 0, len(byReading))
	for r := range byReading {
		readings = append(readings, r)
	}
	sort.Slice(readings, func(i, j int) bool {
		if len(readings[i]) != len(readings[j]) {
			return len(readings[i]) < len(readings[j])
		}
		return readings[i] < readings[j]
	})

	// 1. Build tango (word) trie
	wordRoot := newTrieNode()
	customSurfaces := make(map[string]struct{})
	for _, r := range readings {
		for _, e := range byReading[r] {
			if _, omitted := nodeIDWithoutTrie(r, e.tango); !omitted {
				if _, seen := customSurfaces[e.tango]; !seen {
					customSurfaces[e.tango] = struct{}{}
					wordRoot.insertUTF16(utf16.Encode([]rune(e.tango)))
				}
			}
		}
	}
	wordRoot.sortChildrenLexicographically()
	wordLouds := buildWordLoudsUTF16(wordRoot)
	surfaceToNodePos := make(map[string]int32, len(customSurfaces)*2)
	collectLeafPositionsUTF16(wordRoot, make([]uint16, 0, 64), surfaceToNodePos)

	// 2. Build reading trie
	readingRoot := newTrieNode()
	for _, r := range readings {
		readingRoot.insertUTF16(utf16.Encode([]rune(r)))
	}
	readingRoot.sortChildrenLexicographically()
	readingLouds, tokensByTermID, err := buildReadingLoudsUTF16(readingRoot, byReading)
	if err != nil {
		return err
	}

	// 3. Build TokenArray
	totalTokens := len(entries)
	posTableIndices := make([]int16, totalTokens)
	wordCosts := make([]int16, totalTokens)
	nodeIDs := make([]int32, totalTokens)
	var tokenBits bitSet
	bitPos := 0
	tokIdx := 0
	for _, list := range tokensByTermID {
		bitPos++ // 0-bit delimiter marking start of termID group
		for _, e := range list {
			tokenBits.set(bitPos)
			bitPos++
			posTableIndices[tokIdx] = opts.posTable.index[posKey{lid: e.lid, rid: e.rid}]
			wordCosts[tokIdx] = e.cost
			if specialID, ok := nodeIDWithoutTrie(e.yomi, e.tango); ok {
				nodeIDs[tokIdx] = specialID
			} else {
				pos, ok := surfaceToNodePos[e.tango]
				if !ok || pos <= 0 {
					return fmt.Errorf("missing tango LOUDS node for %q", e.tango)
				}
				nodeIDs[tokIdx] = pos
			}
			tokIdx++
		}
	}
	// Trailing 0 delimiter + 1 sentinel bit so select0(lastTermID + 1) succeeds even on a 64-bit word boundary.
	tokenBits.set(bitPos + 1)

	// 4. Write output files
	if err := os.MkdirAll(opts.outDir, 0o755); err != nil {
		return err
	}
	yomiName := fmt.Sprintf("yomi_%s.dat", opts.suffix)
	tangoName := fmt.Sprintf("tango_%s.dat", opts.suffix)
	tokenName := fmt.Sprintf("token_%s.dat", opts.suffix)

	writeObj := func(entryName string, fn func(*javaObjectWriter)) (string, error) {
		if opts.zipped {
			p := filepath.Join(opts.outDir, entryName+".zip")
			return p, writeZippedJavaObjects(p, entryName, fn)
		}
		p := filepath.Join(opts.outDir, entryName)
		return p, writeRawJavaObjects(p, fn)
	}

	yomiPath, err := writeObj(yomiName, func(jw *javaObjectWriter) {
		jw.writeBitSet(&readingLouds.lbs)
		jw.writeBitSet(&readingLouds.isLeaf)
		jw.writeCharArray(readingLouds.labels)
		jw.writeIntArray(readingLouds.termIDs)
	})
	if err != nil {
		return fmt.Errorf("write yomi: %w", err)
	}

	tangoPath, err := writeObj(tangoName, func(jw *javaObjectWriter) {
		jw.writeBitSet(&wordLouds.lbs)
		jw.writeBitSet(&wordLouds.isLeaf)
		jw.writeCharArray(wordLouds.labels)
	})
	if err != nil {
		return fmt.Errorf("write tango: %w", err)
	}

	tokenPath, err := writeObj(tokenName, func(jw *javaObjectWriter) {
		jw.writeShortArray(posTableIndices)
		jw.writeShortArray(wordCosts)
		jw.writeIntArray(nodeIDs)
		jw.writeBitSet(&tokenBits)
	})
	if err != nil {
		return fmt.Errorf("write token: %w", err)
	}

	// 5. Round-trip verification
	if err := verifyTripleRoundTrip(yomiPath, tangoPath, tokenPath, opts.zipped, opts.posTable, byReading); err != nil {
		return fmt.Errorf("round-trip verification failed: %w", err)
	}

	fmt.Printf("Built & verified %s in %.2fs: readings=%d entries=%d (zipped=%v)\n",
		opts.suffix, time.Since(t0).Seconds(), len(byReading), totalTokens, opts.zipped)
	for _, p := range []string{yomiPath, tangoPath, tokenPath} {
		if fi, err := os.Stat(p); err == nil {
			fmt.Printf("  %s (%d bytes)\n", p, fi.Size())
		}
	}
	return nil
}

func verifyTripleRoundTrip(
	yomiPath, tangoPath, tokenPath string,
	zipped bool,
	pt *posTable,
	expected map[string][]dictEntry,
) error {
	readObj := func(path string, fn func(*javaObjectReader) error) error {
		if zipped {
			return readZippedJavaObjects(path, fn)
		}
		return readRawJavaObjects(path, fn)
	}

	var yomiLBS, yomiLeaf *bitSet
	var yomiLabels []uint16
	var yomiTermIDs []int32
	if err := readObj(yomiPath, func(jr *javaObjectReader) error {
		var err error
		if yomiLBS, err = jr.readBitSet(); err != nil {
			return err
		}
		if yomiLeaf, err = jr.readBitSet(); err != nil {
			return err
		}
		if yomiLabels, err = jr.readCharArray(); err != nil {
			return err
		}
		if yomiTermIDs, err = jr.readIntArray(); err != nil {
			return err
		}
		return nil
	}); err != nil {
		return fmt.Errorf("read %s: %w", yomiPath, err)
	}

	var tangoLBS *bitSet
	var tangoLabels []uint16
	if err := readObj(tangoPath, func(jr *javaObjectReader) error {
		var err error
		if tangoLBS, err = jr.readBitSet(); err != nil {
			return err
		}
		if _, err = jr.readBitSet(); err != nil {
			return err
		}
		if tangoLabels, err = jr.readCharArray(); err != nil {
			return err
		}
		return nil
	}); err != nil {
		return fmt.Errorf("read %s: %w", tangoPath, err)
	}

	var posIdx, costs []int16
	var nodeIDs []int32
	var tokBits *bitSet
	if err := readObj(tokenPath, func(jr *javaObjectReader) error {
		var err error
		if posIdx, err = jr.readShortArray(); err != nil {
			return err
		}
		if costs, err = jr.readShortArray(); err != nil {
			return err
		}
		if nodeIDs, err = jr.readIntArray(); err != nil {
			return err
		}
		if tokBits, err = jr.readBitSet(); err != nil {
			return err
		}
		return nil
	}); err != nil {
		return fmt.Errorf("read %s: %w", tokenPath, err)
	}

	for reading, want := range expected {
		nodePos := lookupReadingNodeIndex(yomiLBS, yomiLabels, reading)
		if nodePos <= 0 || !yomiLeaf.get(nodePos) {
			return fmt.Errorf("reading %q not found in yomi LOUDS", reading)
		}
		leafRank := yomiLeaf.rank1(nodePos) - 1
		if leafRank < 0 || leafRank >= len(yomiTermIDs) {
			return fmt.Errorf("reading %q leafRank=%d out of range", reading, leafRank)
		}
		termID := int(yomiTermIDs[leafRank])
		b0 := tokBits.select0(termID)
		b1 := tokBits.select0(termID + 1)
		if b0 < 0 || b1 < 0 || b1 <= b0 {
			return fmt.Errorf("reading %q termID=%d invalid token bit bounds [%d, %d)", reading, termID, b0, b1)
		}
		startTok := tokBits.rank1(b0)
		endTok := tokBits.rank1(b1)
		if endTok-startTok != len(want) {
			return fmt.Errorf("reading %q token count mismatch: got %d want %d", reading, endTok-startTok, len(want))
		}
		for i := 0; i < len(want); i++ {
			ti := startTok + i
			var surface string
			switch nodeIDs[ti] {
			case -2:
				surface = reading
			case -1:
				surface = hiraToKata(reading)
			default:
				var err error
				surface, err = decodeWordLoudsLetter(tangoLBS, tangoLabels, int(nodeIDs[ti]))
				if err != nil {
					return fmt.Errorf("decode tango for reading %q: %w", reading, err)
				}
			}
			pi := int(posIdx[ti])
			if pi < 0 || pi >= len(pt.leftIDs) {
				return fmt.Errorf("posTableIndex %d out of range", pi)
			}
			got := dictEntry{
				yomi:  reading,
				tango: surface,
				lid:   pt.leftIDs[pi],
				rid:   pt.rightIDs[pi],
				cost:  costs[ti],
			}
			if got != want[i] {
				return fmt.Errorf("reading %q entry[%d] mismatch: got %+v want %+v", reading, i, got, want[i])
			}
		}
	}
	return nil
}

func runSymbol(args []string) error {
	fs := flag.NewFlagSet("symbol", flag.ExitOnError)
	tsvPath := fs.String("tsv", "", "Path to tools/dictionary/symbol.tsv")
	idDefPath := fs.String("id-def", "", "Path to Mozc id.def (e.g. app/src/main/assets/id.def)")
	posTablePath := fs.String("pos-table", "", "Path to app/src/main/assets/pos_table.dat")
	outDir := fs.String("out-dir", "", "Output directory (e.g. app/src/main/assets/symbol_lattice)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *tsvPath == "" || *idDefPath == "" || *posTablePath == "" || *outDir == "" {
		return fmt.Errorf("usage: app_dict symbol -tsv <symbol.tsv> -id-def <id.def> -pos-table <pos_table.dat> -out-dir <dir>")
	}
	posIDs, err := loadIDDef(*idDefPath)
	if err != nil {
		return err
	}
	pt, err := loadPosTable(*posTablePath)
	if err != nil {
		return err
	}
	entries, err := loadSymbolTSV(*tsvPath, posIDs)
	if err != nil {
		return err
	}
	return buildAndVerifyTriple(entries, buildOptions{
		outDir:   *outDir,
		suffix:   "symbol",
		zipped:   false,
		posTable: pt,
	})
}

func runExtension(args []string) error {
	fs := flag.NewFlagSet("extension", flag.ExitOnError)
	tsvPath := fs.String("tsv", "", "Path to extension dictionary TSV (5-col or 10-col clean_selected.tsv)")
	srcFilter := fs.String("src-filter", "", "Optional source filter for 10-col clean_selected.tsv (e.g. sudachi, neologd)")
	suffix := fs.String("suffix", "", "Output suffix (e.g. sudachi, neologd)")
	posTablePath := fs.String("pos-table", "", "Path to app/src/main/assets/pos_table.dat")
	outDir := fs.String("out-dir", "", "Output directory (e.g. app/src/main/assets/sudachi)")
	zipped := fs.Bool("zip", true, "Write zipped .dat.zip files (default true)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *tsvPath == "" || *suffix == "" || *posTablePath == "" || *outDir == "" {
		return fmt.Errorf("usage: app_dict extension -tsv <dict.tsv> -suffix <name> -pos-table <pos_table.dat> -out-dir <dir> [-src-filter sudachi|neologd]")
	}
	pt, err := loadPosTable(*posTablePath)
	if err != nil {
		return err
	}
	entries, err := loadExtensionTSV(*tsvPath, *srcFilter)
	if err != nil {
		return err
	}
	return buildAndVerifyTriple(entries, buildOptions{
		outDir:   *outDir,
		suffix:   *suffix,
		zipped:   *zipped,
		posTable: pt,
	})
}

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: app_dict <symbol|extension> [flags]")
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "symbol":
		err = runSymbol(os.Args[2:])
	case "extension":
		err = runExtension(os.Args[2:])
	default:
		err = fmt.Errorf("unknown subcommand %q (expected symbol or extension)", os.Args[1])
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}
