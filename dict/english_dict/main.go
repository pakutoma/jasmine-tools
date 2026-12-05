package main

import (
	"bufio"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"
)

const (
	minCost         = 700
	maxObservedCost = 7600
	zeroFreqCost    = 7800
)

var contractionSWords = map[string]struct{}{
	"it's":         {},
	"that's":       {},
	"what's":       {},
	"who's":        {},
	"where's":      {},
	"when's":       {},
	"why's":        {},
	"how's":        {},
	"there's":      {},
	"here's":       {},
	"he's":         {},
	"she's":        {},
	"let's":        {},
	"everyone's":   {},
	"someone's":    {},
	"anyone's":     {},
	"nothing's":    {},
	"something's":  {},
	"everything's": {},
}

// allowedShortAlphaReadings restricts 1- and 2-letter pure-ASCII entries from ESDB
// to core English words, common honorifics/abbreviations, and standard units,
// filtering out stray single letters, ordinal fragments ("th", "nd", "rd"),
// state/element codes, and minor acronyms that crowd 2-letter predictive search.
var allowedShortAlphaReadings = map[string]struct{}{
	// 1-letter core words
	"a": {}, "i": {},
	// 2-letter core function words
	"to": {}, "of": {}, "in": {}, "is": {}, "on": {}, "it": {},
	"as": {}, "be": {}, "at": {}, "or": {}, "by": {}, "we": {},
	"an": {}, "he": {}, "if": {}, "my": {}, "so": {}, "up": {},
	"do": {}, "no": {}, "me": {}, "us": {}, "go": {}, "am": {},
	// 2-letter everyday nouns & interjections
	"ad": {}, "ax": {}, "ex": {}, "ox": {}, "pi": {},
	"hi": {}, "oh": {}, "ah": {}, "ha": {}, "eh": {}, "uh": {}, "um": {}, "yo": {},
	// Honorifics & common abbreviations
	"ok": {}, "mr": {}, "ms": {}, "dr": {}, "jr": {}, "sr": {}, "st": {},
	"vs": {}, "pm": {}, "bc": {}, "iq": {}, "hq": {}, "dm": {}, "pr": {},
	"hr": {}, "vp": {}, "dj": {}, "mc": {}, "qa": {}, "cv": {}, "tm": {},
	"ps": {}, "ko": {}, "rv": {}, "xl": {}, "xs": {},
	// Tech / digital / AV
	"ai": {}, "pc": {}, "os": {}, "ip": {}, "id": {},
	"tv": {}, "cd": {}, "lp": {}, "fm": {}, "hd": {}, "qr": {},
	"ac": {}, "dc": {}, "kb": {}, "mb": {}, "gb": {}, "tb": {},
	"ic": {}, "uv": {}, "av": {},
	// Countries & major regions
	"uk": {}, "eu": {}, "un": {}, "jp": {}, "ny": {}, "ca": {}, "la": {}, "nz": {}, "tx": {},
	// Standard units
	"ph": {}, "hz": {}, "db": {}, "kw": {}, "kv": {},
	"cm": {}, "mm": {}, "km": {}, "mg": {}, "kg": {}, "ml": {}, "oz": {}, "ft": {}, "lb": {},
}

// allowedShortContractionReadings permits apostrophe contractions whose stripped
// reading has <= 2 letters ("I'm", "I'd"), excluding fragments like "n't" or "h'm".
var allowedShortContractionReadings = map[string]struct{}{
	"im": {},
	"id": {},
}

func isPureAsciiAlpha(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if !isAsciiAlpha(s[i]) {
			return false
		}
	}
	return true
}

func isCommonContraction(word string) bool {
	apos := strings.IndexByte(word, '\'')
	if apos <= 0 || apos != strings.LastIndexByte(word, '\'') || apos == len(word)-1 {
		return false
	}
	for i := 0; i < len(word); i++ {
		c := word[i]
		if c == '\'' {
			continue
		}
		if !isAsciiAlpha(c) {
			return false
		}
	}
	lower := toLowerAscii(word)
	if _, ok := contractionSWords[lower]; ok {
		return true
	}
	switch lower[apos:] {
	case "'t", "'m", "'ll", "'ve", "'re", "'d":
		return true
	default:
		return false
	}
}

type esdbCandidates struct {
	allSurfaces   []string
	alphaByRead   map[string][]string // reading -> distinct pure-alpha surfaces
	contrByRead   map[string][]string // reading (no apos) -> distinct contraction surfaces
	excludedCount int
	shortFiltered int
}

func loadESDBWordlist(path string, noSuggest map[string]struct{}) (*esdbCandidates, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	res := &esdbCandidates{
		alphaByRead: make(map[string][]string, 150000),
		contrByRead: make(map[string][]string, 512),
	}
	seenSurface := make(map[string]struct{}, 200000)

	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		word := strings.TrimSpace(scanner.Text())
		if word == "" {
			continue
		}
		lower := toLowerAscii(word)
		if _, blocked := noSuggest[lower]; blocked {
			res.excludedCount++
			continue
		}
		if _, dup := seenSurface[word]; dup {
			continue
		}

		if isPureAsciiAlpha(word) {
			if len(lower) <= 2 {
				if _, allowed := allowedShortAlphaReadings[lower]; !allowed {
					res.shortFiltered++
					continue
				}
			}
			seenSurface[word] = struct{}{}
			res.allSurfaces = append(res.allSurfaces, word)
			res.alphaByRead[lower] = append(res.alphaByRead[lower], word)
		} else if isCommonContraction(word) {
			reading := strings.ReplaceAll(lower, "'", "")
			if reading == "" || !isPureAsciiAlpha(reading) {
				continue
			}
			if len(reading) <= 2 {
				if _, allowed := allowedShortContractionReadings[reading]; !allowed {
					res.shortFiltered++
					continue
				}
			}
			if _, blocked := noSuggest[reading]; blocked {
				res.excludedCount++
				continue
			}
			seenSurface[word] = struct{}{}
			res.allSurfaces = append(res.allSurfaces, word)
			res.contrByRead[reading] = append(res.contrByRead[reading], word)
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	return res, nil
}

func countToCost(count uint64, logMax float64) int16 {
	if count == 0 {
		return zeroFreqCost
	}
	if logMax <= 0 {
		return minCost
	}
	ratio := 1.0 - math.Log(float64(count))/logMax
	if ratio < 0 {
		ratio = 0
	} else if ratio > 1 {
		ratio = 1
	}
	cost := int(math.Round(float64(minCost) + ratio*float64(maxObservedCost-minCost)))
	if cost < minCost {
		cost = minCost
	}
	if cost > maxObservedCost {
		cost = maxObservedCost
	}
	return int16(cost)
}

func buildWordEntries(cand *esdbCandidates, idx *vocabIndex, cnt *surfaceCounts, minCount uint64) map[string][]wordEntry {
	// First pass: find max reading count for logarithmic scaling.
	var maxCount uint64 = 1
	for _, surfs := range cand.alphaByRead {
		var sum uint64
		for _, s := range surfs {
			sum += cnt.total[idx.exactToID[s]]
		}
		if sum > maxCount {
			maxCount = sum
		}
	}
	for _, surfs := range cand.contrByRead {
		for _, s := range surfs {
			c := cnt.total[idx.exactToID[s]]
			if c > maxCount {
				maxCount = c
			}
		}
	}
	logMax := math.Log(float64(maxCount))

	byReading := make(map[string][]wordEntry, len(cand.alphaByRead)+len(cand.contrByRead))

	// Pure ASCII alpha: choose one representative casing per reading.
	for reading, surfs := range cand.alphaByRead {
		var totalSum uint64
		bestSurf := surfs[0]
		bestMid := cnt.midExact[idx.exactToID[bestSurf]]
		bestAll := cnt.allExact[idx.exactToID[bestSurf]]

		for _, s := range surfs {
			id := idx.exactToID[s]
			totalSum += cnt.total[id]
			mid := cnt.midExact[id]
			all := cnt.allExact[id]
			if isBetterCasing(s, reading, mid, all, bestSurf, bestMid, bestAll) {
				bestSurf = s
				bestMid = mid
				bestAll = all
			}
		}
		if totalSum < minCount {
			continue
		}
		byReading[reading] = append(byReading[reading], wordEntry{
			reading:     reading,
			surface:     bestSurf,
			cost:        countToCost(totalSum, logMax),
			totalCount:  totalSum,
			midExactCnt: bestMid,
		})
	}

	// Common contractions: keep one representative casing per unique lowercased contraction
	// under the apostrophe-stripped reading (e.g. reading "dont" -> "don't").
	for reading, surfs := range cand.contrByRead {
		byLowerContr := make(map[string][]string, len(surfs))
		for _, s := range surfs {
			lc := toLowerAscii(s)
			byLowerContr[lc] = append(byLowerContr[lc], s)
		}
		for lc, forms := range byLowerContr {
			var totalSum uint64
			bestSurf := forms[0]
			bestMid := cnt.midExact[idx.exactToID[bestSurf]]
			bestAll := cnt.allExact[idx.exactToID[bestSurf]]
			for _, s := range forms {
				id := idx.exactToID[s]
				totalSum += cnt.total[id]
				mid := cnt.midExact[id]
				all := cnt.allExact[id]
				if isBetterCasing(s, lc, mid, all, bestSurf, bestMid, bestAll) {
					bestSurf = s
					bestMid = mid
					bestAll = all
				}
			}
			if totalSum < minCount {
				continue
			}
			byReading[reading] = append(byReading[reading], wordEntry{
				reading:     reading,
				surface:     bestSurf,
				cost:        countToCost(totalSum, logMax),
				totalCount:  totalSum,
				midExactCnt: bestMid,
			})
		}
	}

	for _, list := range byReading {
		sort.Slice(list, func(i, j int) bool {
			if list[i].cost != list[j].cost {
				return list[i].cost < list[j].cost
			}
			return list[i].surface < list[j].surface
		})
	}
	return byReading
}

func isBetterCasing(
	candSurf, lowerRef string, candMid, candAll uint64,
	prevSurf string, prevMid, prevAll uint64,
) bool {
	if candMid != prevMid {
		return candMid > prevMid
	}
	if candAll != prevAll {
		return candAll > prevAll
	}
	candLower := candSurf == lowerRef
	prevLower := prevSurf == lowerRef
	if candLower != prevLower {
		return candLower
	}
	return candSurf < prevSurf
}

func buildAndWriteDictionary(byReading map[string][]wordEntry, outDir string) error {
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}

	// 1. Build word trie (only surfaces differing from their reading)
	wordRoot := newTrieNode()
	customSurfaces := make(map[string]struct{}, len(byReading)/4)
	for _, entries := range byReading {
		for _, e := range entries {
			if e.surface != e.reading {
				customSurfaces[e.surface] = struct{}{}
			}
		}
	}
	for s := range customSurfaces {
		wordRoot.insert(s, 0)
	}
	wordRoot.sortChildrenLexicographically()
	wordLouds := buildWordLouds(wordRoot)
	surfaceToNodePos := make(map[string]int32, len(customSurfaces)*2)
	collectLeafPositions(wordRoot, make([]byte, 0, 64), surfaceToNodePos)
	fmt.Printf("Word trie: surfaces=%d, labels=%d\n", len(customSurfaces), len(wordLouds.labels))

	// 2. Build reading trie sorted by min subtree cost (DFS predictiveSearch returns high-freq words first)
	readingRoot := newTrieNode()
	for reading, entries := range byReading {
		bestCost := math.MaxInt
		for _, e := range entries {
			if int(e.cost) < bestCost {
				bestCost = int(e.cost)
			}
		}
		readingRoot.insert(reading, bestCost)
	}
	readingRoot.sortChildrenByCost()

	readingLouds, tokensByTermID, err := buildReadingLouds(readingRoot, byReading)
	if err != nil {
		return err
	}
	fmt.Printf("Reading trie: leaves=%d, labels=%d\n", len(readingLouds.termIDs), len(readingLouds.labels))

	// 3. Build TokenArray
	tokenCount := 0
	for _, list := range tokensByTermID {
		tokenCount += len(list)
	}
	wordCosts := make([]int16, tokenCount)
	nodeIDs := make([]int32, tokenCount)
	var tokenBitVector bitSet
	bitPos := 0
	tokIdx := 0
	for _, list := range tokensByTermID {
		// 0 marks start of termId group
		bitPos++
		for _, we := range list {
			tokenBitVector.set(bitPos)
			bitPos++
			wordCosts[tokIdx] = we.cost
			if we.surface == we.reading {
				nodeIDs[tokIdx] = -1
			} else {
				pos, ok := surfaceToNodePos[we.surface]
				if !ok || pos <= 0 {
					return fmt.Errorf("missing word trie node for surface %q", we.surface)
				}
				nodeIDs[tokIdx] = pos
			}
			tokIdx++
		}
	}
	// Trailing 0 sentinel + 1 sentinel bit (preserves trailing 0 on 64-bit word boundary).
	endZeroPos := bitPos
	tokenBitVector.set(endZeroPos + 1)

	// 4. Write output files
	readingZip := filepath.Join(outDir, "reading.dat.zip")
	wordDat := filepath.Join(outDir, "word.dat")
	tokenZip := filepath.Join(outDir, "token.dat.zip")

	if err := writeZippedJavaObjects(readingZip, "reading.dat", func(jw *javaObjectWriter) {
		jw.writeBitSet(&readingLouds.lbs)
		jw.writeBitSet(&readingLouds.isLeaf)
		jw.writeCharArray(readingLouds.labels)
		jw.writeIntArray(readingLouds.termIDs)
	}); err != nil {
		return fmt.Errorf("write %s: %w", readingZip, err)
	}

	if err := writeRawJavaObjects(wordDat, func(jw *javaObjectWriter) {
		jw.writeBitSet(&wordLouds.lbs)
		jw.writeBitSet(&wordLouds.isLeaf)
		jw.writeCharArray(wordLouds.labels)
	}); err != nil {
		return fmt.Errorf("write %s: %w", wordDat, err)
	}

	if err := writeZippedJavaObjects(tokenZip, "token.dat", func(jw *javaObjectWriter) {
		jw.writeShortArray(wordCosts)
		jw.writeIntArray(nodeIDs)
		jw.writeBitSet(&tokenBitVector)
	}); err != nil {
		return fmt.Errorf("write %s: %w", tokenZip, err)
	}

	for _, p := range []string{readingZip, wordDat, tokenZip} {
		fi, err := os.Stat(p)
		if err == nil {
			fmt.Printf("Written: %s (%d bytes)\n", p, fi.Size())
		}
	}
	return nil
}

func writeAuditTSV(path string, byReading map[string][]wordEntry) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	all := make([]wordEntry, 0, len(byReading))
	for _, list := range byReading {
		all = append(all, list...)
	}
	sort.Slice(all, func(i, j int) bool {
		if all[i].totalCount != all[j].totalCount {
			return all[i].totalCount > all[j].totalCount
		}
		if all[i].reading != all[j].reading {
			return all[i].reading < all[j].reading
		}
		return all[i].surface < all[j].surface
	})

	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := bufio.NewWriterSize(f, 1<<20)
	_, _ = fmt.Fprintln(w, "reading\tsurface\tcost\ttotal_count\tmid_exact_count")
	for _, e := range all {
		_, _ = fmt.Fprintf(w, "%s\t%s\t%d\t%d\t%d\n", e.reading, e.surface, e.cost, e.totalCount, e.midExactCnt)
	}
	return w.Flush()
}

func defaultStreamScript() string {
	candidates := []string{
		filepath.Join("scripts", "stream_parquet.py"),
		filepath.Join("..", "..", "scripts", "stream_parquet.py"),
	}
	for _, p := range candidates {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return filepath.Join("scripts", "stream_parquet.py")
}

func main() {
	wordlistPath := flag.String("wordlist", "", "Path to ESDB plain wordlist (e.g. en_US-large.txt)")
	hunspellDic := flag.String("hunspell-dic", "", "Path to ESDB Hunspell .dic file for NOSUGGEST exclusion")
	hunspellAff := flag.String("hunspell-aff", "", "Path to ESDB Hunspell .aff file for NOSUGGEST affix expansion")
	parquetArg := flag.String("parquet", "", "Comma-separated FineWeb Parquet file path(s)")
	streamScript := flag.String("stream-script", defaultStreamScript(), "Path to scripts/stream_parquet.py")
	pythonBin := flag.String("python", "python", "Python executable with pyarrow installed")
	outDir := flag.String("out-dir", "", "Output directory for reading.dat.zip, word.dat, token.dat.zip")
	outTSV := flag.String("out-tsv", "", "Optional path to write word frequency/cost audit TSV")
	workers := flag.Int("workers", runtime.NumCPU(), "Number of parallel worker goroutines")
	batchSize := flag.Int("batch-size", 8192, "Parquet batch size passed to stream_parquet.py")
	minCount := flag.Uint64("min-count", 0, "Minimum FineWeb count to keep a word (0 keeps all ESDB words)")
	flag.Parse()

	if *wordlistPath == "" || *parquetArg == "" || *outDir == "" {
		fmt.Fprintln(os.Stderr, "Usage: go run ./dict/english_dict -wordlist <en_US-large.txt> -hunspell-dic <en_US-large.dic> -hunspell-aff <en_US-large.aff> -parquet <shard.parquet> -out-dir <assets/english>")
		os.Exit(2)
	}

	t0 := time.Now()

	noSuggest, flaggedStems, err := loadNoSuggestSet(*hunspellDic, *hunspellAff)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error loading NOSUGGEST list: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("Loaded NOSUGGEST: %d flagged stems -> %d expanded forms (%.2fs)\n",
		flaggedStems, len(noSuggest), time.Since(t0).Seconds())

	cand, err := loadESDBWordlist(*wordlistPath, noSuggest)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error loading ESDB wordlist: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("Loaded ESDB candidates: %d surfaces (%d alpha readings, %d contraction readings, %d excluded by NOSUGGEST, %d filtered <=2-char)\n",
		len(cand.allSurfaces), len(cand.alphaByRead), len(cand.contrByRead), cand.excludedCount, cand.shortFiltered)

	idx := newVocabIndex(cand.allSurfaces)

	var parquetPaths []string
	for _, p := range strings.Split(*parquetArg, ",") {
		p = strings.TrimSpace(p)
		if p != "" {
			parquetPaths = append(parquetPaths, p)
		}
	}

	tCount := time.Now()
	counts, totalDocs, totalToks, err := countParquetFiles(
		*pythonBin, *streamScript, parquetPaths, *batchSize, *workers, idx,
	)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error counting FineWeb parquet: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("Counted %d docs, %d tokens across %d shard(s) in %.2fs (%d workers)\n",
		totalDocs, totalToks, len(parquetPaths), time.Since(tCount).Seconds(), *workers)

	byReading := buildWordEntries(cand, idx, &counts, *minCount)
	totalEntries := 0
	zeroCountEntries := 0
	for _, list := range byReading {
		for _, e := range list {
			totalEntries++
			if e.totalCount == 0 {
				zeroCountEntries++
			}
		}
	}
	fmt.Printf("Built %d unique readings, %d token entries (%d unseen in FineWeb)\n",
		len(byReading), totalEntries, zeroCountEntries)

	if *outTSV != "" {
		if err := writeAuditTSV(*outTSV, byReading); err != nil {
			fmt.Fprintf(os.Stderr, "error writing audit TSV: %v\n", err)
			os.Exit(1)
		}
		fmt.Printf("Written audit TSV: %s\n", *outTSV)
	}

	if err := buildAndWriteDictionary(byReading, *outDir); err != nil {
		fmt.Fprintf(os.Stderr, "error building Jasmine dictionary assets: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("Done in %.2fs\n", time.Since(t0).Seconds())
}
