// dict/mozc_dict converts Jasmine clean extension dictionaries (SudachiDict + NEologd)
// into Mozc OSS dictionary_oss format (dictionary_jasmine_{sudachi,neologd}.txt),
// replacing jasmine-mozc/tools/jasmine/import_clean_dict.py.
//
// Supported inputs:
//   - 5-column TSVs (-sudachi-tsv and -neologd-tsv, both required):
//     yomi \t surface \t lid \t rid \t cost
//   - clean_selected.tsv (-clean-selected, >=6 cols; standard 10 cols, first 6 used):
//     src \t yomi \t surface \t lid \t rid \t cost \t ...
//
// Output Mozc dictionary_oss format (5 cols, UTF-8 LF):
//
//	yomi \t lid \t rid \t cost \t surface
//
// Validation & deduplication:
//  1. When -src-id-def is provided, checks parity between source id.def and target
//     Mozc id.def, automatically remapping POS IDs by POS string if any ID shifts.
//     When omitted, assumes input IDs already match target Mozc id.def.
//  2. Validates POS IDs, cost range [0, 32767], and non-empty yomi/surface.
//  3. Deduplicates against Mozc base dictionary[0-9][0-9].txt and across
//     Sudachi -> NEologd on (yomi, lid, rid, surface).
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
)

type entryKey struct {
	yomi    string
	lid     int
	rid     int
	surface string
}

type convertStats struct {
	input             int
	dropEmpty         int
	remappedPOS       int
	dropDup           int
	written           int
	unknownSrc        int
	unknownSrcSamples []string
}

func (s convertStats) String() string {
	return fmt.Sprintf("input=%d written=%d drop_dup=%d drop_empty=%d remapped_pos=%d",
		s.input, s.written, s.dropDup, s.dropEmpty, s.remappedPOS)
}

func loadIDDef(path string) (map[int]string, map[string]int, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()

	idToPos := make(map[int]string, 4096)
	posToID := make(map[string]int, 4096)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimRight(sc.Text(), "\r\n")
		if line == "" {
			continue
		}
		sp := strings.IndexByte(line, ' ')
		if sp < 0 {
			return nil, nil, fmt.Errorf("%s:%d: invalid id.def line: %q", path, lineNo, line)
		}
		pid, err := strconv.Atoi(line[:sp])
		if err != nil {
			return nil, nil, fmt.Errorf("%s:%d: bad POS id %q: %w", path, lineNo, line[:sp], err)
		}
		pos := line[sp+1:]
		idToPos[pid] = pos
		posToID[pos] = pid
	}
	if err := sc.Err(); err != nil {
		return nil, nil, err
	}
	return idToPos, posToID, nil
}

func idMapsEqual(a, b map[int]string) bool {
	if len(a) != len(b) {
		return false
	}
	for k, va := range a {
		if vb, ok := b[k]; !ok || va != vb {
			return false
		}
	}
	return true
}

func loadExistingMozcEntries(dictDir string) (map[entryKey]struct{}, error) {
	pattern := filepath.Join(dictDir, "dictionary[0-9][0-9].txt")
	paths, err := filepath.Glob(pattern)
	if err != nil {
		return nil, err
	}
	sort.Strings(paths)
	if len(paths) == 0 {
		return nil, fmt.Errorf("no dictionary[0-9][0-9].txt found in %s", dictDir)
	}

	existing := make(map[entryKey]struct{}, 1500000)
	for _, p := range paths {
		f, err := os.Open(p)
		if err != nil {
			return nil, err
		}
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 256*1024), 16*1024*1024)
		for sc.Scan() {
			line := strings.TrimRight(sc.Text(), "\r\n")
			if line == "" {
				continue
			}
			parts := strings.Split(line, "\t")
			if len(parts) != 5 {
				continue
			}
			lid, err1 := strconv.Atoi(parts[1])
			rid, err2 := strconv.Atoi(parts[2])
			if err1 != nil || err2 != nil {
				f.Close()
				return nil, fmt.Errorf("%s: bad POS id in line %q", p, line)
			}
			existing[entryKey{
				yomi:    parts[0],
				lid:     lid,
				rid:     rid,
				surface: parts[4],
			}] = struct{}{}
		}
		scanErr := sc.Err()
		f.Close()
		if scanErr != nil {
			return nil, scanErr
		}
	}
	return existing, nil
}

func isKnownSrc(src string) bool {
	return strings.HasPrefix(src, "sudachi") || src == "neologd"
}

func matchSrcFilter(src, filter string) bool {
	switch filter {
	case "":
		return true
	case "sudachi":
		return strings.HasPrefix(src, "sudachi")
	default:
		return src == filter
	}
}

func addSampleUnique(samples []string, val string, maxSamples int) []string {
	if len(samples) >= maxSamples {
		return samples
	}
	for _, s := range samples {
		if s == val {
			return samples
		}
	}
	return append(samples, val)
}

func convertOne(
	inPath string,
	outPath string,
	srcFilter string,
	srcIDToPos map[int]string,
	dstPosToID map[string]int,
	seen map[entryKey]struct{},
) (convertStats, string, error) {
	var stats convertStats
	outDir := filepath.Dir(outPath)
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return stats, "", err
	}

	fin, err := os.Open(inPath)
	if err != nil {
		return stats, "", err
	}
	defer fin.Close()

	fout, err := os.CreateTemp(outDir, "."+filepath.Base(outPath)+".*.tmp")
	if err != nil {
		return stats, "", err
	}
	tmpPath := fout.Name()
	bw := bufio.NewWriterSize(fout, 1<<20)
	cleanup := func(retErr error) (convertStats, string, error) {
		fout.Close()
		os.Remove(tmpPath)
		return stats, "", retErr
	}

	sc := bufio.NewScanner(fin)
	sc.Buffer(make([]byte, 256*1024), 16*1024*1024)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimRight(sc.Text(), "\r\n")
		if line == "" {
			continue
		}
		parts := strings.Split(line, "\t")
		var yomi, surf, lidS, ridS, costS string
		if srcFilter != "" {
			if len(parts) < 6 {
				return cleanup(fmt.Errorf("%s:%d: expected >=6 cols with src filter %q, got %d", inPath, lineNo, srcFilter, len(parts)))
			}
			if !isKnownSrc(parts[0]) {
				stats.unknownSrc++
				stats.unknownSrcSamples = addSampleUnique(stats.unknownSrcSamples, parts[0], 5)
				continue
			}
			if !matchSrcFilter(parts[0], srcFilter) {
				continue
			}
			yomi, surf, lidS, ridS, costS = parts[1], parts[2], parts[3], parts[4], parts[5]
		} else {
			if len(parts) != 5 {
				return cleanup(fmt.Errorf("%s:%d: expected 5 cols, got %d", inPath, lineNo, len(parts)))
			}
			yomi, surf, lidS, ridS, costS = parts[0], parts[1], parts[2], parts[3], parts[4]
		}

		stats.input++
		if yomi == "" || surf == "" {
			stats.dropEmpty++
			continue
		}
		if strings.ContainsRune(yomi, '\r') || strings.ContainsRune(surf, '\r') {
			return cleanup(fmt.Errorf("%s:%d: embedded CR in yomi/surface", inPath, lineNo))
		}

		lidSrc, err := strconv.Atoi(lidS)
		if err != nil {
			return cleanup(fmt.Errorf("%s:%d: bad lid %q: %w", inPath, lineNo, lidS, err))
		}
		ridSrc, err := strconv.Atoi(ridS)
		if err != nil {
			return cleanup(fmt.Errorf("%s:%d: bad rid %q: %w", inPath, lineNo, ridS, err))
		}
		cost, err := strconv.Atoi(costS)
		if err != nil || cost < 0 || cost > 32767 {
			return cleanup(fmt.Errorf("%s:%d: cost out of range [0, 32767]: %q", inPath, lineNo, costS))
		}

		posL, okL := srcIDToPos[lidSrc]
		posR, okR := srcIDToPos[ridSrc]
		if !okL || !okR {
			return cleanup(fmt.Errorf("%s:%d: unknown source POS id (%d, %d)", inPath, lineNo, lidSrc, ridSrc))
		}
		lid, okL := dstPosToID[posL]
		rid, okR := dstPosToID[posR]
		if !okL || !okR {
			return cleanup(fmt.Errorf("%s:%d: POS not in target Mozc id.def: (%q, %q)", inPath, lineNo, posL, posR))
		}
		if lid != lidSrc || rid != ridSrc {
			stats.remappedPOS++
		}

		key := entryKey{yomi: yomi, lid: lid, rid: rid, surface: surf}
		if _, exists := seen[key]; exists {
			stats.dropDup++
			continue
		}
		seen[key] = struct{}{}

		if _, err := fmt.Fprintf(bw, "%s\t%d\t%d\t%d\t%s\n", yomi, lid, rid, cost, surf); err != nil {
			return cleanup(err)
		}
		stats.written++
	}
	if err := sc.Err(); err != nil {
		return cleanup(err)
	}
	if err := bw.Flush(); err != nil {
		return cleanup(err)
	}
	if err := fout.Chmod(0o644); err != nil {
		return cleanup(err)
	}
	if err := fout.Close(); err != nil {
		os.Remove(tmpPath)
		return stats, "", err
	}
	return stats, tmpPath, nil
}

type stagedFile struct {
	tmpPath   string
	finalPath string
}

type runConfig struct {
	mozcDictDir   string
	outDir        string
	srcIDDef      string
	sudachiTSV    string
	neologdTSV    string
	cleanSelected string
}

func run(cfg runConfig) error {
	if cfg.mozcDictDir == "" {
		return fmt.Errorf("-mozc-dict-dir is required")
	}
	if cfg.cleanSelected != "" {
		if cfg.sudachiTSV != "" || cfg.neologdTSV != "" {
			return fmt.Errorf("-clean-selected cannot be combined with -sudachi-tsv or -neologd-tsv")
		}
	} else {
		if cfg.sudachiTSV == "" || cfg.neologdTSV == "" {
			return fmt.Errorf("specify either -clean-selected or both -sudachi-tsv and -neologd-tsv")
		}
	}
	outDir := cfg.outDir
	if outDir == "" {
		outDir = cfg.mozcDictDir
	}

	mozcIDDef := filepath.Join(cfg.mozcDictDir, "id.def")
	dstIDToPos, dstPosToID, err := loadIDDef(mozcIDDef)
	if err != nil {
		return fmt.Errorf("load target Mozc id.def: %w", err)
	}

	var srcIDToPos map[int]string
	if cfg.srcIDDef == "" {
		srcIDToPos = dstIDToPos
		fmt.Printf("id.def check: -src-id-def omitted (assuming input IDs match target Mozc id.def; entries=%d, cross-file check/remap skipped)\n",
			len(dstIDToPos))
	} else {
		srcIDToPos, _, err = loadIDDef(cfg.srcIDDef)
		if err != nil {
			return fmt.Errorf("load source id.def: %w", err)
		}
		fmt.Printf("id.def check: src=%d mozc=%d exact_match=%v\n",
			len(srcIDToPos), len(dstIDToPos), idMapsEqual(srcIDToPos, dstIDToPos))
	}

	seen, err := loadExistingMozcEntries(cfg.mozcDictDir)
	if err != nil {
		return fmt.Errorf("load existing Mozc dictionary entries: %w", err)
	}
	fmt.Printf("Loaded existing Mozc OSS dictionary entries: %d\n", len(seen))

	var staged []stagedFile
	defer func() {
		for _, s := range staged {
			if s.tmpPath != "" {
				os.Remove(s.tmpPath)
			}
		}
	}()

	sudachiOut := filepath.Join(outDir, "dictionary_jasmine_sudachi.txt")
	neologdOut := filepath.Join(outDir, "dictionary_jasmine_neologd.txt")

	var stSudachi, stNeologd convertStats
	if cfg.cleanSelected != "" {
		var tmpSudachi, tmpNeologd string
		stSudachi, tmpSudachi, err = convertOne(
			cfg.cleanSelected,
			sudachiOut,
			"sudachi",
			srcIDToPos,
			dstPosToID,
			seen,
		)
		if err != nil {
			return err
		}
		staged = append(staged, stagedFile{tmpPath: tmpSudachi, finalPath: sudachiOut})

		stNeologd, tmpNeologd, err = convertOne(
			cfg.cleanSelected,
			neologdOut,
			"neologd",
			srcIDToPos,
			dstPosToID,
			seen,
		)
		if err != nil {
			return err
		}
		staged = append(staged, stagedFile{tmpPath: tmpNeologd, finalPath: neologdOut})

		if stSudachi.unknownSrc > 0 {
			fmt.Fprintf(os.Stderr, "warning: %s contains %d rows with unknown src (expected sudachi* or neologd); examples=%q\n",
				cfg.cleanSelected, stSudachi.unknownSrc, stSudachi.unknownSrcSamples)
		}
	} else {
		var tmpSudachi, tmpNeologd string
		stSudachi, tmpSudachi, err = convertOne(
			cfg.sudachiTSV,
			sudachiOut,
			"",
			srcIDToPos,
			dstPosToID,
			seen,
		)
		if err != nil {
			return err
		}
		staged = append(staged, stagedFile{tmpPath: tmpSudachi, finalPath: sudachiOut})

		stNeologd, tmpNeologd, err = convertOne(
			cfg.neologdTSV,
			neologdOut,
			"",
			srcIDToPos,
			dstPosToID,
			seen,
		)
		if err != nil {
			return err
		}
		staged = append(staged, stagedFile{tmpPath: tmpNeologd, finalPath: neologdOut})
	}

	for i := range staged {
		if err := os.Rename(staged[i].tmpPath, staged[i].finalPath); err != nil {
			return fmt.Errorf("replace %s: %w", staged[i].finalPath, err)
		}
		staged[i].tmpPath = ""
	}

	fmt.Printf("Sudachi: %s\n", stSudachi)
	fmt.Printf("NEologd: %s\n", stNeologd)
	fmt.Printf("Total added: %d\n", stSudachi.written+stNeologd.written)
	return nil
}

func main() {
	var cfg runConfig
	flag.StringVar(&cfg.mozcDictDir, "mozc-dict-dir", "", "Target Mozc dictionary_oss directory containing id.def and dictionary[0-9][0-9].txt (required)")
	flag.StringVar(&cfg.outDir, "out-dir", "", "Output directory for dictionary_jasmine_*.txt (defaults to -mozc-dict-dir)")
	flag.StringVar(&cfg.srcIDDef, "src-id-def", "", "Source id.def path (optional; when omitted, assumes input IDs match <mozc-dict-dir>/id.def with no cross-file check/remap)")
	flag.StringVar(&cfg.sudachiTSV, "sudachi-tsv", "", "Path to 5-col clean_sudachi.tsv (must be paired with -neologd-tsv)")
	flag.StringVar(&cfg.neologdTSV, "neologd-tsv", "", "Path to 5-col clean_neologd.tsv (must be paired with -sudachi-tsv)")
	flag.StringVar(&cfg.cleanSelected, "clean-selected", "", "Path to clean_selected.tsv (>=6 cols, standard 10 cols; generates both sudachi and neologd)")
	flag.Parse()

	if err := run(cfg); err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}
