package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeTestFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", path, err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func TestRunFiveColumnDedupAndRemap(t *testing.T) {
	tmp := t.TempDir()
	mozcDir := filepath.Join(tmp, "dictionary_oss")
	outDir := filepath.Join(tmp, "out")

	// Target Mozc id.def has shifted POS ID for 名詞,固有名詞,一般,*,*,*,* (20 -> 200).
	writeTestFile(t, filepath.Join(mozcDir, "id.def"),
		"10 名詞,一般,*,*,*,*,*\n200 名詞,固有名詞,一般,*,*,*,*\n")
	writeTestFile(t, filepath.Join(mozcDir, "dictionary00.txt"),
		"ねこ\t10\t10\t5000\t猫\n")
	// Existing dictionary_jasmine_*.txt in the same directory must NOT be loaded as base Mozc entries.
	writeTestFile(t, filepath.Join(mozcDir, "dictionary_jasmine_sudachi.txt"),
		"じゃすみん\t200\t200\t6000\tJasmine\n")

	srcIDDef := filepath.Join(tmp, "src_id.def")
	writeTestFile(t, srcIDDef,
		"10 名詞,一般,*,*,*,*,*\n20 名詞,固有名詞,一般,*,*,*,*\n")

	sudachiTSV := filepath.Join(tmp, "clean_sudachi.tsv")
	writeTestFile(t, sudachiTSV, strings.Join([]string{
		"ねこ\t猫\t10\t10\t4000",          // duplicate of dictionary00.txt -> dropped
		"じゃすみん\tJasmine\t20\t20\t6000", // remapped 20->200, NOT dropped by old dictionary_jasmine_sudachi.txt
		"\t空読み\t10\t10\t1000",          // empty yomi -> dropped
		"あい\t愛\t10\t10\t5500",          // kept
	}, "\n")+"\n")

	neologdTSV := filepath.Join(tmp, "clean_neologd.tsv")
	writeTestFile(t, neologdTSV, strings.Join([]string{
		"じゃすみん\tJasmine\t20\t20\t7000", // duplicate of Sudachi output -> dropped
		"ねおろぐど\tNEologd\t20\t20\t6500", // kept and remapped 20->200
	}, "\n")+"\n")

	err := run(runConfig{
		mozcDictDir: mozcDir,
		outDir:      outDir,
		srcIDDef:    srcIDDef,
		sudachiTSV:  sudachiTSV,
		neologdTSV:  neologdTSV,
	})
	if err != nil {
		t.Fatalf("run failed: %v", err)
	}

	gotSudachi, err := os.ReadFile(filepath.Join(outDir, "dictionary_jasmine_sudachi.txt"))
	if err != nil {
		t.Fatalf("read sudachi output: %v", err)
	}
	wantSudachi := "じゃすみん\t200\t200\t6000\tJasmine\nあい\t10\t10\t5500\t愛\n"
	if string(gotSudachi) != wantSudachi {
		t.Fatalf("sudachi output mismatch:\ngot:\n%q\nwant:\n%q", string(gotSudachi), wantSudachi)
	}

	gotNeologd, err := os.ReadFile(filepath.Join(outDir, "dictionary_jasmine_neologd.txt"))
	if err != nil {
		t.Fatalf("read neologd output: %v", err)
	}
	wantNeologd := "ねおろぐど\t200\t200\t6500\tNEologd\n"
	if string(gotNeologd) != wantNeologd {
		t.Fatalf("neologd output mismatch:\ngot:\n%q\nwant:\n%q", string(gotNeologd), wantNeologd)
	}
}

func TestRunCleanSelectedMode(t *testing.T) {
	tmp := t.TempDir()
	mozcDir := filepath.Join(tmp, "dictionary_oss")
	outDir := filepath.Join(tmp, "out")

	writeTestFile(t, filepath.Join(mozcDir, "id.def"),
		"10 名詞,一般,*,*,*,*,*\n")
	writeTestFile(t, filepath.Join(mozcDir, "dictionary00.txt"),
		"いぬ\t10\t10\t5000\t犬\n")

	cleanSelected := filepath.Join(tmp, "clean_selected.tsv")
	writeTestFile(t, cleanSelected, strings.Join([]string{
		"sudachi_core\tいぬ\t犬\t10\t10\t4500\t0\t0\t0\t0",
		"sudachi_full\tとり\t鳥\t10\t10\t5100\t0\t0\t0\t0",
		"neologd\tとり\t鳥\t10\t10\t5200\t0\t0\t0\t0",
		"neologd\tさかな\t魚\t10\t10\t5300\t0\t0\t0\t0",
	}, "\n")+"\n")

	err := run(runConfig{
		mozcDictDir:   mozcDir,
		outDir:        outDir,
		cleanSelected: cleanSelected,
	})
	if err != nil {
		t.Fatalf("run failed: %v", err)
	}

	gotSudachi, err := os.ReadFile(filepath.Join(outDir, "dictionary_jasmine_sudachi.txt"))
	if err != nil {
		t.Fatalf("read sudachi output: %v", err)
	}
	wantSudachi := "とり\t10\t10\t5100\t鳥\n"
	if string(gotSudachi) != wantSudachi {
		t.Fatalf("sudachi output mismatch: got %q want %q", string(gotSudachi), wantSudachi)
	}

	gotNeologd, err := os.ReadFile(filepath.Join(outDir, "dictionary_jasmine_neologd.txt"))
	if err != nil {
		t.Fatalf("read neologd output: %v", err)
	}
	wantNeologd := "さかな\t10\t10\t5300\t魚\n"
	if string(gotNeologd) != wantNeologd {
		t.Fatalf("neologd output mismatch: got %q want %q", string(gotNeologd), wantNeologd)
	}
}

func assertNoTempFiles(t *testing.T, dir string) {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return
		}
		t.Fatalf("readdir %s: %v", dir, err)
	}
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".tmp") {
			t.Fatalf("unexpected leftover temp file in %s: %s", dir, e.Name())
		}
	}
}

func TestRunRejectsInvalidCostAndUnknownPOS(t *testing.T) {
	tmp := t.TempDir()
	mozcDir := filepath.Join(tmp, "dictionary_oss")
	writeTestFile(t, filepath.Join(mozcDir, "id.def"), "10 名詞,一般,*,*,*,*,*\n")
	writeTestFile(t, filepath.Join(mozcDir, "dictionary00.txt"), "いぬ\t10\t10\t5000\t犬\n")

	validNeologd := filepath.Join(tmp, "valid_neologd.tsv")
	writeTestFile(t, validNeologd, "さかな\t魚\t10\t10\t5000\n")

	out1 := filepath.Join(tmp, "out1")
	origSudachi := "きぞん\t10\t10\t5000\t既存\n"
	origNeologd := "きぞんねお\t10\t10\t5000\t既存ネオ\n"
	writeTestFile(t, filepath.Join(out1, "dictionary_jasmine_sudachi.txt"), origSudachi)
	writeTestFile(t, filepath.Join(out1, "dictionary_jasmine_neologd.txt"), origNeologd)

	badCost := filepath.Join(tmp, "bad_cost.tsv")
	writeTestFile(t, badCost, "ねこ\t猫\t10\t10\t40000\n")
	if err := run(runConfig{mozcDictDir: mozcDir, outDir: out1, sudachiTSV: badCost, neologdTSV: validNeologd}); err == nil {
		t.Fatalf("expected error for out-of-range cost")
	}
	gotSudachi, err := os.ReadFile(filepath.Join(out1, "dictionary_jasmine_sudachi.txt"))
	if err != nil || string(gotSudachi) != origSudachi {
		t.Fatalf("existing sudachi file was not preserved: err=%v got=%q", err, string(gotSudachi))
	}
	gotNeologd, err := os.ReadFile(filepath.Join(out1, "dictionary_jasmine_neologd.txt"))
	if err != nil || string(gotNeologd) != origNeologd {
		t.Fatalf("existing neologd file was not preserved: err=%v got=%q", err, string(gotNeologd))
	}
	assertNoTempFiles(t, out1)

	out2 := filepath.Join(tmp, "out2")
	badPOS := filepath.Join(tmp, "bad_pos.tsv")
	writeTestFile(t, badPOS, "ねこ\t猫\t999\t999\t5000\n")
	if err := run(runConfig{mozcDictDir: mozcDir, outDir: out2, sudachiTSV: badPOS, neologdTSV: validNeologd}); err == nil {
		t.Fatalf("expected error for unknown POS id")
	}
	if _, err := os.Stat(filepath.Join(out2, "dictionary_jasmine_sudachi.txt")); !os.IsNotExist(err) {
		t.Fatalf("expected no sudachi output file on failure, got err=%v", err)
	}
	assertNoTempFiles(t, out2)

	out3 := filepath.Join(tmp, "out3")
	embeddedCR := filepath.Join(tmp, "embedded_cr.tsv")
	writeTestFile(t, embeddedCR, "ね\rこ\t猫\t10\t10\t5000\n")
	if err := run(runConfig{mozcDictDir: mozcDir, outDir: out3, sudachiTSV: embeddedCR, neologdTSV: validNeologd}); err == nil {
		t.Fatalf("expected error for embedded CR")
	}
	assertNoTempFiles(t, out3)
}

func TestRunPreservesExistingOutputsWhenSecondFileFails(t *testing.T) {
	tmp := t.TempDir()
	mozcDir := filepath.Join(tmp, "dictionary_oss")
	writeTestFile(t, filepath.Join(mozcDir, "id.def"), "10 名詞,一般,*,*,*,*,*\n")
	writeTestFile(t, filepath.Join(mozcDir, "dictionary00.txt"), "いぬ\t10\t10\t5000\t犬\n")

	origSudachi := "きぞんすだち\t10\t10\t5000\t既存Sudachi\n"
	origNeologd := "きぞんねおろぐど\t10\t10\t5000\t既存NEologd\n"
	sudachiOut := filepath.Join(mozcDir, "dictionary_jasmine_sudachi.txt")
	neologdOut := filepath.Join(mozcDir, "dictionary_jasmine_neologd.txt")
	writeTestFile(t, sudachiOut, origSudachi)
	writeTestFile(t, neologdOut, origNeologd)

	// Default outDir (= mozcDictDir): Sudachi succeeds, NEologd fails with invalid cost.
	cleanSelected := filepath.Join(tmp, "clean_selected_bad_neologd.tsv")
	writeTestFile(t, cleanSelected, strings.Join([]string{
		"sudachi_core\tとり\t鳥\t10\t10\t5100\t0\t0\t0\t0",
		"neologd\tさかな\t魚\t10\t10\t99999\t0\t0\t0\t0",
	}, "\n")+"\n")

	if err := run(runConfig{mozcDictDir: mozcDir, cleanSelected: cleanSelected}); err == nil {
		t.Fatalf("expected error when NEologd row has invalid cost")
	}

	gotSudachi, err := os.ReadFile(sudachiOut)
	if err != nil || string(gotSudachi) != origSudachi {
		t.Fatalf("existing sudachi output modified/removed: err=%v got=%q want=%q", err, string(gotSudachi), origSudachi)
	}
	gotNeologd, err := os.ReadFile(neologdOut)
	if err != nil || string(gotNeologd) != origNeologd {
		t.Fatalf("existing neologd output modified/removed: err=%v got=%q want=%q", err, string(gotNeologd), origNeologd)
	}
	assertNoTempFiles(t, mozcDir)

	// Same check in 5-column mode: Sudachi valid, NEologd invalid.
	validSudachi := filepath.Join(tmp, "valid_sudachi.tsv")
	badNeologd := filepath.Join(tmp, "bad_neologd.tsv")
	writeTestFile(t, validSudachi, "とり\t鳥\t10\t10\t5100\n")
	writeTestFile(t, badNeologd, "さかな\t魚\t10\t10\t99999\n")

	if err := run(runConfig{mozcDictDir: mozcDir, sudachiTSV: validSudachi, neologdTSV: badNeologd}); err == nil {
		t.Fatalf("expected error in 5-col mode when NEologd fails")
	}
	gotSudachi, err = os.ReadFile(sudachiOut)
	if err != nil || string(gotSudachi) != origSudachi {
		t.Fatalf("5-col mode: existing sudachi output modified/removed: err=%v got=%q", err, string(gotSudachi))
	}
	gotNeologd, err = os.ReadFile(neologdOut)
	if err != nil || string(gotNeologd) != origNeologd {
		t.Fatalf("5-col mode: existing neologd output modified/removed: err=%v got=%q", err, string(gotNeologd))
	}
	assertNoTempFiles(t, mozcDir)
}

func TestRunFiveColumnRequiresBothInputs(t *testing.T) {
	tmp := t.TempDir()
	mozcDir := filepath.Join(tmp, "dictionary_oss")
	writeTestFile(t, filepath.Join(mozcDir, "id.def"), "10 名詞,一般,*,*,*,*,*\n")
	writeTestFile(t, filepath.Join(mozcDir, "dictionary00.txt"), "いぬ\t10\t10\t5000\t犬\n")

	tsv := filepath.Join(tmp, "input.tsv")
	writeTestFile(t, tsv, "とり\t鳥\t10\t10\t5100\n")

	if err := run(runConfig{mozcDictDir: mozcDir, sudachiTSV: tsv}); err == nil {
		t.Fatalf("expected error when only -sudachi-tsv is provided")
	}
	if err := run(runConfig{mozcDictDir: mozcDir, neologdTSV: tsv}); err == nil {
		t.Fatalf("expected error when only -neologd-tsv is provided")
	}
}

func TestConvertOneCountsUnknownSrcAndAcceptsSixCols(t *testing.T) {
	tmp := t.TempDir()
	inPath := filepath.Join(tmp, "clean_selected_6col.tsv")
	writeTestFile(t, inPath, strings.Join([]string{
		"sudachi_core\tとり\t鳥\t10\t10\t5100",
		"neologd\tさかな\t魚\t10\t10\t5300",
		"wikipedia\tうぃき\tWiki\t10\t10\t5500",
		"custom_src\tかすたむ\tCustom\t10\t10\t5600",
	}, "\n")+"\n")

	idToPos := map[int]string{10: "名詞,一般,*,*,*,*,*"}
	posToID := map[string]int{"名詞,一般,*,*,*,*,*": 10}
	seen := map[entryKey]struct{}{}

	st, tmpPath, err := convertOne(inPath, filepath.Join(tmp, "out", "dictionary_jasmine_sudachi.txt"), "sudachi", idToPos, posToID, seen)
	if err != nil {
		t.Fatalf("convertOne failed: %v", err)
	}
	defer os.Remove(tmpPath)

	if st.written != 1 {
		t.Fatalf("expected 1 written sudachi row, got %d", st.written)
	}
	if st.unknownSrc != 2 {
		t.Fatalf("expected 2 unknownSrc rows, got %d", st.unknownSrc)
	}
	if len(st.unknownSrcSamples) != 2 || st.unknownSrcSamples[0] != "wikipedia" || st.unknownSrcSamples[1] != "custom_src" {
		t.Fatalf("unexpected unknownSrcSamples: %v", st.unknownSrcSamples)
	}
}
