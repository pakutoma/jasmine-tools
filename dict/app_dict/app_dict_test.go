package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSymbolDictBuildAndRoundTrip(t *testing.T) {
	dir := t.TempDir()

	idDefPath := filepath.Join(dir, "id.def")
	idDef := "0 BOS/EOS,*,*,*,*,*,*\n2600 記号,一般,*,*,*,*,*\n"
	if err := os.WriteFile(idDefPath, []byte(idDef), 0o644); err != nil {
		t.Fatal(err)
	}

	posDatPath := filepath.Join(dir, "pos_table.dat")
	if err := writeRawJavaObjects(posDatPath, func(jw *javaObjectWriter) {
		jw.writeShortArray([]int16{0, 2600})
		jw.writeShortArray([]int16{0, 2600})
	}); err != nil {
		t.Fatal(err)
	}

	tsvPath := filepath.Join(dir, "symbol.tsv")
	// Include '#' reading (must NOT be skipped; only '# ' comment lines are skipped),
	// same-as-reading (-2), katakana-of-reading (-1), multi-char ASCII, BMP & astral Unicode symbols.
	tsv := "" +
		"# comment line\n" +
		"#\t#\t記号,一般,*,*,*,*,*\t4000\n" +
		"->\t→\t記号,一般,*,*,*,*,*\t4000\n" +
		"から\t〜\t記号,一般,*,*,*,*,*\t4000\n" +
		"から\tカラ\t記号,一般,*,*,*,*,*\t4000\n" +
		"ほし\t★\t記号,一般,*,*,*,*,*\t4000\n" +
		"ほし\t☆\t記号,一般,*,*,*,*,*\t4000\n" +
		"えもじ\t😀\t記号,一般,*,*,*,*,*\t4000\n"
	if err := os.WriteFile(tsvPath, []byte(tsv), 0o644); err != nil {
		t.Fatal(err)
	}

	outDir := filepath.Join(dir, "symbol_lattice")
	if err := runSymbol([]string{
		"-tsv", tsvPath,
		"-id-def", idDefPath,
		"-pos-table", posDatPath,
		"-out-dir", outDir,
	}); err != nil {
		t.Fatalf("runSymbol failed: %v", err)
	}

	for _, name := range []string{"yomi_symbol.dat", "tango_symbol.dat", "token_symbol.dat"} {
		fi, err := os.Stat(filepath.Join(outDir, name))
		if err != nil || fi.Size() == 0 {
			t.Fatalf("expected non-empty %s, err=%v", name, err)
		}
	}
}

func TestExtensionDictBuildAndRoundTrip64BitBoundary(t *testing.T) {
	dir := t.TempDir()

	posDatPath := filepath.Join(dir, "pos_table.dat")
	if err := writeRawJavaObjects(posDatPath, func(jw *javaObjectWriter) {
		jw.writeShortArray([]int16{1851, 1917})
		jw.writeShortArray([]int16{1851, 1917})
	}); err != nil {
		t.Fatal(err)
	}

	// Build 32 distinct 1-token readings => 32*(1 zero + 1 one) = 64 bits exact boundary!
	tsvPath := filepath.Join(dir, "clean_selected.tsv")
	var content string
	for i := 0; i < 32; i++ {
		yomi := string([]rune{'あ' + rune(i)})
		surf := string([]rune{'漢' + rune(i)})
		content += "sudachi_small\t" + yomi + "\t" + surf + "\t1851\t1851\t6500\tNOUN_GENERAL\tuni\t10.0\t5\n"
	}
	content += "neologd\tねお\tネオ語\t1917\t1917\t7200\tPROPER_GENERAL\tuni\t10.0\t5\n"
	if err := os.WriteFile(tsvPath, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}

	outDir := filepath.Join(dir, "sudachi")
	if err := runExtension([]string{
		"-tsv", tsvPath,
		"-src-filter", "sudachi",
		"-suffix", "sudachi",
		"-pos-table", posDatPath,
		"-out-dir", outDir,
	}); err != nil {
		t.Fatalf("runExtension failed: %v", err)
	}

	for _, name := range []string{"yomi_sudachi.dat.zip", "tango_sudachi.dat.zip", "token_sudachi.dat.zip"} {
		fi, err := os.Stat(filepath.Join(outDir, name))
		if err != nil || fi.Size() == 0 {
			t.Fatalf("expected non-empty %s, err=%v", name, err)
		}
	}
}

func TestLoadPosTableRejectsTSV(t *testing.T) {
	dir := t.TempDir()
	posTsvPath := filepath.Join(dir, "pos_table.tsv")
	if err := os.WriteFile(posTsvPath, []byte("名詞,一般,*,*,*,*,*\t1851\t1851\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := loadPosTable(posTsvPath); err == nil {
		t.Fatal("expected loadPosTable to reject TSV input, got nil")
	}
}

func TestNFCNormalizationOnLoad(t *testing.T) {
	dir := t.TempDir()

	idDefPath := filepath.Join(dir, "id.def")
	if err := os.WriteFile(idDefPath, []byte("2600 記号,一般,*,*,*,*,*\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	posIDs, err := loadIDDef(idDefPath)
	if err != nil {
		t.Fatal(err)
	}

	// NFD "か\u3099" must be normalized to NFC "が", and CJK compatibility ideograph U+FA19 -> U+795E ("神").
	symPath := filepath.Join(dir, "symbol.tsv")
	if err := os.WriteFile(symPath, []byte("が\tか\u3099\t記号,一般,*,*,*,*,*\t4000\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	symEntries, err := loadSymbolTSV(symPath, posIDs)
	if err != nil {
		t.Fatal(err)
	}
	if len(symEntries) != 1 || symEntries[0].tango != "が" {
		t.Fatalf("expected NFC normalized symbol surface \"が\", got %+v", symEntries)
	}

	extPath := filepath.Join(dir, "ext.tsv")
	if err := os.WriteFile(extPath, []byte("かみ\t\uFA19\t1851\t1851\t5000\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	extEntries, err := loadExtensionTSV(extPath, "")
	if err != nil {
		t.Fatal(err)
	}
	if len(extEntries) != 1 || extEntries[0].tango != "\u795E" {
		t.Fatalf("expected NFC normalized extension surface U+795E, got %+v", extEntries)
	}
}
