package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestNumberWordsFromParityAndStopWords(t *testing.T) {
	got := numberWordsFrom([]rune("にせんじゅうご"), 0)
	want := []numberWord{
		{end: 1, surface: "2", pos: numberPosArabic, cost: 2000},
		{end: 1, surface: "二", pos: numberPosKanji, cost: 2000},
		{end: 3, surface: "2000", pos: numberPosArabic, cost: 5000},
		{end: 3, surface: "二千", pos: numberPosKanji, cost: 5000},
		{end: 6, surface: "2010", pos: numberPosArabic, cost: 5000},
		{end: 6, surface: "二千十", pos: numberPosKanji, cost: 5000},
		{end: 7, surface: "2015", pos: numberPosArabic, cost: 5000},
		{end: 7, surface: "二千十五", pos: numberPosKanji, cost: 5000},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("にせんじゅうご mismatch:\n got=%+v\nwant=%+v", got, want)
	}

	// All 27 STOP words must yield empty at start.
	for _, sw := range numberStopWords {
		if ws := numberWordsFrom([]rune(sw), 0); len(ws) != 0 {
			t.Fatalf("expected empty for stop word %q, got %+v", sw, ws)
		}
	}

	// Mid-span stop word boundaries and にちょう / にちょうめ / じゅうにちょう exceptions.
	if ws := numberWordsFrom([]rune("じゅうにち"), 0); len(ws) != 2 || ws[0].end != 3 || ws[0].surface != "10" {
		t.Fatalf("じゅうにち mismatch: %+v", ws)
	}
	if ws := numberWordsFrom([]rune("にせんち"), 0); len(ws) != 2 || ws[0].end != 1 || ws[0].surface != "2" {
		t.Fatalf("にせんち mismatch: %+v", ws)
	}
	if ws := numberWordsFrom([]rune("にちょう"), 0); len(ws) != 2 || ws[0].end != 4 || ws[0].surface != "2兆" {
		t.Fatalf("にちょう mismatch: %+v", ws)
	}
	if ws := numberWordsFrom([]rune("にちょうめ"), 0); len(ws) != 2 || ws[0].end != 1 || ws[0].surface != "2" {
		t.Fatalf("にちょうめ mismatch: %+v", ws)
	}
	if ws := numberWordsFrom([]rune("じゅうにちょう"), 0); len(ws) != 4 || ws[2].surface != "12兆" {
		t.Fatalf("じゅうにちょう mismatch: %+v", ws)
	}
	// Longest-match priority within a single place (よん does not emit よ, しち does not emit し).
	if ws := numberWordsFrom([]rune("よん"), 0); len(ws) != 2 || ws[0].end != 2 {
		t.Fatalf("よん mismatch: %+v", ws)
	}
	if ws := numberWordsFrom([]rune("しちょう"), 0); len(ws) != 2 || ws[0].end != 2 || ws[0].surface != "7" {
		t.Fatalf("しちょう mismatch: %+v", ws)
	}
}

func makeMiniConnMatrix(dir string, size int) (string, *matrix, error) {
	m := make([]int32, size*size)
	for r := 0; r < size; r++ {
		for l := 0; l < size; l++ {
			m[r*size+l] = 100
		}
	}
	binPath := filepath.Join(dir, "connection.bin")
	buf := make([]byte, len(m)*4)
	for i, v := range m {
		binary.LittleEndian.PutUint32(buf[4*i:], uint32(v))
	}
	if err := os.WriteFile(binPath, buf, 0o644); err != nil {
		return "", nil, err
	}
	if err := os.WriteFile(filepath.Join(dir, "connection.json"), []byte(`{"size": 3000}`), 0o644); err != nil {
		return "", nil, err
	}
	return binPath, &matrix{size: size, m: m}, nil
}

func TestDumpLatticeAndDumpSamplesEndToEnd(t *testing.T) {
	dir := t.TempDir()
	_, conn, err := makeMiniConnMatrix(dir, 3000)
	if err != nil {
		t.Fatal(err)
	}

	sysPath := filepath.Join(dir, "mozc_system.tsv")
	sysTSV := strings.Join([]string{
		"きょう\t今日\t1\t1\t3000",
		"きょう\t京\t1\t1\t4500",
		"は\tは\t2\t2\t1500",
		"いい\tいい\t3\t3\t2500",
		"いい\t良い\t3\t3\t3200",
		"てんき\t天気\t1\t1\t2800",
		"てんき\t転機\t1\t1\t4200",
		"です\tです\t4\t4\t1800",
	}, "\n") + "\n"
	if err := os.WriteFile(sysPath, []byte(sysTSV), 0o644); err != nil {
		t.Fatal(err)
	}

	extPath := filepath.Join(dir, "clean_selected.tsv")
	extTSV := "sudachi_small\tじゃすみん\tジャスミン\t1\t1\t5000\tNOUN_GENERAL\tuni\t10.0\t5\n"
	if err := os.WriteFile(extPath, []byte(extTSV), 0o644); err != nil {
		t.Fatal(err)
	}

	idDefPath := filepath.Join(dir, "id.def")
	if err := os.WriteFile(idDefPath, []byte("2600 記号,一般,*,*,*,*,*\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	symPath := filepath.Join(dir, "symbol.tsv")
	if err := os.WriteFile(symPath, []byte("# comment\n->\t→\t記号,一般,*,*,*,*,*\t4000\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	lb, err := loadLatticeBuilder(sysPath, extPath, symPath, idDefPath)
	if err != nil {
		t.Fatal(err)
	}

	// 1. dump-lattice -> loadBenchItemsRaw -> d0() (verifies AJIMEE context_text field)
	itemsJSON := filepath.Join(dir, "ajimee.json")
	if err := os.WriteFile(itemsJSON, []byte(`[{"index":1,"context_text":"前の文脈","input":"キョウハイイテンキデス","expected_output":["今日はいい天気です"]}]`), 0o644); err != nil {
		t.Fatal(err)
	}
	inputItems, err := loadLatticeInputItems(itemsJSON, "ajimee")
	if err != nil {
		t.Fatal(err)
	}
	if len(inputItems) != 1 || inputItems[0].Left != "前の文脈" {
		t.Fatalf("expected context_text to populate Left, got %+v", inputItems)
	}
	latOut := filepath.Join(dir, "ajimee_lattices.jsonl")
	n, totalWords, err := dumpLattices(inputItems, lb, conn, latOut, 2)
	if err != nil {
		t.Fatal(err)
	}
	if n != 1 || totalWords == 0 {
		t.Fatalf("unexpected dumpLattices result: n=%d words=%d", n, totalWords)
	}

	ans := loadRawAnswers(itemsJSON, "ajimee")
	benchItems := loadBenchItemsRaw(latOut, ans, conn)
	if len(benchItems) != 1 {
		t.Fatalf("expected 1 bench item, got %d", len(benchItems))
	}
	d0Surf := benchItems[0].surface(benchItems[0].d0())
	if d0Surf != "今日はいい天気です" {
		t.Fatalf("unexpected D0 surface: got %q", d0Surf)
	}

	// 2. dump-samples (natural & targets) -> verify JSON compatibility with features.go Cand decoder
	// Include blank lines and a 2nd sentence to verify empty-line skipping and maxSentences truncation.
	srcPath := filepath.Join(dir, "train_src.jsonl")
	srcLine := "\n" +
		`{"id":"s1","norm":"今日はいい天気です","kana":"きょうはいいてんきです","targets":["天気"],"heldout":[false]}` + "\n" +
		"   \n" +
		`{"id":"s2","norm":"今日はいい天気です","kana":"きょうはいいてんきです","targets":["天気"],"heldout":[false]}` + "\n"
	if err := os.WriteFile(srcPath, []byte(srcLine), 0o644); err != nil {
		t.Fatal(err)
	}

	for _, mode := range []string{"targets", "natural"} {
		outDir := filepath.Join(dir, "samples_"+mode)
		summary, err := runDumpSamples(lb, conn, srcPath, outDir, "train", mode, "M1", 3, 1, 2)
		if err != nil {
			t.Fatalf("runDumpSamples(%s) failed: %v", mode, err)
		}
		if !strings.Contains(summary, "sentences=1 aligned=1") {
			t.Fatalf("expected sentences=1 aligned=1 in summary (%s): %s", mode, summary)
		}
		decBytes, err := os.ReadFile(filepath.Join(outDir, "train_decisions.jsonl"))
		if err != nil {
			t.Fatal(err)
		}
		decLines := strings.Split(strings.TrimSpace(string(decBytes)), "\n")
		if len(decLines) == 0 || decLines[0] == "" {
			t.Fatalf("expected non-empty decisions for mode=%s", mode)
		}
		for _, dl := range decLines {
			var dec struct {
				Region      string `json:"region"`
				J           int    `json:"j"`
				NCandidates int    `json:"n_candidates"`
				Gold        int    `json:"gold"`
				D0          int    `json:"d0"`
				Cands       []Cand `json:"cands"`
			}
			if err := json.Unmarshal([]byte(dl), &dec); err != nil {
				t.Fatalf("decision JSON failed to unmarshal into Cand (%s): %v\nline=%s", mode, err, dl)
			}
			if len(dec.Cands) == 0 || dec.Gold < 0 || dec.Gold >= len(dec.Cands) {
				t.Fatalf("invalid decision record (%s): %+v", mode, dec)
			}
		}
	}
}

func TestSplitMix64MatchesOpenJDKGolden(t *testing.T) {
	// Golden values verified against OpenJDK 17 java.util.SplittableRandom.
	cases := []struct {
		seed     uint64
		i100     int
		i7       int
		i1000000 int
		dBits    uint64
	}{
		{0, 78, 2, 781037, 0x3fef1177150e4990},
		{42, 31, 5, 822481, 0x3fd607387fc392b8},
		{^uint64(1234567890123456789) + 1, 55, 0, 21520, 0x3feefadcd80c337f}, // int64(-1234567890123456789)
	}
	for _, tc := range cases {
		r := &splitMix64{seed: tc.seed}
		if got := r.nextInt(100); got != tc.i100 {
			t.Fatalf("seed=%d nextInt(100)=%d want=%d", tc.seed, got, tc.i100)
		}
		if got := r.nextInt(7); got != tc.i7 {
			t.Fatalf("seed=%d nextInt(7)=%d want=%d", tc.seed, got, tc.i7)
		}
		if got := r.nextInt(1000000); got != tc.i1000000 {
			t.Fatalf("seed=%d nextInt(1000000)=%d want=%d", tc.seed, got, tc.i1000000)
		}
		if got := math.Float64bits(r.nextDouble()); got != tc.dBits {
			t.Fatalf("seed=%d nextDouble bits=0x%016x want=0x%016x", tc.seed, got, tc.dBits)
		}
	}

	r2 := &splitMix64{seed: 123456789}
	if got := r2.nextInt(16); got != 14 {
		t.Fatalf("nextInt(16)=%d want=14", got)
	}
	if got := r2.nextInt(1); got != 0 {
		t.Fatalf("nextInt(1)=%d want=0", got)
	}
	if got := r2.nextInt(3); got != 2 {
		t.Fatalf("nextInt(3)=%d want=2", got)
	}
	if got := r2.nextInt(1000); got != 931 {
		t.Fatalf("nextInt(1000)=%d want=931", got)
	}
	if got := math.Float64bits(r2.nextDouble()); got != 0x3fba1d587cd12d28 {
		t.Fatalf("d1=0x%016x want=0x3fba1d587cd12d28", got)
	}
	if got := math.Float64bits(r2.nextDouble()); got != 0x3fe669ee649e23a2 {
		t.Fatalf("d2=0x%016x want=0x3fe669ee649e23a2", got)
	}

	r3 := newJavaSplittableRandom("M1", "s1", 0)
	if r3.seed != 0xa0002deb14264716 {
		t.Fatalf("md5 seed=0x%016x want=0xa0002deb14264716", r3.seed)
	}
	if got := r3.nextInt(50); got != 42 {
		t.Fatalf("md5 nextInt(50)=%d want=42", got)
	}
	if got := math.Float64bits(r3.nextDouble()); got != 0x3fd3cbbd982c2508 {
		t.Fatalf("md5 nextDouble=0x%016x want=0x3fd3cbbd982c2508", got)
	}
}

func writeTestPosTableDat(t *testing.T, path string, leftIDs, rightIDs []int16) {
	t.Helper()
	var buf bytes.Buffer
	_ = binary.Write(&buf, binary.BigEndian, uint16(0xACED))
	_ = binary.Write(&buf, binary.BigEndian, uint16(0x0005))

	// First short[]: TC_ARRAY + TC_CLASSDESC "[S"
	buf.WriteByte(0x75) // TC_ARRAY
	buf.WriteByte(0x72) // TC_CLASSDESC
	_ = binary.Write(&buf, binary.BigEndian, uint16(2))
	buf.WriteString("[S")
	buf.Write([]byte{0xEF, 0x83, 0x2E, 0x06, 0xE5, 0x5D, 0xB0, 0xFA})
	buf.WriteByte(0x02) // SC_SERIALIZABLE
	_ = binary.Write(&buf, binary.BigEndian, uint16(0))
	buf.WriteByte(0x78) // TC_ENDBLOCKDATA
	buf.WriteByte(0x70) // TC_NULL
	_ = binary.Write(&buf, binary.BigEndian, int32(len(leftIDs)))
	for _, v := range leftIDs {
		_ = binary.Write(&buf, binary.BigEndian, v)
	}

	// Second short[]: TC_ARRAY + TC_REFERENCE to "[S" classDesc (handle 0x007E0000)
	buf.WriteByte(0x75) // TC_ARRAY
	buf.WriteByte(0x71) // TC_REFERENCE
	_ = binary.Write(&buf, binary.BigEndian, uint32(0x007E0000))
	_ = binary.Write(&buf, binary.BigEndian, int32(len(rightIDs)))
	for _, v := range rightIDs {
		_ = binary.Write(&buf, binary.BigEndian, v)
	}

	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestAppDictAssetsLoadedByAssetsLoader(t *testing.T) {
	dir := t.TempDir()
	assetsDir := filepath.Join(dir, "assets")
	for _, sub := range []string{"system", "sudachi", "symbol_lattice"} {
		if err := os.MkdirAll(filepath.Join(assetsDir, sub), 0o755); err != nil {
			t.Fatal(err)
		}
	}

	posDat := filepath.Join(assetsDir, "pos_table.dat")
	// Use non-trivial indices (including lid != rid) to ensure posTableIndex mapping matches exactly.
	writeTestPosTableDat(t, posDat, []int16{0, 1851, 120, 2600}, []int16{0, 1851, 340, 2600})

	// Build system dictionary with dict/app_dict extension mode, then rename to system/{yomi,tango,token}.dat.zip.
	sysTSV := filepath.Join(dir, "sys.tsv")
	if err := os.WriteFile(sysTSV, []byte("きょう\t今日\t1851\t1851\t3000\nは\tは\t120\t340\t1500\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	sysTmp := filepath.Join(dir, "sys_tmp")
	cmdSys := exec.Command("go", "run", "../../dict/app_dict", "extension",
		"-tsv", sysTSV, "-suffix", "sys", "-pos-table", posDat, "-out-dir", sysTmp)
	if out, err := cmdSys.CombinedOutput(); err != nil {
		t.Fatalf("app_dict extension (system) failed: %v\n%s", err, out)
	}
	for _, part := range []string{"yomi", "tango", "token"} {
		if err := os.Rename(
			filepath.Join(sysTmp, part+"_sys.dat.zip"),
			filepath.Join(assetsDir, "system", part+".dat.zip"),
		); err != nil {
			t.Fatal(err)
		}
	}

	// Build sudachi extension dictionary (including CJK compatibility ideograph U+FA19 -> NFC U+795E "神").
	extTSV := filepath.Join(dir, "ext.tsv")
	if err := os.WriteFile(extTSV, []byte("sudachi_small\tかみ\t\uFA19\t1851\t1851\t5000\tNOUN\tuni\t1\t1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cmdExt := exec.Command("go", "run", "../../dict/app_dict", "extension",
		"-tsv", extTSV, "-src-filter", "sudachi", "-suffix", "sudachi",
		"-pos-table", posDat, "-out-dir", filepath.Join(assetsDir, "sudachi"))
	if out, err := cmdExt.CombinedOutput(); err != nil {
		t.Fatalf("app_dict extension (sudachi) failed: %v\n%s", err, out)
	}

	// Build symbol dictionary (including NFD surface).
	idDef := filepath.Join(dir, "id.def")
	if err := os.WriteFile(idDef, []byte("2600 記号,一般,*,*,*,*,*\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	symTSV := filepath.Join(dir, "symbol.tsv")
	if err := os.WriteFile(symTSV, []byte("ほし\t★\t記号,一般,*,*,*,*,*\t4000\nが\tか\u3099\t記号,一般,*,*,*,*,*\t4100\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cmdSym := exec.Command("go", "run", "../../dict/app_dict", "symbol",
		"-tsv", symTSV, "-id-def", idDef, "-pos-table", posDat,
		"-out-dir", filepath.Join(assetsDir, "symbol_lattice"))
	if out, err := cmdSym.CombinedOutput(); err != nil {
		t.Fatalf("app_dict symbol failed: %v\n%s", err, out)
	}

	// Load generated assets via cmd/jasmine-conversion's assets_loader.go.
	lb, err := loadLatticeBuilderFromAssets(assetsDir)
	if err != nil {
		t.Fatalf("loadLatticeBuilderFromAssets failed: %v", err)
	}

	hasWord := func(words []rawLatticeWord, surf string, lid, rid, cost int) bool {
		for _, w := range words {
			if w.surf == surf && w.lid == lid && w.rid == rid && w.cost == cost {
				return true
			}
		}
		return false
	}

	wsSys := lb.build("きょうは")
	g := replayGenerator{lb: lb, minInput: 2, lookahead: 1, cap: 16}
	if got := g.dictionary("きょ"); len(got) != 1 || got[0].Reading != "きょう" || got[0].Surface != "今日" {
		t.Fatalf("one-unit dictionary completion: %+v", got)
	}
	if len(g.dictionary("きょう")) != 0 || len(g.dictionary("き")) != 0 || !fullPair(lb.sysAsset, "きょう", "今日") {
		t.Fatal("exact, completion or minimum input length boundary differs")
	}
	if !hasWord(wsSys, "今日", 1851, 1851, 3000) || !hasWord(wsSys, "は", 120, 340, 1500) {
		t.Fatalf("system asset lookup mismatch: %+v", wsSys)
	}
	wsExt := lb.build("かみ")
	if !hasWord(wsExt, "\u795E", 1851, 1851, 5000) {
		t.Fatalf("sudachi NFC asset lookup mismatch: %+v", wsExt)
	}
	wsSym := lb.build("ほしが")
	if !hasWord(wsSym, "★", 2600, 2600, 4000) || !hasWord(wsSym, "が", 2600, 2600, 4100) {
		t.Fatalf("symbol NFC asset lookup mismatch: %+v", wsSym)
	}

	// Verify malformed asset streams return an error instead of panicking on type assertions.
	if _, err := loadLoudsAssetDict(posDat, posDat, posDat, []int16{0}, []int16{0}); err == nil {
		t.Fatal("expected error for mismatched Java object types in loadLoudsAssetDict, got nil")
	}
}

func TestGoldPathAlignDeterminism(t *testing.T) {
	dir := t.TempDir()
	_, conn, err := makeMiniConnMatrix(dir, 3000)
	if err != nil {
		t.Fatal(err)
	}

	// Construct base words with multiple distinct POS variants producing identical-cost synthetic numerals
	// so map iteration order would cause non-determinism without explicit sorting.
	baseWords := []rawLatticeWord{
		{start: 0, len: 2, surf: "二", lid: 10, rid: 10, cost: 2000, kind: kindDictionary},
		{start: 0, len: 2, surf: "二", lid: 20, rid: 20, cost: 2000, kind: kindDictionary},
		{start: 2, len: 2, surf: "十", lid: 30, rid: 30, cost: 2000, kind: kindDictionary},
		{start: 2, len: 2, surf: "十", lid: 40, rid: 40, cost: 2000, kind: kindDictionary},
		{start: 4, len: 2, surf: "三", lid: 50, rid: 50, cost: 2000, kind: kindDictionary},
		{start: 4, len: 2, surf: "三", lid: 60, rid: 60, cost: 2000, kind: kindDictionary},
	}

	firstSynth := syntheticNumeralWords(baseWords)
	if len(firstSynth) == 0 {
		t.Fatal("expected non-empty syntheticNumeralWords")
	}
	firstAlign := goldPathAlign(6, baseWords, "23", conn)
	if len(firstAlign) == 0 {
		t.Fatal("expected non-empty goldPathAlign")
	}
	for i := 0; i < 50; i++ {
		if got := syntheticNumeralWords(baseWords); !reflect.DeepEqual(got, firstSynth) {
			t.Fatalf("syntheticNumeralWords non-deterministic at iter %d:\n got=%+v\nwant=%+v", i, got, firstSynth)
		}
		if got := goldPathAlign(6, baseWords, "23", conn); !reflect.DeepEqual(got, firstAlign) {
			t.Fatalf("goldPathAlign non-deterministic at iter %d:\n got=%+v\nwant=%+v", i, got, firstAlign)
		}
	}
}

func TestDumpLatticeAndBuilderEdgeCases(t *testing.T) {
	// 1. writeJSONString escapes \r as \u000d (matching old Kotlin q()).
	var sb strings.Builder
	writeJSONString(&sb, "a\rb\nc\td")
	if got := sb.String(); got != `"a\u000db\nc\td"` {
		t.Fatalf("writeJSONString mismatch: got=%s", got)
	}

	// 2. isAllHalfWidthASCII only accepts printable ASCII 0x20..0x7E.
	if !isAllHalfWidthASCII([]rune("Hello 123!~")) {
		t.Fatal("expected printable ASCII to return true")
	}
	if isAllHalfWidthASCII([]rune("a\x01b")) || isAllHalfWidthASCII([]rune("a\x7fb")) {
		t.Fatal("expected control / DEL chars to return false")
	}

	// 3. 2-column TSV ID numbering ignores malformed lines.
	dir := t.TempDir()
	tsv2 := filepath.Join(dir, "bench2.tsv")
	if err := os.WriteFile(tsv2, []byte("malformed\tcol2\tcol3\n今日\tきょう\n\n明日\tあした\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	items, err := loadLatticeInputItems(tsv2, "b")
	if err != nil {
		t.Fatal(err)
	}
	if len(items) != 2 || items[0].ID != "b-0" || items[1].ID != "b-1" {
		t.Fatalf("2-col TSV IDs shifted on malformed line: %+v", items)
	}

	// 4. Empty lines in JSONL do not panic in loadLatticeInputItems or runDumpSamples.
	jsonlPath := filepath.Join(dir, "items.jsonl")
	if err := os.WriteFile(jsonlPath, []byte("\n{\"id\":\"1\",\"reading\":\"きょう\"}\n   \n"), 0o644); err != nil {
		t.Fatal(err)
	}
	jItems, err := loadLatticeInputItems(jsonlPath, "")
	if err != nil || len(jItems) != 1 || jItems[0].ID != "1" {
		t.Fatalf("empty lines in jsonl failed: items=%+v err=%v", jItems, err)
	}

	// 5. loadSystemOrExtTSVIntoTrie enforces int16 range and NFC normalizes surface.
	badTSV := filepath.Join(dir, "bad_range.tsv")
	if err := os.WriteFile(badTSV, []byte("あ\t漢\t40000\t1\t1000\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadSystemOrExtTSVIntoTrie(badTSV); err == nil {
		t.Fatal("expected int16 range error for lid=40000, got nil")
	}
	nfcTSV := filepath.Join(dir, "nfc.tsv")
	if err := os.WriteFile(nfcTSV, []byte("が\tか\u3099\t1\t1\t1000\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	tr, n, err := loadSystemOrExtTSVIntoTrie(nfcTSV)
	if err != nil || n != 1 {
		t.Fatalf("loadSystemOrExtTSVIntoTrie(nfc) failed: n=%d err=%v", n, err)
	}
	var gotSurf string
	tr.commonPrefixSearch([]rune("が"), 0, func(_ int, words []dictWord) {
		if len(words) > 0 {
			gotSurf = words[0].surface
		}
	})
	if gotSurf != "が" {
		t.Fatalf("expected NFC normalized surface \"が\", got %q", gotSurf)
	}
}
