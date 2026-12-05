package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func strPtr(s string) *string { return &s }
func intPtr(v int) *int       { return &v }

func TestCompletionSurfaceShapeUnicode(t *testing.T) {
	x := make([]float64, len(completionFeatureNames))
	fillSurfaceShapeFeatures(x, "𠮷なカＡ")
	if x[30] != 4 || x[31] != 0.25 || x[32] != 0.25 || x[33] != 0.25 || x[34] != 0.25 {
		t.Fatalf("unexpected surface shape features: %v", x[30:35])
	}
	fillSurfaceShapeFeatures(x, "")
	if x[30] != 0 || x[31] != 0 || x[32] != 0 || x[33] != 0 || x[34] != 0 {
		t.Fatalf("empty surface should yield zeroes: %v", x[30:35])
	}
}

func TestCompletionRankerReserveExactAndVariants(t *testing.T) {
	rule := defaultCompletionRule()
	pool := []*completionCandidate{
		{Surface: "甲", Completion: 1, Reading: strPtr("あい"), Cost: intPtr(10), Context: []float64{1, 0, 0, 0, 0, 0}},
		{Surface: "乙", Completion: 2, Reading: strPtr("あい"), Cost: intPtr(20), Context: []float64{1, 0, 0, 0, 0, 0}},
		{Surface: "丙", Completion: 3, Reading: strPtr("あい"), Cost: intPtr(30), Context: []float64{1, 0, 0, 0, 0, 0}},
		{Surface: "阿", Exact: 1, ExactCost: intPtr(100), Context: []float64{1, 0, 0, 0, 0, 0}},
	}

	// B+ with strongly negative exact_bias pushes exact below top-3 unless reserve=true.
	bplusRule := rule
	bplusRule.Weights = []float64{0, 0, 0, 0, 0, 0, 0, 0, -10}
	rRaw, err := newCompletionRanker(bplusRule, "B+", nil, nil, nil, 0, false, 1)
	if err != nil {
		t.Fatal(err)
	}
	raw := rRaw.rank("", "あ", pool)
	if got := []string{raw[0].candidate.Surface, raw[1].candidate.Surface, raw[2].candidate.Surface, raw[3].candidate.Surface}; !reflect.DeepEqual(got, []string{"甲", "乙", "丙", "阿"}) {
		t.Fatalf("unexpected raw B+ order: %v", got)
	}

	rProt, err := newCompletionRanker(bplusRule, "B+", nil, nil, nil, 0, true, 1)
	if err != nil {
		t.Fatal(err)
	}
	prot := rProt.rank("", "あ", pool)
	if got := []string{prot[0].candidate.Surface, prot[1].candidate.Surface, prot[2].candidate.Surface, prot[3].candidate.Surface}; !reflect.DeepEqual(got, []string{"甲", "乙", "阿", "丙"}) {
		t.Fatalf("unexpected protected B+ order: %v", got)
	}

	rA, err := newCompletionRanker(rule, "A", nil, nil, nil, 0, false, 1)
	if err != nil {
		t.Fatal(err)
	}
	onlyA := rA.rank("", "あ", pool)
	if len(onlyA) != 1 || onlyA[0].candidate.Surface != "阿" {
		t.Fatalf("variant A should keep exact candidates only, got %d", len(onlyA))
	}
}

func TestSafeRelativeModelPathAndReleaseSHA256(t *testing.T) {
	dir := t.TempDir()
	if _, err := safeRelativeModelPath(dir, "../escape.txt"); err == nil {
		t.Fatal("expected traversal path to be rejected")
	}
	if _, err := safeRelativeModelPath(dir, filepath.Join(dir, "abs.txt")); err == nil {
		t.Fatal("expected absolute path to be rejected")
	}
	modelBytes := []byte("tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\nmax_feature_idx=0\nobjective=lambdarank\nfeature_names=is_exact\n\nTree=0\nnum_leaves=1\nleaf_value=0.5\n\nend of trees\n")
	modelPath := filepath.Join(dir, "m.txt")
	if err := os.WriteFile(modelPath, modelBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(modelBytes)
	spec := completionReleaseSpec{
		Method:      "D0",
		Minimum:     3,
		Bias:        0.5,
		Reserve:     false,
		Rule:        defaultCompletionRule(),
		Model:       "m.txt",
		ModelSHA256: hex.EncodeToString(sum[:]),
	}
	specBytes, _ := json.Marshal(spec)
	selPath := filepath.Join(dir, "selection.json")
	if err := os.WriteFile(selPath, specBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	r, err := openCompletionRelease(selPath, nil, nil)
	if err != nil {
		t.Fatalf("openCompletionRelease valid failed: %v", err)
	}
	out := r.rank("", "とうき", []*completionCandidate{
		{Surface: "補完", Completion: 1, Reading: strPtr("とうきょう"), Cost: intPtr(10)},
		{Surface: "完全", Exact: 1, ExactCost: intPtr(10)},
	})
	if len(out) != 2 || out[0].candidate.Surface != "完全" || math.Abs(out[0].score-1.0) > 1e-9 {
		t.Fatalf("unexpected D0 score/order: %+v", out)
	}

	spec.ModelSHA256 = "0000000000000000000000000000000000000000000000000000000000000000"
	badBytes, _ := json.Marshal(spec)
	badPath := filepath.Join(dir, "bad.json")
	if err := os.WriteFile(badPath, badBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := openCompletionRelease(badPath, nil, nil); err == nil {
		t.Fatal("expected digest mismatch error")
	}
}

func TestDocHistoryLRUAndApply(t *testing.T) {
	st := &Stats{V: 0, BOS: 0, EOS: 1, uni: []int64{}}
	seg := &segmenter{st: st, cache: map[string][]string{}}
	hist := &docHistoryLRU{}

	first := &poolTargetOut{
		ID: "doc:0", Kind: "word", Left: "", Reading: "とうきょう", Surface: "東京",
		Steps: []poolStepOut{{Input: "とうき", Candidates: []*completionCandidate{}}},
	}
	applyHistoryToTarget(first, hist, st, seg)
	if first.SeenBefore == nil || *first.SeenBefore {
		t.Fatalf("first occurrence should not be seenBefore")
	}

	second := &poolTargetOut{
		ID: "doc:1", Kind: "word", Left: "", Reading: "とうきょう", Surface: "東京",
		Steps: []poolStepOut{{Input: "とうき", Candidates: []*completionCandidate{}}},
	}
	applyHistoryToTarget(second, hist, st, seg)
	if second.SeenBefore == nil || !*second.SeenBefore {
		t.Fatalf("second occurrence in same doc should be seenBefore")
	}
	if len(second.Steps[0].Candidates) != 1 || second.Steps[0].Candidates[0].HistoryRank != 1 {
		t.Fatalf("expected history candidate with rank 1, got %+v", second.Steps[0].Candidates)
	}

	otherDoc := &poolTargetOut{
		ID: "other:0", Kind: "word", Left: "", Reading: "とうきょう", Surface: "東京",
		Steps: []poolStepOut{{Input: "とうき", Candidates: []*completionCandidate{}}},
	}
	applyHistoryToTarget(otherDoc, hist, st, seg)
	if otherDoc.SeenBefore == nil || *otherDoc.SeenBefore || len(otherDoc.Steps[0].Candidates) != 0 {
		t.Fatalf("document boundary should reset LRU history")
	}
}

func TestBuildCandidatePoolAndDraftItem(t *testing.T) {
	conn := &matrix{size: 2, m: []int32{0, 10, 20, 30}}
	rwords := []replayWord{
		{Surface: "東京", Start: 0, Length: 5, LeftID: 1, RightID: 1, Cost: 100},
		{Surface: "東", Start: 0, Length: 2, LeftID: 1, RightID: 1, Cost: 40},
		{Surface: "京", Start: 2, Length: 3, LeftID: 1, RightID: 1, Cost: 50},
	}
	it := buildDraftItemFromReplay("q1", "", "とうきょう", rwords, conn)
	d0 := it.d0()
	// Single word cost: conn(0,1)+100+conn(1,0) = 10+100+20 = 130.
	// Split cost: conn(0,1)+40+conn(1,1)+50+conn(1,0) = 10+40+30+50+20 = 150.
	if len(d0) != 1 || it.surface(d0) != "東京" {
		t.Fatalf("unexpected d0 path: %v (%s)", d0, it.surface(d0))
	}
	exact := []nbestConversionPath{{surface: "東京", words: []latticeWord{it.Words[0]}}}
	hits := []completionEntry{
		{Surface: "東京", Reading: "とうきょうと", Cost: 80},
		{Surface: "東京駅", Reading: "とうきょうえき", Cost: 90},
	}
	pool := buildCandidatePool(exact, hits, conn)
	if len(pool) != 2 {
		t.Fatalf("expected 2 merged candidates, got %d", len(pool))
	}
	if pool[0].Exact != 1 || pool[0].Completion != 1 || *pool[0].ExactCost != 130 {
		t.Fatalf("unexpected merged candidate: %+v", pool[0])
	}
	if pool[1].Exact != 0 || pool[1].Completion != 2 || *pool[1].Cost != 90 {
		t.Fatalf("unexpected completion candidate: %+v", pool[1])
	}
}
