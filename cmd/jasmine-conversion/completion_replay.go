package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf16"
)

// Replay emits observed lattices for the Android N-best converter. Rows carry gold
// metadata for evaluation only. Neither of the candidate sources receives the target.
type completionEntry struct {
	Surface string `json:"surface"`
	Reading string `json:"reading"`
	Cost    int    `json:"cost"`
}

type replayWord struct {
	Surface string `json:"s"`
	Start   int    `json:"i"`
	Length  int    `json:"n"`
	LeftID  int    `json:"l"`
	RightID int    `json:"r"`
	Cost    int    `json:"c"`
}

type replayStep struct {
	Input         string            `json:"input"`
	Words         []replayWord      `json:"words"`
	Completions   []completionEntry `json:"completions"`
	GeneratedPair bool              `json:"generated_pair"`
	CappedPair    bool              `json:"capped_pair"`
}

type replayTarget struct {
	ID      string       `json:"id"`
	Start   int          `json:"start"`
	End     int          `json:"end"`
	Kind    string       `json:"kind"`
	Left    string       `json:"left"`
	Reading string       `json:"reading"`
	Surface string       `json:"surface"`
	InDict  bool         `json:"in_dict"`
	Probe   string       `json:"probe,omitempty"`
	Steps   []replayStep `json:"steps"`
}

func loadNounIDs(path string) (map[int]bool, map[int]string) {
	data, err := os.ReadFile(path)
	check(err)
	nouns := map[int]bool{}
	names := map[int]string{}
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		if len(fields) != 2 {
			panic("invalid id.def entry: " + line)
		}
		id, err := strconv.Atoi(fields[0])
		check(err)
		nouns[id] = strings.HasPrefix(fields[1], "名詞,")
		if strings.HasPrefix(fields[1], "名詞,固有名詞,人名,姓,") {
			names[id] = "surname"
		} else if strings.HasPrefix(fields[1], "名詞,固有名詞,") {
			names[id] = "proper"
		}
	}
	return nouns, names
}

func nameProbe(path []rawLatticeWord, span sampleRegionSpec, names map[int]string) string {
	if span.variant != "word" {
		return ""
	}
	for _, word := range path[span.s : span.e+1] {
		if name := names[word.lid]; word.kind == kindDictionary && name != "" {
			if span.s == span.e {
				return name
			}
			return "proper"
		}
	}
	return ""
}

func commitmentSpans(path []rawLatticeWord, nouns map[int]bool) []sampleRegionSpec {
	var spans []sampleRegionSpec
	isNoun := func(w rawLatticeWord) bool { return w.kind == kindDictionary && nouns[w.lid] }
	for i := 0; i < len(path); {
		end := i
		if isNoun(path[i]) {
			for end+1 < len(path) && isNoun(path[end+1]) {
				end++
			}
		}
		if strings.IndexFunc(path[i].surf, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsNumber(r) }) >= 0 {
			spans = append(spans, sampleRegionSpec{s: i, e: end, variant: "word"})
		}
		i = end + 1
	}
	return spans
}

func fullPair(d *loudsAssetDict, reading, surface string) bool {
	pos := 0
	for _, r := range reading {
		pos = d.advance(pos, r)
		if pos < 0 {
			return false
		}
	}
	found := false
	d.wordsAt(pos, reading, func(w dictWord) {
		if w.surface == surface {
			found = true
		}
	})
	return found
}

type replayGenerator struct {
	lb                          *latticeBuilder
	minInput, lookahead, cap    int
	latticeTime, dictionaryTime time.Duration
}

// Order strictly by source cost and lexical ties. Calibrate the insertion penalty
// later without consulting a full reading or a reference surface.
func (g *replayGenerator) dictionary(prefix string) []completionEntry {
	entries := map[[2]string]completionEntry{}
	if n := len(utf16.Encode([]rune(prefix))); n < g.minInput || n > 16 {
		return nil
	}
	g.lb.sysAsset.completions(prefix, g.lookahead, func(reading string, w dictWord) {
		key := [2]string{w.surface, reading}
		entry, ok := entries[key]
		if !ok || int(w.cost) < entry.Cost {
			entries[key] = completionEntry{w.surface, reading, int(w.cost)}
		}
	})
	out := make([]completionEntry, 0, len(entries))
	for _, e := range entries {
		out = append(out, e)
	}
	sort.Slice(out, func(i, j int) bool {
		a, b := out[i], out[j]
		if a.Cost != b.Cost {
			return a.Cost < b.Cost
		}
		if a.Reading != b.Reading {
			return a.Reading < b.Reading
		}
		return a.Surface < b.Surface
	})
	return out
}

func (g *replayGenerator) target(sid string, path []rawLatticeWord, spec sampleRegionSpec, kana []rune, surfacePrefix []string) replayTarget {
	first, last := path[spec.s].start, path[spec.e].end()
	reading := kana[first:last]
	left := surfacePrefix[spec.s]
	surface := strings.TrimPrefix(surfacePrefix[spec.e+1], left)
	if spec.blankLeft {
		left = ""
	}
	t := replayTarget{ID: sid, Start: first, End: last, Kind: spec.variant, Left: left, Reading: string(reading), Surface: surface}
	t.InDict = fullPair(g.lb.sysAsset, t.Reading, t.Surface)
	g.fillSteps(&t)
	return t
}

func (g *replayGenerator) fillSteps(t *replayTarget) {
	reading := []rune(t.Reading)
	units := make([]int, len(reading)+1)
	for i, r := range reading {
		units[i+1] = units[i] + utf16.RuneLen(r)
	}
	for n := 1; n <= len(reading); n++ {
		input := string(reading[:n])
		step := replayStep{Input: input, Words: []replayWord{}, Completions: []completionEntry{}}
		t0 := time.Now()
		for _, w := range g.lb.build(input) {
			step.Words = append(step.Words, replayWord{w.surf, units[w.start], units[w.end()] - units[w.start], w.lid, w.rid, w.cost})
		}
		g.latticeTime += time.Since(t0)
		t0 = time.Now()
		entries := g.dictionary(input)
		for i, e := range entries {
			if e.Surface == t.Surface && e.Reading == t.Reading {
				step.GeneratedPair = true
				step.CappedPair = i < g.cap
				break
			}
		}
		if len(entries) > g.cap {
			entries = entries[:g.cap]
		}
		step.Completions = append(step.Completions, entries...)
		g.dictionaryTime += time.Since(t0)
		t.Steps = append(t.Steps, step)
	}
}

func cmdCompletionReplay(args []string) {
	fs := flag.NewFlagSet("completion-replay", flag.ExitOnError)
	src := fs.String("src", "", "source JSONL in document and sentence order")
	requests := fs.String("requests", "", "observed reading/context queries in dump-lattice input format")
	out := fs.String("out", "", "output JSONL")
	assets := fs.String("assets", "", "Android assets directory")
	connPath := fs.String("conn", "", "connection.bin with adjacent connection.json")
	minInput := fs.Int("min-input", 2, "first prefix to collect (primary evaluation masks prefixes shorter than 3)")
	cap := fs.Int("completion-cap", 16, "number of unique surface/reading pairs per prefix")
	look := fs.Int("lookahead", 3, "maximum additional UTF-16 units")
	natural := fs.Int("natural-regions", 1, "additional M1 regions per sentence")
	nameProbes := fs.Bool("name-probes", false, "only replay proper names from the source with an empty left context")
	check(fs.Parse(args))
	if (*src == "") == (*requests == "") || *out == "" || *assets == "" || (*src != "" && *connPath == "") || *cap < 1 || *look < 1 || *minInput < 1 || *natural < 0 {
		panic("invalid completion-replay arguments")
	}
	lb, err := loadLatticeBuilderFromAssets(*assets)
	check(err)
	g := replayGenerator{lb: lb, minInput: *minInput, lookahead: *look, cap: *cap}
	if _, err := os.Stat(*out); err == nil {
		panic("output already exists: " + *out)
	} else if !os.IsNotExist(err) {
		check(err)
	}
	output, err := os.CreateTemp(filepath.Dir(*out), ".completion-replay-*.partial")
	check(err)
	defer os.Remove(output.Name())
	defer output.Close()
	writer := bufio.NewWriterSize(output, 1<<20)
	enc := json.NewEncoder(writer)
	publish := func() {
		check(writer.Flush())
		check(output.Close())
		check(publishReplay(output.Name(), *out))
	}
	if *requests != "" {
		items, err := loadLatticeInputItems(*requests, "")
		check(err)
		for _, item := range items {
			if item.Reading == "" {
				panic("empty observed reading: " + item.ID)
			}
			t := replayTarget{ID: item.ID, Left: item.Left, Reading: item.Reading, End: runeLen(item.Reading), Kind: "query"}
			g.fillSteps(&t)
			check(enc.Encode(t))
		}
		publish()
		fmt.Fprintf(os.Stderr, "requests=%d lattice=%s dictionary=%s\n", len(items), g.latticeTime, g.dictionaryTime)
		return
	}
	f, err := os.Open(*src)
	check(err)
	defer f.Close()
	conn := loadMatrixFrom(*connPath)
	nouns, nameIDs := loadNounIDs(filepath.Join(*assets, "id.def"))
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 65536), 1<<24)
	sentences, misses, targets, groups := 0, 0, 0, 0
	emptyReadings := 0
	var alignTime time.Duration
	for sc.Scan() {
		var row sampleSrcRow
		check(json.Unmarshal(sc.Bytes(), &row))
		sentences++
		t0 := time.Now()
		path := alignSentence(lb, conn, row.Norm, row.Kana)
		alignTime += time.Since(t0)
		if len(path) == 0 {
			misses++
			continue
		}
		kana := []rune(row.Kana)
		prefixes := make([]string, len(path)+1)
		for i, w := range path {
			prefixes[i+1] = prefixes[i] + w.surf
		}
		spans := commitmentSpans(path, nouns)
		spans = append(spans, naturalRegionSpecs(row.ID, path, *natural, "M1")...)
		for _, spec := range spans {
			probe := ""
			if *nameProbes {
				probe = nameProbe(path, spec, nameIDs)
				if probe == "" {
					continue
				}
				spec.blankLeft = true
			}
			if path[spec.s].start == path[spec.e].end() {
				emptyReadings++
				continue
			}
			t := g.target(row.ID, path, spec, kana, prefixes)
			t.Probe = probe
			check(enc.Encode(t))
			targets++
			groups += len(t.Steps)
		}
	}
	check(sc.Err())
	publish()
	fmt.Fprintf(os.Stderr, "sentences=%d unaligned=%d empty_reading_spans=%d targets=%d groups=%d alignment=%s lattice=%s dictionary=%s\n", sentences, misses, emptyReadings, targets, groups, alignTime, g.latticeTime, g.dictionaryTime)
}
