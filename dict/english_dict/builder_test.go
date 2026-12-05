package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestHunspellNoSuggestExpansion(t *testing.T) {
	dir := t.TempDir()
	affPath := filepath.Join(dir, "test.aff")
	dicPath := filepath.Join(dir, "test.dic")

	affContent := `SET UTF-8
NOSUGGEST !
SFX S Y 4
SFX S y ies [^aeiou]y
SFX S 0 s [aeiou]y
SFX S 0 es [sxzh]
SFX S 0 s [^sxzhy]
SFX G Y 2
SFX G e ing e
SFX G 0 ing [^e]
SFX D Y 4
SFX D 0 d e
SFX D y ied [^aeiou]y
SFX D 0 ed [^ey]
SFX D 0 ed [aeiou]y
SFX R Y 4
SFX R 0 r e
SFX R y ier [^aeiou]y
SFX R 0 er [aeiou]y
SFX R 0 er [^ey]
SFX M Y 1
SFX M 0 's .
`
	dicContent := `3
fuck/SMGDR!
shit/SM!
hello/S
`
	if err := os.WriteFile(affPath, []byte(affContent), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dicPath, []byte(dicContent), 0o644); err != nil {
		t.Fatal(err)
	}

	blocked, stems, err := loadNoSuggestSet(dicPath, affPath)
	if err != nil {
		t.Fatal(err)
	}
	if stems != 2 {
		t.Fatalf("expected 2 flagged stems, got %d", stems)
	}
	for _, w := range []string{"fuck", "fucks", "fucked", "fucking", "fucker", "fuck's", "shit", "shits", "shit's"} {
		if _, ok := blocked[w]; !ok {
			t.Errorf("expected %q to be blocked", w)
		}
	}
	for _, w := range []string{"hello", "hellos"} {
		if _, ok := blocked[w]; ok {
			t.Errorf("did not expect %q to be blocked", w)
		}
	}
}

func TestShortWordWhitelistFiltering(t *testing.T) {
	dir := t.TempDir()
	wlPath := filepath.Join(dir, "wl.txt")
	content := "a\nI\ns\nM\nto\nOK\nAI\nI'm\nim\nI'd\nID\nth\nJA\nAu\nn't\nh'm\nhello\ndon't\n"
	if err := os.WriteFile(wlPath, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	cand, err := loadESDBWordlist(wlPath, map[string]struct{}{})
	if err != nil {
		t.Fatal(err)
	}
	for _, keep := range []string{"a", "i", "to", "ok", "ai", "id", "hello"} {
		if _, ok := cand.alphaByRead[keep]; !ok {
			t.Errorf("expected alpha reading %q to be kept", keep)
		}
	}
	for _, keepContr := range []string{"im", "id", "dont"} {
		if _, ok := cand.contrByRead[keepContr]; !ok {
			t.Errorf("expected contraction reading %q to be kept", keepContr)
		}
	}
	for _, drop := range []string{"s", "m", "th", "ja", "au", "im"} {
		if _, ok := cand.alphaByRead[drop]; ok {
			t.Errorf("expected alpha reading %q to be filtered out", drop)
		}
	}
	for _, dropContr := range []string{"nt", "hm"} {
		if _, ok := cand.contrByRead[dropContr]; ok {
			t.Errorf("expected contraction reading %q to be filtered out", dropContr)
		}
	}
}

func TestCountDocumentAndCasingSelection(t *testing.T) {
	surfaces := []string{
		"the", "apple", "Apple", "I", "i", "Google", "google", "iPhone",
		"don't", "can't", "help", "hello",
	}
	idx := newVocabIndex(surfaces)
	cnt := newSurfaceCounts(len(surfaces))
	tokBuf := make([]byte, 0, 64)
	lowBuf := make([]byte, 0, 64)

	// Note: "Apple" appears at sentence starts, while "apple" appears mid-sentence.
	// "I", "Google", and "iPhone" appear cased mid-sentence.
	doc := "The apple is good. Apple tastes sweet. Apple is red. " +
		"When I used Google on my iPhone, I didn't and don't regret it. " +
		"Can’t I help say hello? I love apple pie and I love Google."
	countDocument([]byte(doc), idx, &cnt, tokBuf, lowBuf)

	cand := &esdbCandidates{
		allSurfaces: surfaces,
		alphaByRead: map[string][]string{
			"the":    {"the"},
			"apple":  {"apple", "Apple"},
			"i":      {"I", "i"},
			"google": {"Google", "google"},
			"iphone": {"iPhone"},
			"help":   {"help"},
			"hello":  {"hello"},
		},
		contrByRead: map[string][]string{
			"dont": {"don't"},
			"cant": {"can't"},
		},
	}

	byReading := buildWordEntries(cand, idx, &cnt, 0)

	expectSurface := func(reading, want string) {
		t.Helper()
		entries := byReading[reading]
		if len(entries) == 0 {
			t.Fatalf("missing reading %q", reading)
		}
		if entries[0].surface != want {
			t.Errorf("reading %q: got surface %q, want %q", reading, entries[0].surface, want)
		}
	}
	expectSurface("the", "the")
	expectSurface("apple", "apple")
	expectSurface("i", "I")
	expectSurface("google", "Google")
	expectSurface("iphone", "iPhone")
	expectSurface("dont", "don't")
	expectSurface("cant", "can't")

	if byReading["i"][0].cost >= byReading["hello"][0].cost {
		t.Errorf("expected 'I' (cost=%d) cheaper than 'hello' (cost=%d)",
			byReading["i"][0].cost, byReading["hello"][0].cost)
	}
}

func TestJavaSerializationRoundTrip(t *testing.T) {
	dir := t.TempDir()
	byReading := map[string][]wordEntry{
		"the":  {{reading: "the", surface: "the", cost: 700}},
		"i":    {{reading: "i", surface: "I", cost: 800}},
		"dont": {{reading: "dont", surface: "don't", cost: 1200}},
		"help": {{reading: "help", surface: "help", cost: 1500}},
	}
	if err := buildAndWriteDictionary(byReading, dir); err != nil {
		t.Fatalf("buildAndWriteDictionary failed: %v", err)
	}

	javaBin, err := exec.LookPath("java")
	if err != nil {
		t.Skip("java not in PATH; skipping JDK ObjectInputStream roundtrip check")
	}

	verifier := filepath.Join(dir, "Verify.java")
	javaSrc := `import java.io.*;
import java.util.*;
import java.util.zip.*;

public class Verify {
    public static void main(String[] args) throws Exception {
        File dir = new File(args[0]);
        try (ZipInputStream zis = new ZipInputStream(new FileInputStream(new File(dir, "reading.dat.zip")))) {
            if (zis.getNextEntry() == null) throw new AssertionError("no reading entry");
            ObjectInputStream ois = new ObjectInputStream(zis);
            BitSet lbs = (BitSet) ois.readObject();
            BitSet isLeaf = (BitSet) ois.readObject();
            char[] labels = (char[]) ois.readObject();
            int[] termIds = (int[]) ois.readObject();
            if (isLeaf.cardinality() != 4) throw new AssertionError("leaves=" + isLeaf.cardinality());
            if (termIds.length != 4) throw new AssertionError("termIds=" + termIds.length);
            if (labels.length < 10 || lbs.cardinality() < 10) throw new AssertionError("bad reading trie");
        }
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(new File(dir, "word.dat")))) {
            BitSet lbs = (BitSet) ois.readObject();
            BitSet isLeaf = (BitSet) ois.readObject();
            char[] labels = (char[]) ois.readObject();
            if (isLeaf.cardinality() != 2) throw new AssertionError("word leaves=" + isLeaf.cardinality());
            if (labels.length < 6 || lbs.cardinality() < 6) throw new AssertionError("bad word trie");
        }
        try (ZipInputStream zis = new ZipInputStream(new FileInputStream(new File(dir, "token.dat.zip")))) {
            if (zis.getNextEntry() == null) throw new AssertionError("no token entry");
            ObjectInputStream ois = new ObjectInputStream(zis);
            short[] costs = (short[]) ois.readObject();
            int[] nodeIds = (int[]) ois.readObject();
            BitSet bits = (BitSet) ois.readObject();
            if (costs.length != 4 || nodeIds.length != 4) throw new AssertionError("bad token len");
            if (bits.cardinality() != 5) throw new AssertionError("bad token bits=" + bits.cardinality());
        }
        System.out.println("JAVA_ROUNDTRIP_OK");
    }
}
`
	if err := os.WriteFile(verifier, []byte(javaSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(javaBin, verifier, dir)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("java verification failed: %v\noutput:\n%s", err, string(out))
	}
}
