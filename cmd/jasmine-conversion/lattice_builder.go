package main

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	"golang.org/x/text/unicode/norm"
)

const (
	mozcUnknownPosID = 1841 // 名詞,サ変接続,*,*,*,*,*
	mozcMaxWordCost  = 32767
)

type dictWord struct {
	surface string
	lid     int16
	rid     int16
	cost    int16
}

// readingTrie indexes dictionary entries by reading (rune sequence) for fast common-prefix search.
type readingTrieNode struct {
	children map[rune]*readingTrieNode
	words    []dictWord
}

type readingTrie struct {
	root *readingTrieNode
}

func newReadingTrie() *readingTrie {
	return &readingTrie{root: &readingTrieNode{}}
}

func (t *readingTrie) insert(yomi string, w dictWord) {
	cur := t.root
	for _, r := range yomi {
		if cur.children == nil {
			cur.children = make(map[rune]*readingTrieNode)
		}
		next := cur.children[r]
		if next == nil {
			next = &readingTrieNode{}
			cur.children[r] = next
		}
		cur = next
	}
	cur.words = append(cur.words, w)
}

func (t *readingTrie) commonPrefixSearch(runes []rune, start int, fn func(length int, words []dictWord)) bool {
	if t == nil || t.root == nil {
		return false
	}
	cur := t.root
	found := false
	for i := start; i < len(runes); i++ {
		if cur.children == nil {
			break
		}
		next := cur.children[runes[i]]
		if next == nil {
			break
		}
		cur = next
		if len(cur.words) > 0 {
			found = true
			fn(i-start+1, cur.words)
		}
	}
	return found
}

// latticeBuilder mirrors Jasmine's GraphBuilder.constructGraph (draft lattice mode).
// Supports either text TSV dictionaries (-sys/-ext/-symbol) or Android LOUDS binary assets (-assets).
type latticeBuilder struct {
	sysTrie     *readingTrie
	extTries    []*readingTrie
	symbolTrie  *readingTrie
	sysAsset    *loudsAssetDict
	extAssets   []*loudsAssetDict
	symbolAsset *loudsAssetDict
}

type rawLatticeWord struct {
	start int // rune index
	len   int // rune length
	surf  string
	lid   int
	rid   int
	cost  int
	kind  int // 0=dictionary, 1=numeral (gold align only), 2=wildcard (gold align only)
}

func (w rawLatticeWord) end() int { return w.start + w.len }

func isASCIIInt(s string) bool {
	if s == "" {
		return false
	}
	i := 0
	if s[0] == '-' {
		if len(s) == 1 {
			return false
		}
		i = 1
	}
	for ; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

func detectTSVFormat(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 256*1024), 16*1024*1024)
	mozcVotes, sysVotes, selVotes := 0, 0, 0
	for sc.Scan() && mozcVotes+sysVotes+selVotes < 200 {
		line := strings.TrimRight(sc.Text(), "\r\n")
		if strings.TrimSpace(line) == "" || strings.HasPrefix(line, "#") {
			continue
		}
		cols := strings.Split(line, "\t")
		if len(cols) >= 6 && (strings.HasPrefix(cols[0], "sudachi") || cols[0] == "neologd") {
			selVotes++
			continue
		}
		if len(cols) >= 5 {
			c1, c2, c3, c4 := isASCIIInt(cols[1]), isASCIIInt(cols[2]), isASCIIInt(cols[3]), isASCIIInt(cols[4])
			if c2 && c3 && c4 && !c1 {
				sysVotes++
			} else if c1 && c2 && c3 && !c4 {
				mozcVotes++
			}
		}
	}
	if err := sc.Err(); err != nil {
		return "", err
	}
	if selVotes > 0 && selVotes >= sysVotes && selVotes >= mozcVotes {
		return "selected10", nil
	}
	if mozcVotes > sysVotes {
		return "mozc5", nil
	}
	return "sys5", nil
}

func loadSystemOrExtTSVIntoTrie(path string) (*readingTrie, int, error) {
	format, err := detectTSVFormat(path)
	if err != nil {
		return nil, 0, err
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()
	tr := newReadingTrie()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 256*1024), 16*1024*1024)
	n := 0
	for sc.Scan() {
		line := strings.TrimRight(sc.Text(), "\r\n")
		if strings.TrimSpace(line) == "" || strings.HasPrefix(line, "#") {
			continue
		}
		cols := strings.Split(line, "\t")
		var yomi, surf, lidS, ridS, costS string
		switch format {
		case "selected10":
			if len(cols) < 6 {
				continue
			}
			yomi, surf, lidS, ridS, costS = cols[1], cols[2], cols[3], cols[4], cols[5]
		case "mozc5":
			if len(cols) < 5 {
				continue
			}
			yomi, lidS, ridS, costS, surf = cols[0], cols[1], cols[2], cols[3], cols[4]
		default:
			if len(cols) < 5 {
				continue
			}
			yomi, surf, lidS, ridS, costS = cols[0], cols[1], cols[2], cols[3], cols[4]
		}
		lid, err := strconv.Atoi(lidS)
		if err != nil || lid < -32768 || lid > 32767 {
			return nil, 0, fmt.Errorf("%s: bad lid %q (must fit int16): %v", path, lidS, err)
		}
		rid, err := strconv.Atoi(ridS)
		if err != nil || rid < -32768 || rid > 32767 {
			return nil, 0, fmt.Errorf("%s: bad rid %q (must fit int16): %v", path, ridS, err)
		}
		cost, err := strconv.Atoi(costS)
		if err != nil || cost < -32768 || cost > 32767 {
			return nil, 0, fmt.Errorf("%s: bad cost %q (must fit int16): %v", path, costS, err)
		}
		tr.insert(yomi, dictWord{surface: norm.NFC.String(surf), lid: int16(lid), rid: int16(rid), cost: int16(cost)})
		n++
	}
	return tr, n, sc.Err()
}

func loadSymbolTSVIntoTrie(symbolPath, idDefPath string) (*readingTrie, int, error) {
	idMap := make(map[string]int16, 4096)
	idf, err := os.Open(idDefPath)
	if err != nil {
		return nil, 0, err
	}
	scID := bufio.NewScanner(idf)
	for scID.Scan() {
		line := strings.TrimRight(scID.Text(), "\r\n")
		sp := strings.IndexByte(line, ' ')
		if sp <= 0 {
			continue
		}
		id, err := strconv.Atoi(line[:sp])
		if err != nil || id < -32768 || id > 32767 {
			_ = idf.Close()
			return nil, 0, fmt.Errorf("%s: bad id in %q (must fit int16): %v", idDefPath, line, err)
		}
		idMap[line[sp+1:]] = int16(id)
	}
	if err := scID.Err(); err != nil {
		_ = idf.Close()
		return nil, 0, err
	}
	_ = idf.Close()

	f, err := os.Open(symbolPath)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()
	tr := newReadingTrie()
	sc := bufio.NewScanner(f)
	n := 0
	for sc.Scan() {
		line := strings.TrimRight(sc.Text(), "\r\n")
		if strings.TrimSpace(line) == "" || strings.HasPrefix(line, "# ") {
			continue
		}
		cols := strings.Split(line, "\t")
		if len(cols) != 4 {
			return nil, 0, fmt.Errorf("%s: expected 4 columns: %q", symbolPath, line)
		}
		pid, ok := idMap[cols[2]]
		if !ok {
			return nil, 0, fmt.Errorf("%s: unknown POS %q", symbolPath, cols[2])
		}
		cost, err := strconv.Atoi(cols[3])
		if err != nil || cost < -32768 || cost > 32767 {
			return nil, 0, fmt.Errorf("%s: bad cost %q (must fit int16): %v", symbolPath, cols[3], err)
		}
		tr.insert(cols[0], dictWord{surface: norm.NFC.String(cols[1]), lid: pid, rid: pid, cost: int16(cost)})
		n++
	}
	return tr, n, sc.Err()
}

func loadLatticeBuilder(sysPath, extPathsCSV, symbolPath, idDefPath string) (*latticeBuilder, error) {
	sysTrie, sysN, err := loadSystemOrExtTSVIntoTrie(sysPath)
	if err != nil {
		return nil, fmt.Errorf("load system dict %s: %w", sysPath, err)
	}
	lb := &latticeBuilder{sysTrie: sysTrie}
	extTotal := 0
	if strings.TrimSpace(extPathsCSV) != "" {
		for _, p := range strings.Split(extPathsCSV, ",") {
			p = strings.TrimSpace(p)
			if p == "" {
				continue
			}
			tr, n, err := loadSystemOrExtTSVIntoTrie(p)
			if err != nil {
				return nil, fmt.Errorf("load extension dict %s: %w", p, err)
			}
			lb.extTries = append(lb.extTries, tr)
			extTotal += n
		}
	}
	symN := 0
	if strings.TrimSpace(symbolPath) != "" {
		if strings.TrimSpace(idDefPath) == "" {
			return nil, fmt.Errorf("-id-def is required when -symbol is specified")
		}
		tr, n, err := loadSymbolTSVIntoTrie(symbolPath, idDefPath)
		if err != nil {
			return nil, fmt.Errorf("load symbol dict %s: %w", symbolPath, err)
		}
		lb.symbolTrie = tr
		symN = n
	}
	fmt.Printf("Loaded lattice dictionaries: system=%d ext=%d symbol=%d\n", sysN, extTotal, symN)
	return lb, nil
}

func isAllHalfWidthASCII(runes []rune) bool {
	if len(runes) == 0 {
		return false
	}
	for _, r := range runes {
		if r < 0x20 || r > 0x7E {
			return false
		}
	}
	return true
}

func isASCIIAlpha(r rune) bool {
	return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z')
}

// build constructs the unpruned draft lattice matching Jasmine's GraphBuilder.constructGraph
// in MOZC_KEEP_ALL mode (the active mode for Mozc system dictionaries).
func (lb *latticeBuilder) build(reading string) []rawLatticeWord {
	runes := []rune(reading)
	n := len(runes)
	if n == 0 || isAllHalfWidthASCII(runes) {
		return nil
	}

	byEnd := make([][]rawLatticeWord, n+1)
	endOrder := make([]int, 0, n)
	endSeen := make([]bool, n+1)
	addNode := func(end int, w rawLatticeWord) {
		if !endSeen[end] {
			endSeen[end] = true
			endOrder = append(endOrder, end)
		}
		byEnd[end] = append(byEnd[end], w)
	}

	for i := 0; i < n; i++ {
		foundInAny := false

		// 1. System dictionary
		if lb.sysAsset != nil {
			if lb.sysAsset.commonPrefixSearch(runes, i, func(length int, dw dictWord) {
				addNode(i+length, rawLatticeWord{
					start: i, len: length, surf: dw.surface,
					lid: int(dw.lid), rid: int(dw.rid), cost: int(dw.cost),
				})
			}) {
				foundInAny = true
			}
		} else if lb.sysTrie.commonPrefixSearch(runes, i, func(length int, words []dictWord) {
			end := i + length
			for _, dw := range words {
				addNode(end, rawLatticeWord{
					start: i, len: length, surf: dw.surface,
					lid: int(dw.lid), rid: int(dw.rid), cost: int(dw.cost),
				})
			}
		}) {
			foundInAny = true
		}

		// 2. NumberNodes
		for _, nw := range numberWordsFrom(runes, i) {
			addNode(nw.end, rawLatticeWord{
				start: i, len: nw.end - i, surf: nw.surface,
				lid: nw.pos, rid: nw.pos, cost: nw.cost,
			})
		}

		// 3. Extension dictionaries (SudachiDict / NEologd)
		for _, ext := range lb.extAssets {
			if ext.commonPrefixSearch(runes, i, func(length int, dw dictWord) {
				addNode(i+length, rawLatticeWord{
					start: i, len: length, surf: dw.surface,
					lid: int(dw.lid), rid: int(dw.rid), cost: int(dw.cost),
				})
			}) {
				foundInAny = true
			}
		}
		for _, ext := range lb.extTries {
			if ext.commonPrefixSearch(runes, i, func(length int, words []dictWord) {
				end := i + length
				for _, dw := range words {
					addNode(end, rawLatticeWord{
						start: i, len: length, surf: dw.surface,
						lid: int(dw.lid), rid: int(dw.rid), cost: int(dw.cost),
					})
				}
			}) {
				foundInAny = true
			}
		}

		// 4. Symbol dictionary
		if lb.symbolAsset != nil {
			if lb.symbolAsset.commonPrefixSearch(runes, i, func(length int, dw dictWord) {
				addNode(i+length, rawLatticeWord{
					start: i, len: length, surf: dw.surface,
					lid: int(dw.lid), rid: int(dw.rid), cost: int(dw.cost),
				})
			}) {
				foundInAny = true
			}
		} else if lb.symbolTrie != nil {
			if lb.symbolTrie.commonPrefixSearch(runes, i, func(length int, words []dictWord) {
				end := i + length
				for _, dw := range words {
					addNode(end, rawLatticeWord{
						start: i, len: length, surf: dw.surface,
						lid: int(dw.lid), rid: int(dw.rid), cost: int(dw.cost),
					})
				}
			}) {
				foundInAny = true
			}
		}

		// 5. Alphabet maximal run / single-char unknown fallback (not deduplicated)
		alpha := isASCIIAlpha(runes[i])
		if !alpha && foundInAny {
			continue
		}
		end := i + 1
		if alpha {
			for end < n && isASCIIAlpha(runes[end]) {
				end++
			}
		}
		length := end - i
		surf := string(runes[i:end])
		cost := 10000
		posID := 0
		if alpha {
			posID = mozcUnknownPosID
			if length > 1 {
				cost = mozcMaxWordCost / 2
			} else {
				cost = mozcMaxWordCost
			}
		}
		addNode(end, rawLatticeWord{
			start: i, len: length, surf: surf,
			lid: posID, rid: posID, cost: cost,
		})
	}

	total := 0
	for _, e := range endOrder {
		total += len(byEnd[e])
	}
	out := make([]rawLatticeWord, 0, total)
	for _, e := range endOrder {
		out = append(out, byEnd[e]...)
	}
	return out
}

const backwardInf = math.MaxInt64 / 4

type backwardResult struct {
	g    []int64
	next []int
}

// backwardLattice computes exact backward Viterbi costs g[i] (after word i to EOS) and next[i].
func backwardLattice(readingLen int, words []rawLatticeWord, conn *matrix) backwardResult {
	m := len(words)
	g := make([]int64, m)
	next := make([]int, m)
	for i := range g {
		g[i] = backwardInf
		next[i] = -1
	}
	byStart := make([][]int, readingLen+1)
	byEnd := make([][]int, readingLen+1)
	for i, w := range words {
		if w.start >= 0 && w.start <= readingLen {
			byStart[w.start] = append(byStart[w.start], i)
		}
		if e := w.end(); e >= 0 && e <= readingLen {
			byEnd[e] = append(byEnd[e], i)
		}
	}
	size := conn.size
	mat := conn.m
	for e := readingLen; e >= 1; e-- {
		for _, i := range byEnd[e] {
			w := words[i]
			if e == readingLen {
				g[i] = int64(mat[w.rid*size+0])
				continue
			}
			best := int64(backwardInf)
			arg := -1
			for _, j := range byStart[e] {
				if g[j] == backwardInf {
					continue
				}
				c := int64(mat[w.rid*size+words[j].lid]) + int64(words[j].cost) + g[j]
				if c < best {
					best = c
					arg = j
				}
			}
			g[i] = best
			next[i] = arg
		}
	}
	return backwardResult{g: g, next: next}
}
