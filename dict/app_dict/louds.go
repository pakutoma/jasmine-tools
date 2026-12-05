package main

import (
	"fmt"
	"math/bits"
	"sort"
	"unicode/utf16"
)

type dictEntry struct {
	yomi  string
	tango string
	lid   int16
	rid   int16
	cost  int16
}

type bitSet struct {
	words []uint64
}

func (b *bitSet) set(pos int) {
	wordIdx := pos >> 6
	if wordIdx >= len(b.words) {
		grown := make([]uint64, wordIdx+1)
		copy(grown, b.words)
		b.words = grown
	}
	b.words[wordIdx] |= 1 << uint(pos&63)
}

func (b *bitSet) get(pos int) bool {
	wordIdx := pos >> 6
	if wordIdx < 0 || wordIdx >= len(b.words) {
		return false
	}
	return (b.words[wordIdx] & (1 << uint(pos&63))) != 0
}

func (b *bitSet) bitSize() int {
	return len(b.words) * 64
}

func (b *bitSet) trimmedWords() []uint64 {
	end := len(b.words)
	for end > 0 && b.words[end-1] == 0 {
		end--
	}
	return b.words[:end]
}

// rank1 returns the count of 1-bits in [0, pos] (inclusive), matching SuccinctBitVector.rank1.
func (b *bitSet) rank1(pos int) int {
	if pos < 0 || len(b.words) == 0 {
		return 0
	}
	wordIdx := pos >> 6
	if wordIdx >= len(b.words) {
		sum := 0
		for _, w := range b.words {
			sum += bits.OnesCount64(w)
		}
		return sum
	}
	sum := 0
	for i := 0; i < wordIdx; i++ {
		sum += bits.OnesCount64(b.words[i])
	}
	mask := (^uint64(0)) >> uint(63-(pos&63))
	sum += bits.OnesCount64(b.words[wordIdx] & mask)
	return sum
}

// rank0 returns the count of 0-bits in [0, pos] (inclusive).
func (b *bitSet) rank0(pos int) int {
	if pos < 0 {
		return 0
	}
	return (pos + 1) - b.rank1(pos)
}

// select0 returns the index of the k-th (1-based) 0-bit, or -1 if out of range.
func (b *bitSet) select0(k int) int {
	if k <= 0 {
		return -1
	}
	rem := k
	for wi, w := range b.words {
		inv := ^w
		z := bits.OnesCount64(inv)
		if rem <= z {
			for bit := 0; bit < 64; bit++ {
				if (inv & (uint64(1) << uint(bit))) != 0 {
					rem--
					if rem == 0 {
						return wi*64 + bit
					}
				}
			}
		}
		rem -= z
	}
	return -1
}

// select1 returns the index of the k-th (1-based) 1-bit, or -1 if out of range.
func (b *bitSet) select1(k int) int {
	if k <= 0 {
		return -1
	}
	rem := k
	for wi, w := range b.words {
		o := bits.OnesCount64(w)
		if rem <= o {
			for bit := 0; bit < 64; bit++ {
				if (w & (uint64(1) << uint(bit))) != 0 {
					rem--
					if rem == 0 {
						return wi*64 + bit
					}
				}
			}
		}
		rem -= o
	}
	return -1
}

type trieChild struct {
	ch   uint16
	node *trieNode
}

type trieNode struct {
	children       map[uint16]*trieNode
	isLeaf         bool
	termID         int32
	loudsPos       int
	sortedChildren []trieChild
}

func newTrieNode() *trieNode {
	return &trieNode{
		termID:   -1,
		loudsPos: -1,
	}
}

func (n *trieNode) insertUTF16(u16 []uint16) {
	cur := n
	for _, ch := range u16 {
		if cur.children == nil {
			cur.children = make(map[uint16]*trieNode)
		}
		next := cur.children[ch]
		if next == nil {
			next = newTrieNode()
			cur.children[ch] = next
		}
		cur = next
	}
	cur.isLeaf = true
}

func (n *trieNode) sortChildrenLexicographically() {
	if len(n.children) == 0 {
		return
	}
	n.sortedChildren = make([]trieChild, 0, len(n.children))
	for ch, child := range n.children {
		n.sortedChildren = append(n.sortedChildren, trieChild{ch: ch, node: child})
	}
	sort.Slice(n.sortedChildren, func(i, j int) bool {
		return n.sortedChildren[i].ch < n.sortedChildren[j].ch
	})
	for _, c := range n.sortedChildren {
		c.node.sortChildrenLexicographically()
	}
}

type loudsData struct {
	lbs     bitSet
	isLeaf  bitSet
	labels  []uint16
	termIDs []int32
}

func buildWordLoudsUTF16(root *trieNode) loudsData {
	var lbs, isLeaf bitSet
	labels := make([]uint16, 2, 1024)
	lbs.set(0)
	labels[0] = ' '
	labels[1] = ' '
	bitPos := 2

	queue := make([]*trieNode, 0, 1024)
	queue = append(queue, root)
	for head := 0; head < len(queue); head++ {
		node := queue[head]
		for _, c := range node.sortedChildren {
			lbs.set(bitPos)
			if c.node.isLeaf {
				isLeaf.set(bitPos)
			}
			c.node.loudsPos = bitPos
			labels = append(labels, c.ch)
			bitPos++
			queue = append(queue, c.node)
		}
		bitPos++
	}
	return loudsData{lbs: lbs, isLeaf: isLeaf, labels: labels}
}

func collectLeafPositionsUTF16(node *trieNode, buf []uint16, out map[string]int32) {
	if node.isLeaf {
		out[string(utf16.Decode(buf))] = int32(node.loudsPos)
	}
	for _, c := range node.sortedChildren {
		buf = append(buf, c.ch)
		collectLeafPositionsUTF16(c.node, buf, out)
		buf = buf[:len(buf)-1]
	}
}

func buildReadingLoudsUTF16(
	root *trieNode,
	byReading map[string][]dictEntry,
) (loudsData, [][]dictEntry, error) {
	var lbs, isLeaf bitSet
	labels := make([]uint16, 2, len(byReading)*4)
	termIDs := make([]int32, 0, len(byReading))
	tokensByTermID := make([][]dictEntry, 0, len(byReading))

	lbs.set(0)
	labels[0] = ' '
	labels[1] = ' '
	bitPos := 2

	type queueItem struct {
		node *trieNode
		path []uint16
	}
	queue := make([]queueItem, 0, len(byReading)*2)
	queue = append(queue, queueItem{node: root, path: nil})

	for head := 0; head < len(queue); head++ {
		item := queue[head]
		for _, c := range item.node.sortedChildren {
			childPath := make([]uint16, len(item.path)+1)
			copy(childPath, item.path)
			childPath[len(item.path)] = c.ch
			lbs.set(bitPos)
			if c.node.isLeaf {
				isLeaf.set(bitPos)
				readingStr := string(utf16.Decode(childPath))
				entries := byReading[readingStr]
				if len(entries) == 0 {
					return loudsData{}, nil, fmt.Errorf("missing entries for leaf reading %q", readingStr)
				}
				tokensByTermID = append(tokensByTermID, entries)
				termID := int32(len(tokensByTermID)) // 1-based
				c.node.termID = termID
				termIDs = append(termIDs, termID)
			}
			c.node.loudsPos = bitPos
			labels = append(labels, c.ch)
			bitPos++
			queue = append(queue, queueItem{node: c.node, path: childPath})
		}
		bitPos++
	}

	return loudsData{lbs: lbs, isLeaf: isLeaf, labels: labels, termIDs: termIDs}, tokensByTermID, nil
}

// hiraToKata matches Jasmine's Kotlin helper (ぁ..ゖ -> +0x60).
func hiraToKata(s string) string {
	runes := []rune(s)
	for i, r := range runes {
		if r >= 'ぁ' && r <= 'ゖ' {
			runes[i] = r + 0x60
		}
	}
	return string(runes)
}

// nodeIDWithoutTrie returns -2 if tango == yomi, -1 if tango == hiraToKata(yomi), else 0 (false).
func nodeIDWithoutTrie(yomi, tango string) (int32, bool) {
	if tango == yomi {
		return -2, true
	}
	if tango == hiraToKata(yomi) {
		return -1, true
	}
	return 0, false
}

// decodeWordLoudsLetter mirrors Jasmine's LOUDS.getLetter(nodeIndex, succinctBitVector).
func decodeWordLoudsLetter(lbs *bitSet, labels []uint16, nodeIndex int) (string, error) {
	var rev []uint16
	cur := nodeIndex
	for steps := 0; steps < 1024; steps++ {
		nodeID := lbs.rank1(cur)
		if nodeID < 0 || nodeID >= len(labels) {
			return "", fmt.Errorf("invalid nodeID %d at bitPos %d", nodeID, cur)
		}
		if nodeID <= 1 {
			for i, j := 0, len(rev)-1; i < j; i, j = i+1, j-1 {
				rev[i], rev[j] = rev[j], rev[i]
			}
			return string(utf16.Decode(rev)), nil
		}
		rev = append(rev, labels[nodeID])
		cur = lbs.select1(lbs.rank0(cur))
		if cur < 0 {
			return "", fmt.Errorf("select1 failed while walking up LOUDS from %d", nodeIndex)
		}
	}
	return "", fmt.Errorf("loop limit exceeded while decoding nodeIndex=%d", nodeIndex)
}

// lookupReadingNodeIndex traverses LOUDSWithTermId from root (pos=0) for UTF-16 string s.
func lookupReadingNodeIndex(lbs *bitSet, labels []uint16, s string) int {
	u16 := utf16.Encode([]rune(s))
	pos := 0
	for _, target := range u16 {
		child := lbs.select0(lbs.rank1(pos)) + 1
		if child <= 0 || !lbs.get(child) {
			return -1
		}
		found := -1
		for lbs.get(child) {
			lblIdx := lbs.rank1(child)
			if lblIdx < len(labels) && labels[lblIdx] == target {
				found = child
				break
			}
			child++
		}
		if found < 0 {
			return -1
		}
		pos = found
	}
	return pos
}
