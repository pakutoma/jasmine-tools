package main

import (
	"fmt"
	"math"
	"sort"
)

type wordEntry struct {
	reading     string
	surface     string
	cost        int16
	totalCount  uint64
	midExactCnt uint64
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

func (b *bitSet) trimmedWords() []uint64 {
	end := len(b.words)
	for end > 0 && b.words[end-1] == 0 {
		end--
	}
	return b.words[:end]
}

type trieChild struct {
	ch   uint16
	node *trieNode
}

type trieNode struct {
	children       map[uint16]*trieNode
	isLeaf         bool
	termID         int32
	minSubtreeCost int
	loudsPos       int
	sortedChildren []trieChild
}

func newTrieNode() *trieNode {
	return &trieNode{
		minSubtreeCost: math.MaxInt,
		termID:         -1,
		loudsPos:       -1,
	}
}

func (n *trieNode) insert(s string, cost int) {
	cur := n
	if cost < cur.minSubtreeCost {
		cur.minSubtreeCost = cost
	}
	for i := 0; i < len(s); i++ {
		ch := uint16(s[i])
		if cur.children == nil {
			cur.children = make(map[uint16]*trieNode)
		}
		next := cur.children[ch]
		if next == nil {
			next = newTrieNode()
			cur.children[ch] = next
		}
		cur = next
		if cost < cur.minSubtreeCost {
			cur.minSubtreeCost = cost
		}
	}
	cur.isLeaf = true
}

func (n *trieNode) sortChildrenByCost() {
	if len(n.children) == 0 {
		return
	}
	n.sortedChildren = make([]trieChild, 0, len(n.children))
	for ch, child := range n.children {
		n.sortedChildren = append(n.sortedChildren, trieChild{ch: ch, node: child})
	}
	sort.Slice(n.sortedChildren, func(i, j int) bool {
		ci, cj := n.sortedChildren[i].node.minSubtreeCost, n.sortedChildren[j].node.minSubtreeCost
		if ci != cj {
			return ci < cj
		}
		return n.sortedChildren[i].ch < n.sortedChildren[j].ch
	})
	for _, c := range n.sortedChildren {
		c.node.sortChildrenByCost()
	}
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

func buildWordLouds(root *trieNode) loudsData {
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

func collectLeafPositions(node *trieNode, buf []byte, out map[string]int32) {
	if node.isLeaf {
		out[string(buf)] = int32(node.loudsPos)
	}
	for _, c := range node.sortedChildren {
		buf = append(buf, byte(c.ch))
		collectLeafPositions(c.node, buf, out)
		buf = buf[:len(buf)-1]
	}
}

func buildReadingLouds(
	root *trieNode,
	byReading map[string][]wordEntry,
) (loudsData, [][]wordEntry, error) {
	var lbs, isLeaf bitSet
	labels := make([]uint16, 2, len(byReading)*4)
	termIDs := make([]int32, 0, len(byReading))
	tokensByTermID := make([][]wordEntry, 0, len(byReading))

	lbs.set(0)
	labels[0] = ' '
	labels[1] = ' '
	bitPos := 2

	type queueItem struct {
		node *trieNode
		path string
	}
	queue := make([]queueItem, 0, len(byReading)*2)
	queue = append(queue, queueItem{node: root, path: ""})

	for head := 0; head < len(queue); head++ {
		item := queue[head]
		for _, c := range item.node.sortedChildren {
			childPath := item.path + string(byte(c.ch))
			lbs.set(bitPos)
			if c.node.isLeaf {
				isLeaf.set(bitPos)
				entries := byReading[childPath]
				if len(entries) == 0 {
					return loudsData{}, nil, fmt.Errorf("missing entries for leaf reading %q", childPath)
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
