package main

import (
	"bufio"
	"encoding/binary"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

const (
	revMaxLen         = 32
	revRunCost        = int64(5000)
	revUnknownCost    = int64(15000)
	connMatrixSize    = 2672
	revVocabHashSlots = 1 << 22 // 4,194,304 スロット (負荷率 ~49%, 16 MiB ポインタなし)
)

type revTrieEdge struct {
	r    rune
	node int32
}

type revTrieNode struct {
	edgeStart int32
	edgeLen   int32
	entStart  int32
	entLen    int32
}

type revEntryMeta struct {
	surfOff   uint32
	yomiOff   uint32
	surfLen   uint16
	yomiLen   uint16
	lid       int16
	rid       int16
	cost      int32
	vocabID   int32
	cwordHash uint64
	isCword   bool
}

type revEngine struct {
	maxLen   int
	nounLid  int16
	nounRid  int16
	numLid   int16
	numRid   int16
	conn     []int32
	connSize int

	textBlob []byte
	entries  []revEntryMeta
	nodes    []revTrieNode
	edges    []revTrieEdge
	rootBMP  [65536]int32 // -1 なら遷移なし
	rootSMP  []revTrieEdge

	vocabBlob         []byte
	vocabOffs         []uint32
	vocabHash         []int32
	unkVocabID        int32
	xVocabID          int32
	zeroVocabIDs      [513]int32
	singleCharVocabID [65536]int32

	charKeep []byte
}

func fnv32Bytes(b []byte) uint32 {
	h := uint32(0x811C9DC5)
	for _, c := range b {
		h = (h ^ uint32(c)) * 0x01000193
	}
	return h
}

func (eng *revEngine) lookupVocabBytes(b []byte) (int32, bool) {
	slot := int(fnv32Bytes(b)) & (revVocabHashSlots - 1)
	for {
		id := eng.vocabHash[slot]
		if id < 0 {
			return 0, false
		}
		if string(eng.vocabBlob[eng.vocabOffs[id]:eng.vocabOffs[id+1]]) == string(b) {
			return id, true
		}
		slot = (slot + 1) & (revVocabHashSlots - 1)
	}
}

type trieBuildNode struct {
	children map[rune]int32
	entStart int32
	entLen   int32
}

func loadFixedVocabWords(path string) []string {
	f, err := os.Open(path)
	check(err)
	defer f.Close()
	var words []string
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	for sc.Scan() {
		words = append(words, sc.Text())
	}
	check(sc.Err())
	return words
}

func loadFixedVocab(path string) ([]string, map[string]int32) {
	words := loadFixedVocabWords(path)
	idx := make(map[string]int32, len(words))
	for i, w := range words {
		idx[w] = int32(i)
	}
	return words, idx
}

func newRevEngine(dictPath, connPath, charKeepPath, vocabPath string) *revEngine {
	t0 := time.Now()
	dict := loadRevDictBin(dictPath)
	conn := loadConnBin(connPath, connMatrixSize)
	charKeep := loadCharKeep(charKeepPath)
	words := loadFixedVocabWords(vocabPath)

	var vBlob []byte
	vOffs := make([]uint32, len(words)+1)
	vHash := make([]int32, revVocabHashSlots)
	for i := range vHash {
		vHash[i] = -1
	}
	for i, w := range words {
		vOffs[i] = uint32(len(vBlob))
		vBlob = append(vBlob, w...)
	}
	vOffs[len(words)] = uint32(len(vBlob))
	for i, w := range words {
		wb := vBlob[vOffs[i]:vOffs[i+1]]
		slot := int(fnv32Bytes(wb)) & (revVocabHashSlots - 1)
		for vHash[slot] >= 0 {
			exID := vHash[slot]
			if string(vBlob[vOffs[exID]:vOffs[exID+1]]) == w {
				break
			}
			slot = (slot + 1) & (revVocabHashSlots - 1)
		}
		vHash[slot] = int32(i)
	}

	eng := &revEngine{
		maxLen:    dict.maxLen,
		nounLid:   dict.entries[dict.nounIdx].lid,
		nounRid:   dict.entries[dict.nounIdx].rid,
		numLid:    dict.entries[dict.numIdx].lid,
		numRid:    dict.entries[dict.numIdx].rid,
		conn:      conn,
		connSize:  connMatrixSize,
		vocabBlob: vBlob,
		vocabOffs: vOffs,
		vocabHash: vHash,
		charKeep:  charKeep,
	}

	var ok bool
	eng.unkVocabID, ok = eng.lookupVocabBytes([]byte("<UNK>"))
	if !ok {
		panic("<UNK> missing in fixed_vocab")
	}
	eng.xVocabID, ok = eng.lookupVocabBytes([]byte("<X>"))
	if !ok {
		panic("<X> missing in fixed_vocab")
	}
	var zBuf [512]byte
	for i := range zBuf {
		zBuf[i] = '0'
	}
	for L := 1; L <= 512; L++ {
		id, ok := eng.lookupVocabBytes(zBuf[:L])
		if !ok {
			panic("zero string missing in fixed_vocab")
		}
		eng.zeroVocabIDs[L] = id
	}
	var rBuf [4]byte
	for cp := 0; cp <= 0xFFFF; cp++ {
		if cp >= 0xD800 && cp <= 0xDFFF {
			eng.singleCharVocabID[cp] = eng.unkVocabID
			continue
		}
		rw := utf8.EncodeRune(rBuf[:], rune(cp))
		if id, ok := eng.lookupVocabBytes(rBuf[:rw]); ok {
			eng.singleCharVocabID[cp] = id
		} else {
			eng.singleCharVocabID[cp] = eng.unkVocabID
		}
	}

	// entries と textBlob を構築しつつ静的 Trie を組み立てる (entries は surf 昇順、完全ポインタレス)
	nEnt := len(dict.entries)
	eng.entries = make([]revEntryMeta, nEnt)
	textBlob := make([]byte, 0, nEnt*16)
	bNodes := make([]trieBuildNode, 1, 2_500_000)

	i := 0
	for i < nEnt {
		s := dict.entries[i].surf
		j := i + 1
		for j < nEnt && dict.entries[j].surf == s {
			j++
		}
		if len(s) > 65535 {
			panic("dict surf too long")
		}
		sOff := uint32(len(textBlob))
		textBlob = append(textBlob, s...)
		sLen := uint16(len(s))

		nc := numClass(s)
		vid, ok := eng.lookupVocabBytes([]byte(nc))
		if !ok {
			vid = eng.unkVocabID
		}
		cw := normWord(s)
		isCW := isContentCword(cw)
		var cwH uint64
		if isCW {
			cwH = tokHash(cw)
		}
		for k := i; k < j; k++ {
			e := &dict.entries[k]
			if len(e.yomi) > 65535 {
				panic("dict yomi too long")
			}
			yOff := uint32(len(textBlob))
			textBlob = append(textBlob, e.yomi...)
			eng.entries[k] = revEntryMeta{
				surfOff:   sOff,
				yomiOff:   yOff,
				surfLen:   sLen,
				yomiLen:   uint16(len(e.yomi)),
				lid:       e.lid,
				rid:       e.rid,
				cost:      e.cost,
				vocabID:   vid,
				cwordHash: cwH,
				isCword:   isCW,
			}
		}

		// Trie 挿入
		cur := int32(0)
		for _, r := range s {
			ch := bNodes[cur].children
			if ch == nil {
				ch = make(map[rune]int32, 2)
				bNodes[cur].children = ch
			}
			nxt, exists := ch[r]
			if !exists {
				nxt = int32(len(bNodes))
				bNodes = append(bNodes, trieBuildNode{})
				ch[r] = nxt
			}
			cur = nxt
		}
		bNodes[cur].entStart = int32(i)
		bNodes[cur].entLen = int32(j - i)
		i = j
	}
	eng.textBlob = textBlob

	// 静的フラット Trie へ変換
	for cp := range eng.rootBMP {
		eng.rootBMP[cp] = -1
	}
	eng.nodes = make([]revTrieNode, len(bNodes))
	eng.edges = make([]revTrieEdge, 0, len(bNodes))

	for r, nxt := range bNodes[0].children {
		if r >= 0 && r <= 0xFFFF {
			eng.rootBMP[r] = nxt
		} else {
			eng.rootSMP = append(eng.rootSMP, revTrieEdge{r: r, node: nxt})
		}
	}
	sort.Slice(eng.rootSMP, func(a, b int) bool { return eng.rootSMP[a].r < eng.rootSMP[b].r })
	eng.nodes[0] = revTrieNode{
		entStart: bNodes[0].entStart,
		entLen:   bNodes[0].entLen,
	}

	var tmpEdges []revTrieEdge
	for ni := 1; ni < len(bNodes); ni++ {
		bn := &bNodes[ni]
		edgeStart := int32(len(eng.edges))
		if len(bn.children) > 0 {
			tmpEdges = tmpEdges[:0]
			for r, nxt := range bn.children {
				tmpEdges = append(tmpEdges, revTrieEdge{r: r, node: nxt})
			}
			if len(tmpEdges) > 1 {
				sort.Slice(tmpEdges, func(a, b int) bool { return tmpEdges[a].r < tmpEdges[b].r })
			}
			eng.edges = append(eng.edges, tmpEdges...)
		}
		eng.nodes[ni] = revTrieNode{
			edgeStart: edgeStart,
			edgeLen:   int32(len(bn.children)),
			entStart:  bn.entStart,
			entLen:    bn.entLen,
		}
	}
	fmt.Printf("revEngine loaded in %.2fs: entries=%d trieNodes=%d edges=%d\n",
		time.Since(t0).Seconds(), len(eng.entries), len(eng.nodes), len(eng.edges))
	return eng
}

func (eng *revEngine) step(node int32, r rune) int32 {
	if node == 0 {
		if r >= 0 && r <= 0xFFFF {
			return eng.rootBMP[r]
		}
		smp := eng.rootSMP
		lo, hi := 0, len(smp)
		for lo < hi {
			m := int(uint(lo+hi) >> 1)
			if smp[m].r < r {
				lo = m + 1
			} else {
				hi = m
			}
		}
		if lo < len(smp) && smp[lo].r == r {
			return smp[lo].node
		}
		return -1
	}
	nd := &eng.nodes[node]
	n := int(nd.edgeLen)
	if n == 0 {
		return -1
	}
	es := eng.edges[nd.edgeStart : nd.edgeStart+nd.edgeLen]
	if n <= 8 {
		for i := 0; i < n; i++ {
			if es[i].r == r {
				return es[i].node
			}
			if es[i].r > r {
				return -1
			}
		}
		return -1
	}
	lo, hi := 0, n
	for lo < hi {
		m := int(uint(lo+hi) >> 1)
		if es[m].r < r {
			lo = m + 1
		} else {
			hi = m
		}
	}
	if lo < n && es[lo].r == r {
		return es[lo].node
	}
	return -1
}

type candNode struct {
	end      int16
	kind     uint8 // 0=normal/unk, 1=digit/kanji, 2=<X>
	entIdx   int32 // >=0 なら辞書エントリ、-1 なら非辞書 (digit run / <X> / unk 1ch)
	lid      int16
	rid      int16
	cost     int32
	start    int16
	nextBySt int32
}

type dpNode struct {
	start    int16
	end      int16
	kind     uint8
	dead     bool
	entIdx   int32
	lid      int16
	rid      int16
	bestCost int64
	backIdx  int32
	nextEnd  int32
}

type prevEntry struct {
	idx  int32
	rid  int16
	cost int64
	dead bool
}

type revToken struct {
	start  int16
	end    int16
	kind   uint8
	entIdx int32 // >=0 なら辞書エントリ、-1 なら非辞書
}

type revWorker struct {
	eng *revEngine

	byStartHead []int32
	byStartTail []int32
	cands       []candNode

	endHead []int32
	endTail []int32
	dp      []dpNode

	stamp        uint32
	ridStamp     [connMatrixSize]uint32
	ridSlot      [connMatrixSize]int32
	lidStamp     [connMatrixSize]uint32
	lidBestCost  [connMatrixSize]int64
	lidBestArg   [connMatrixSize]int32
	prevs        []prevEntry
	revToks      []revToken
	outToks      []revToken
}

func newRevWorker(eng *revEngine) *revWorker {
	return &revWorker{
		eng:         eng,
		byStartHead: make([]int32, 600),
		byStartTail: make([]int32, 600),
		cands:       make([]candNode, 0, 4096),
		endHead:     make([]int32, 600),
		endTail:     make([]int32, 600),
		dp:          make([]dpNode, 0, 4096),
		prevs:       make([]prevEntry, 0, 128),
		revToks:     make([]revToken, 0, 256),
		outToks:     make([]revToken, 0, 256),
	}
}

func (w *revWorker) ensureLen(n int) {
	if n+1 > len(w.byStartHead) {
		sz := n + 64
		w.byStartHead = make([]int32, sz)
		w.byStartTail = make([]int32, sz)
		w.endHead = make([]int32, sz)
		w.endTail = make([]int32, sz)
	}
}

func (w *revWorker) addCand(start, end int, kind uint8, entIdx int32, lid, rid int16, cost int32) {
	idx := int32(len(w.cands))
	w.cands = append(w.cands, candNode{
		start:    int16(start),
		end:      int16(end),
		kind:     kind,
		entIdx:   entIdx,
		lid:      lid,
		rid:      rid,
		cost:     cost,
		nextBySt: -1,
	})
	if w.byStartHead[start] == -1 {
		w.byStartHead[start] = idx
	} else {
		w.cands[w.byStartTail[start]].nextBySt = idx
	}
	w.byStartTail[start] = idx
}

func (w *revWorker) segment(runes []rune) []revToken {
	n := len(runes)
	w.outToks = w.outToks[:0]
	if n == 0 {
		return w.outToks
	}
	w.ensureLen(n)
	for i := 0; i <= n; i++ {
		w.byStartHead[i] = -1
		w.endHead[i] = -1
	}
	w.cands = w.cands[:0]
	w.dp = w.dp[:0]

	eng := w.eng
	maxLen := eng.maxLen

	// 1. 格子候補の構築 (KkcReverseConvertTest と完全同一順序)
	for i := 0; i < n; i++ {
		c := runes[i]
		if isRevDigit(c) {
			j := i
			for j < n && isRevDigit(runes[j]) {
				j++
			}
			w.addCand(i, j, 1, -1, eng.numLid, eng.numRid, int32(revRunCost))
			if kj, ok := toKanjiNumber(runes[i:j]); ok {
				cur := int32(0)
				for _, kr := range kj {
					cur = eng.step(cur, kr)
					if cur < 0 {
						break
					}
				}
				if cur >= 0 {
					lim := j + maxLen
					if lim > n {
						lim = n
					}
					for k := j; k < lim; k++ {
						cur = eng.step(cur, runes[k])
						if cur < 0 {
							break
						}
						nd := &eng.nodes[cur]
						if nd.entLen > 0 {
							es, el := nd.entStart, nd.entLen
							for x := es; x < es+el; x++ {
								e := &eng.entries[x]
								w.addCand(i, k+1, 1, x, e.lid, e.rid, e.cost)
							}
						}
					}
				}
			}
		} else if isRevLatin(c) {
			j := i + 1
			for j < n && (isRevLatin(runes[j]) || isRevDigit(runes[j])) {
				j++
			}
			w.addCand(i, j, 2, -1, eng.nounLid, eng.nounRid, int32(revRunCost))
		}
		if !isRevDigit(c) && !isRevLatin(c) {
			found := false
			cur := int32(0)
			lim := i + maxLen
			if lim > n {
				lim = n
			}
			for k := i; k < lim; k++ {
				cur = eng.step(cur, runes[k])
				if cur < 0 {
					break
				}
				nd := &eng.nodes[cur]
				if nd.entLen > 0 {
					es, el := nd.entStart, nd.entLen
					for x := es; x < es+el; x++ {
						e := &eng.entries[x]
						w.addCand(i, k+1, 0, x, e.lid, e.rid, e.cost)
					}
					if k == i {
						found = true
					}
				}
			}
			if !found {
				w.addCand(i, i+1, 0, -1, eng.nounLid, eng.nounRid, int32(revUnknownCost))
			}
		}
	}

	// 2. 前向き Viterbi (rid 縮約 + lid メモ化、タイブレーク完全一致)
	conn := eng.conn
	cSize := eng.connSize
	for s := 0; s < n; s++ {
		if s > 0 && w.endHead[s] == -1 {
			continue
		}
		w.stamp++
		if w.stamp == 0 {
			w.ridStamp = [connMatrixSize]uint32{}
			w.lidStamp = [connMatrixSize]uint32{}
			w.stamp = 1
		}
		curStamp := w.stamp

		if s > 0 {
			w.prevs = w.prevs[:0]
			hasDead := false
			for p := w.endHead[s]; p != -1; p = w.dp[p].nextEnd {
				dpP := &w.dp[p]
				rid := dpP.rid
				if w.ridStamp[rid] != curStamp {
					w.ridStamp[rid] = curStamp
					w.ridSlot[rid] = int32(len(w.prevs))
					w.prevs = append(w.prevs, prevEntry{idx: p, rid: rid, cost: dpP.bestCost})
				} else {
					slot := w.ridSlot[rid]
					if dpP.bestCost < w.prevs[slot].cost {
						w.prevs[slot].dead = true
						hasDead = true
						w.ridSlot[rid] = int32(len(w.prevs))
						w.prevs = append(w.prevs, prevEntry{idx: p, rid: rid, cost: dpP.bestCost})
					}
				}
			}
			if hasDead {
				live := w.prevs[:0]
				for _, pe := range w.prevs {
					if !pe.dead {
						live = append(live, pe)
					}
				}
				w.prevs = live
			}
		}

		for ci := w.byStartHead[s]; ci != -1; ci = w.cands[ci].nextBySt {
			cn := &w.cands[ci]
			var best int64
			var arg int32
			if s == 0 {
				best = int64(conn[int(cn.lid)]) // conn(0, cn.lid)
				arg = -1
			} else {
				lid := int(cn.lid)
				if w.lidStamp[lid] == curStamp {
					best = w.lidBestCost[lid]
					arg = w.lidBestArg[lid]
				} else {
					best = math.MaxInt64
					arg = -1
					for _, pe := range w.prevs {
						c := pe.cost + int64(conn[int(pe.rid)*cSize+lid])
						if c < best {
							best = c
							arg = pe.idx
						}
					}
					w.lidStamp[lid] = curStamp
					w.lidBestCost[lid] = best
					w.lidBestArg[lid] = arg
				}
			}
			dpIdx := int32(len(w.dp))
			w.dp = append(w.dp, dpNode{
				start:    cn.start,
				end:      cn.end,
				kind:     cn.kind,
				entIdx:   cn.entIdx,
				lid:      cn.lid,
				rid:      cn.rid,
				bestCost: best + int64(cn.cost),
				backIdx:  arg,
				nextEnd:  -1,
			})
			e := int(cn.end)
			if w.endHead[e] == -1 {
				w.endHead[e] = dpIdx
			} else {
				w.dp[w.endTail[e]].nextEnd = dpIdx
			}
			w.endTail[e] = dpIdx
		}
	}

	// 3. EOS 選択とバックトレース
	last := int32(-1)
	bestEnd := int64(math.MaxInt64)
	for p := w.endHead[n]; p != -1; p = w.dp[p].nextEnd {
		dpP := &w.dp[p]
		c := dpP.bestCost + int64(conn[int(dpP.rid)*cSize]) // conn(rid, 0)
		if c < bestEnd {
			bestEnd = c
			last = p
		}
	}
	w.revToks = w.revToks[:0]
	for cur := last; cur != -1; cur = w.dp[cur].backIdx {
		dpC := &w.dp[cur]
		w.revToks = append(w.revToks, revToken{
			start:  dpC.start,
			end:    dpC.end,
			kind:   dpC.kind,
			entIdx: dpC.entIdx,
		})
	}
	for i := len(w.revToks) - 1; i >= 0; i-- {
		w.outToks = append(w.outToks, w.revToks[i])
	}
	return w.outToks
}

func (w *revWorker) formatGoldLine(id, text string, runes []rune, toks []revToken) string {
	var b strings.Builder
	b.Grow(len(id) + len(text)*3 + 16)
	b.WriteString(id)
	b.WriteString("\t\t")
	b.WriteString(text)
	b.WriteByte('\t')
	for idx, tk := range toks {
		if idx > 0 {
			b.WriteByte(0x1e)
		}
		b.WriteString("0\x1f0\x1f0\x1f0\x1f0\x1f")
		switch {
		case tk.kind == 2:
			b.WriteString("<X>")
		case tk.entIdx >= 0 && tk.kind == 0:
			e := &w.eng.entries[tk.entIdx]
			b.Write(w.eng.textBlob[e.surfOff : e.surfOff+uint32(e.surfLen)])
		default:
			for r := tk.start; r < tk.end; r++ {
				b.WriteRune(runes[r])
			}
		}
		b.WriteByte(0x1f)
		b.WriteByte('0' + tk.kind)
		b.WriteByte(0x1f)
		if tk.entIdx >= 0 {
			e := &w.eng.entries[tk.entIdx]
			b.Write(w.eng.textBlob[e.yomiOff : e.yomiOff+uint32(e.yomiLen)])
		}
	}
	return b.String()
}

// ---------------------------------------------------------------- 文分割 & 正規化 (kkc_nat_sentences.py と完全一致)

func splitAndNormalizeDoc(doc string, charKeep []byte, normBuf []rune, emit func(sentIdx int, runes []rune)) {
	segStart := 0
	sentIdx := 0
	processSeg := func(seg string) {
		idx := sentIdx
		sentIdx++
		// strip leading spaces
		a := 0
		for a < len(seg) {
			r, sz := utf8.DecodeRuneInString(seg[a:])
			if r >= 0 && int(r) < len(charKeep) && (charKeep[r]&1) != 0 {
				a += sz
			} else {
				break
			}
		}
		// strip trailing spaces
		b := len(seg)
		for b > a {
			r, sz := utf8.DecodeLastRuneInString(seg[a:b])
			if r >= 0 && int(r) < len(charKeep) && (charKeep[r]&1) != 0 {
				b -= sz
			} else {
				break
			}
		}
		if a >= b {
			return
		}
		trimmed := seg[a:b]
		runeCnt := 0
		hasJA := false
		normBuf = normBuf[:0]
		for _, r := range trimmed {
			runeCnt++
			if runeCnt > 512 {
				return
			}
			var fl byte
			if r >= 0 && int(r) < len(charKeep) {
				fl = charKeep[r]
			}
			if (fl & 4) != 0 {
				hasJA = true
			}
			if (fl & 3) == 0 { // !isspace && !drop_ps
				normBuf = append(normBuf, r)
			}
		}
		if !hasJA || len(normBuf) == 0 {
			return
		}
		emit(idx, normBuf)
	}

	for pos := 0; pos < len(doc); {
		r, sz := utf8.DecodeRuneInString(doc[pos:])
		if r == '\n' {
			processSeg(doc[segStart:pos])
			segStart = pos + sz
		} else if r == '。' || r == '！' || r == '？' || r == '!' || r == '?' {
			processSeg(doc[segStart : pos+sz])
			segStart = pos + sz
		}
		pos += sz
	}
	processSeg(doc[segStart:])
}

func splitAndNormalizeDocBytes(doc []byte, charKeep []byte, normBuf []rune, emit func(sentIdx int, runes []rune)) {
	segStart := 0
	sentIdx := 0
	processSeg := func(seg []byte) {
		idx := sentIdx
		sentIdx++
		a := 0
		for a < len(seg) {
			b0 := seg[a]
			if b0 < 0x80 {
				if (charKeep[b0] & 1) != 0 {
					a++
					continue
				}
				break
			}
			r, sz := utf8.DecodeRune(seg[a:])
			if r >= 0 && int(r) < len(charKeep) && (charKeep[r]&1) != 0 {
				a += sz
			} else {
				break
			}
		}
		b := len(seg)
		for b > a {
			bLast := seg[b-1]
			if bLast < 0x80 {
				if (charKeep[bLast] & 1) != 0 {
					b--
					continue
				}
				break
			}
			r, sz := utf8.DecodeLastRune(seg[a:b])
			if r >= 0 && int(r) < len(charKeep) && (charKeep[r]&1) != 0 {
				b -= sz
			} else {
				break
			}
		}
		if a >= b {
			return
		}
		trimmed := seg[a:b]
		runeCnt := 0
		hasJA := false
		normBuf = normBuf[:0]
		for p := 0; p < len(trimmed); {
			b0 := trimmed[p]
			var r rune
			var sz int
			if b0 < 0x80 {
				r = rune(b0)
				sz = 1
			} else {
				r, sz = utf8.DecodeRune(trimmed[p:])
			}
			p += sz
			runeCnt++
			if runeCnt > 512 {
				return
			}
			var fl byte
			if r >= 0 && int(r) < len(charKeep) {
				fl = charKeep[r]
			}
			if (fl & 4) != 0 {
				hasJA = true
			}
			if (fl & 3) == 0 {
				normBuf = append(normBuf, r)
			}
		}
		if !hasJA || len(normBuf) == 0 {
			return
		}
		emit(idx, normBuf)
	}

	for pos := 0; pos < len(doc); {
		b0 := doc[pos]
		if b0 < 0x80 {
			if b0 == '\n' {
				processSeg(doc[segStart:pos])
				segStart = pos + 1
			} else if b0 == '!' || b0 == '?' {
				processSeg(doc[segStart : pos+1])
				segStart = pos + 1
			}
			pos++
			continue
		}
		r, sz := utf8.DecodeRune(doc[pos:])
		if r == '。' || r == '！' || r == '？' {
			processSeg(doc[segStart : pos+sz])
			segStart = pos + sz
		}
		pos += sz
	}
	processSeg(doc[segStart:])
}

// ---------------------------------------------------------------- パリティテストコマンド (Step 1-3)

func cmdRevParity(args []string) {
	fs := flag.NewFlagSet("rev-parity", flag.ExitOnError)
	assets := defaultAssetsDir()
	dictPath := fs.String("dict", filepath.Join(assets, "rev_dict.bin"), "rev_dict.bin")
	connPath := fs.String("conn", filepath.Join(assets, "connection.bin"), "connection.bin")
	charKeepPath := fs.String("charkeep", filepath.Join(assets, "char_keep.bin"), "char_keep.bin")
	vocabPath := fs.String("vocab", filepath.Join(assets, "fixed_vocab.txt"), "fixed_vocab.txt")
	inPath := fs.String("in", filepath.Join(assets, "parity_in.tsv"), "parity_in.tsv")
	ktPath := fs.String("kt", filepath.Join(assets, "parity_gold_kt.tsv"), "parity_gold_kt.tsv")
	parquet0 := fs.String("parquet", "", "optional sample parquet (e.g. 000_00000.parquet)")
	pyDocsPath := fs.String("pydocs", filepath.Join(assets, "py_norm_10k_docs.tsv"), "py_norm_10k_docs.tsv")
	pythonExe := fs.String("python", defaultPythonExe(), "Python executable")
	streamPy := fs.String("stream-py", defaultStreamPy(), "stream_parquet.py path")
	threads := fs.Int("threads", 12, "worker threads")
	check(fs.Parse(args))

	eng := newRevEngine(*dictPath, *connPath, *charKeepPath, *vocabPath)

	// 1. 逆変換パリティ (10万文)
	type inRow struct {
		id, text string
	}
	var rows []inRow
	{
		f, err := os.Open(*inPath)
		check(err)
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<24)
		for sc.Scan() {
			line := sc.Text()
			id, text, ok := strings.Cut(line, "\t")
			if !ok {
				panic("bad line in parity_in")
			}
			rows = append(rows, inRow{id, text})
		}
		check(sc.Err())
		f.Close()
	}

	t0 := time.Now()
	gotLines := make([]string, len(rows))
	var wg sync.WaitGroup
	per := (len(rows) + *threads - 1) / *threads
	for t := 0; t < *threads; t++ {
		a := t * per
		b := min(len(rows), a+per)
		if a >= b {
			break
		}
		wg.Add(1)
		go func(a, b int) {
			defer wg.Done()
			rw := newRevWorker(eng)
			var rbuf []rune
			for i := a; i < b; i++ {
				rbuf = rbuf[:0]
				for _, r := range rows[i].text {
					rbuf = append(rbuf, r)
				}
				toks := rw.segment(rbuf)
				gotLines[i] = rw.formatGoldLine(rows[i].id, rows[i].text, rbuf, toks)
			}
		}(a, b)
	}
	wg.Wait()
	elapsed := time.Since(t0).Seconds()
	fmt.Printf("Go rev converted %d sentences in %.3fs (%.1fK sents/s)\n", len(rows), elapsed, float64(len(rows))/1000/elapsed)

	ktFile, err := os.Open(*ktPath)
	check(err)
	defer ktFile.Close()
	sc := bufio.NewScanner(ktFile)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	mismatches := 0
	idx := 0
	for sc.Scan() {
		ktLine := sc.Text()
		if gotLines[idx] != ktLine {
			if mismatches < 10 {
				fmt.Printf("MISMATCH at %d (%s):\n  GO: %s\n  KT: %s\n", idx, rows[idx].id, gotLines[idx], ktLine)
			}
			mismatches++
		}
		idx++
	}
	check(sc.Err())
	if idx != len(rows) {
		panic(fmt.Sprintf("line count mismatch: kt=%d go=%d", idx, len(rows)))
	}
	fmt.Printf("REV PARITY: checked=%d mismatches=%d\n", idx, mismatches)
	if mismatches != 0 {
		os.Exit(1)
	}

	// 2. stream_parquet.py + Go splitAndNormalizeDoc パリティ (10,000文書)
	if *pyDocsPath != "" && *parquet0 != "" {
		cmd := exec.Command(*pythonExe, *streamPy, *parquet0)
		stdout, err := cmd.StdoutPipe()
		check(err)
		cmd.Stderr = os.Stderr
		check(cmd.Start())

		var gotDocs []string
		var hdr [13]byte
		var offBuf []byte
		var dataBuf []byte
		var normBuf []rune
		doc := 0
		for {
			_, err := io.ReadFull(stdout, hdr[:])
			check(err)
			cnt := binary.LittleEndian.Uint32(hdr[0:4])
			if cnt == 0xFFFFFFFF {
				break
			}
			elemSz := int(hdr[4])
			dataLen := int(binary.LittleEndian.Uint64(hdr[5:13]))
			offBytes := (int(cnt) + 1) * elemSz
			if cap(offBuf) < offBytes {
				offBuf = make([]byte, offBytes)
			}
			offSlice := offBuf[:offBytes]
			_, err = io.ReadFull(stdout, offSlice)
			check(err)
			if cap(dataBuf) < dataLen {
				dataBuf = make([]byte, dataLen)
			}
			dataSlice := dataBuf[:dataLen]
			if dataLen > 0 {
				_, err = io.ReadFull(stdout, dataSlice)
				check(err)
			}
			if doc < 10_000 {
				var baseOff uint64
				if elemSz == 4 {
					baseOff = uint64(binary.LittleEndian.Uint32(offSlice[0:4]))
				} else {
					baseOff = binary.LittleEndian.Uint64(offSlice[0:8])
				}
				for k := 0; k < int(cnt) && doc < 10_000; k++ {
					var sOff, eOff uint64
					if elemSz == 4 {
						sOff = uint64(binary.LittleEndian.Uint32(offSlice[k*4:])) - baseOff
						eOff = uint64(binary.LittleEndian.Uint32(offSlice[(k+1)*4:])) - baseOff
					} else {
						sOff = binary.LittleEndian.Uint64(offSlice[k*8:]) - baseOff
						eOff = binary.LittleEndian.Uint64(offSlice[(k+1)*8:]) - baseOff
					}
					splitAndNormalizeDocBytes(dataSlice[sOff:eOff], eng.charKeep, normBuf, func(sentIdx int, rs []rune) {
						gotDocs = append(gotDocs, fmt.Sprintf("nat:000_00000:%d:%d\t%s", doc, sentIdx, string(rs)))
					})
					doc++
				}
				if doc >= 10_000 {
					_ = cmd.Process.Kill()
					break
				}
			}
		}
		_ = cmd.Wait()

		pf, err := os.Open(*pyDocsPath)
		check(err)
		defer pf.Close()
		psc := bufio.NewScanner(pf)
		psc.Buffer(make([]byte, 1<<20), 1<<24)
		pIdx := 0
		normMiss := 0
		for psc.Scan() {
			pyLine := psc.Text()
			if pIdx >= len(gotDocs) || gotDocs[pIdx] != pyLine {
				if normMiss < 10 {
					got := "<EOF>"
					if pIdx < len(gotDocs) {
						got = gotDocs[pIdx]
					}
					fmt.Printf("NORM MISMATCH at %d:\n  GO: %s\n  PY: %s\n", pIdx, got, pyLine)
				}
				normMiss++
			}
			pIdx++
		}
		check(psc.Err())
		if pIdx != len(gotDocs) {
			fmt.Printf("NORM COUNT MISMATCH: py=%d go=%d\n", pIdx, len(gotDocs))
			normMiss++
		}
		fmt.Printf("NORM PARITY (10k docs): checked=%d mismatches=%d\n", pIdx, normMiss)
		if normMiss != 0 {
			os.Exit(1)
		}
	}
}
