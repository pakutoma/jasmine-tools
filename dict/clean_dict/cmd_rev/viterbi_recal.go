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
	"sync/atomic"
	"time"
	"unicode/utf8"
)

const (
	revMagic       = "KKCRD01\x00"
	revRunCost     = int64(5000)
	revUnknownCost = int64(15000)
	connMatrixSize = 2672
)

type revEntry struct {
	surf string
	yomi string
	lid  int16
	rid  int16
	cost int32
}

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

type trieBuildNode struct {
	children map[rune]int32
	entStart int32
	entLen   int32
}

type revEngine struct {
	maxLen   int
	nounLid  int16
	nounRid  int16
	numLid   int16
	numRid   int16
	conn     []int32
	connSize int
	entries  []revEntry
	nodes    []revTrieNode
	edges    []revTrieEdge
	rootBMP  [65536]int32
	rootSMP  []revTrieEdge
	charKeep []byte
	// surfID maps each entry index to a unique surface ID (0..numUniqueSurfs-1)
	surfID      []int32
	uniqueSurfs []string
}

func isRevDigit(r rune) bool {
	return (r >= '0' && r <= '9') || (r >= '０' && r <= '９')
}

func isRevLatin(r rune) bool {
	return (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z') || (r >= 'Ａ' && r <= 'Ｚ') || (r >= 'ａ' && r <= 'ｚ')
}

func toKanjiNumber(digits []rune) (string, bool) {
	var v int64
	for _, r := range digits {
		var d int64
		if r >= '０' && r <= '９' {
			d = int64(r - '０')
		} else {
			d = int64(r - '0')
		}
		if v <= 9999 {
			v = v*10 + d
		}
	}
	if v < 1 || v > 9999 {
		return "", false
	}
	const kj = "〇一二三四五六七八九"
	kjRunes := []rune(kj)
	var sb strings.Builder
	x := int(v)
	for _, u := range [3]struct {
		val int
		ch  rune
	}{{1000, '千'}, {100, '百'}, {10, '十'}} {
		q := x / u.val
		if q > 0 {
			if q > 1 {
				sb.WriteRune(kjRunes[q])
			}
			sb.WriteRune(u.ch)
		}
		x %= u.val
	}
	if x > 0 {
		sb.WriteRune(kjRunes[x])
	}
	return sb.String(), true
}

func loadRevEngine(dictPath, connPath, charKeepPath string) *revEngine {
	t0 := time.Now()
	f, err := os.Open(dictPath)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	r := bufio.NewReaderSize(f, 1<<20)
	var magic [8]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		panic(err)
	}
	if string(magic[:]) != revMagic {
		panic("bad magic")
	}
	var hdr [16]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		panic(err)
	}
	n := int(binary.LittleEndian.Uint32(hdr[0:4]))
	maxLen := int(binary.LittleEndian.Uint32(hdr[4:8]))
	nounIdx := int(int32(binary.LittleEndian.Uint32(hdr[8:12])))
	numIdx := int(int32(binary.LittleEndian.Uint32(hdr[12:16])))

	entries := make([]revEntry, n)
	var recBuf [12]byte
	for i := 0; i < n; i++ {
		if _, err := io.ReadFull(r, recBuf[:]); err != nil {
			panic(err)
		}
		lid := int16(binary.LittleEndian.Uint16(recBuf[0:2]))
		rid := int16(binary.LittleEndian.Uint16(recBuf[2:4]))
		cost := int32(binary.LittleEndian.Uint32(recBuf[4:8]))
		sLen := int(binary.LittleEndian.Uint16(recBuf[8:10]))
		yLen := int(binary.LittleEndian.Uint16(recBuf[10:12]))
		buf := make([]byte, sLen+yLen)
		if _, err := io.ReadFull(r, buf); err != nil {
			panic(err)
		}
		entries[i] = revEntry{surf: string(buf[:sLen]), yomi: string(buf[sLen:]), lid: lid, rid: rid, cost: cost}
	}

	rawConn, err := os.ReadFile(connPath)
	if err != nil {
		panic(err)
	}
	conn := make([]int32, connMatrixSize*connMatrixSize)
	for i := range conn {
		conn[i] = int32(binary.LittleEndian.Uint32(rawConn[4*i:]))
	}

	charKeep, err := os.ReadFile(charKeepPath)
	if err != nil {
		panic(err)
	}

	eng := &revEngine{
		maxLen:   maxLen,
		nounLid:  entries[nounIdx].lid,
		nounRid:  entries[nounIdx].rid,
		numLid:   entries[numIdx].lid,
		numRid:   entries[numIdx].rid,
		conn:     conn,
		connSize: connMatrixSize,
		entries:  entries,
		charKeep: charKeep,
		surfID:   make([]int32, n),
	}

	bNodes := make([]trieBuildNode, 1, 2_500_000)
	i := 0
	for i < n {
		s := entries[i].surf
		j := i + 1
		for j < n && entries[j].surf == s {
			j++
		}
		sid := int32(len(eng.uniqueSurfs))
		eng.uniqueSurfs = append(eng.uniqueSurfs, s)
		for k := i; k < j; k++ {
			eng.surfID[k] = sid
		}
		cur := int32(0)
		for _, rn := range s {
			ch := bNodes[cur].children
			if ch == nil {
				ch = make(map[rune]int32, 2)
				bNodes[cur].children = ch
			}
			nxt, ok := ch[rn]
			if !ok {
				nxt = int32(len(bNodes))
				bNodes = append(bNodes, trieBuildNode{})
				ch[rn] = nxt
			}
			cur = nxt
		}
		bNodes[cur].entStart = int32(i)
		bNodes[cur].entLen = int32(j - i)
		i = j
	}

	for cp := range eng.rootBMP {
		eng.rootBMP[cp] = -1
	}
	eng.nodes = make([]revTrieNode, len(bNodes))
	eng.edges = make([]revTrieEdge, 0, len(bNodes))
	for rn, nxt := range bNodes[0].children {
		if rn >= 0 && rn <= 0xFFFF {
			eng.rootBMP[rn] = nxt
		} else {
			eng.rootSMP = append(eng.rootSMP, revTrieEdge{r: rn, node: nxt})
		}
	}
	sort.Slice(eng.rootSMP, func(a, b int) bool { return eng.rootSMP[a].r < eng.rootSMP[b].r })
	eng.nodes[0] = revTrieNode{entStart: bNodes[0].entStart, entLen: bNodes[0].entLen}

	var tmpEdges []revTrieEdge
	for ni := 1; ni < len(bNodes); ni++ {
		bn := &bNodes[ni]
		edgeStart := int32(len(eng.edges))
		if len(bn.children) > 0 {
			tmpEdges = tmpEdges[:0]
			for rn, nxt := range bn.children {
				tmpEdges = append(tmpEdges, revTrieEdge{r: rn, node: nxt})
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
	fmt.Printf("Loaded revEngine in %.2fs: entries=%d uniqueSurfs=%d nodes=%d\n",
		time.Since(t0).Seconds(), n, len(eng.uniqueSurfs), len(eng.nodes))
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
	kind     uint8
	entIdx   int32
	lid      int16
	rid      int16
	cost     int32
	nextBySt int32
}

type dpNode struct {
	kind     uint8
	entIdx   int32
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

type revWorker struct {
	eng         *revEngine
	byStartHead []int32
	byStartTail []int32
	cands       []candNode
	endHead     []int32
	endTail     []int32
	dp          []dpNode
	stamp       uint32
	ridStamp    [connMatrixSize]uint32
	ridSlot     [connMatrixSize]int32
	lidStamp    [connMatrixSize]uint32
	lidBestCost [connMatrixSize]int64
	lidBestArg  [connMatrixSize]int32
	prevs       []prevEntry
	outEnts     []int32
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
		outEnts:     make([]int32, 0, 256),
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
		end: int16(end), kind: kind, entIdx: entIdx, lid: lid, rid: rid, cost: cost, nextBySt: -1,
	})
	if w.byStartHead[start] == -1 {
		w.byStartHead[start] = idx
	} else {
		w.cands[w.byStartTail[start]].nextBySt = idx
	}
	w.byStartTail[start] = idx
}

func (w *revWorker) segmentEntries(runes []rune) []int32 {
	n := len(runes)
	w.outEnts = w.outEnts[:0]
	if n == 0 {
		return w.outEnts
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
					lim := min(j+maxLen, n)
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
			lim := min(i+maxLen, n)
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
				best = int64(conn[int(cn.lid)])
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
				kind: cn.kind, entIdx: cn.entIdx, rid: cn.rid,
				bestCost: best + int64(cn.cost), backIdx: arg, nextEnd: -1,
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

	last := int32(-1)
	bestEnd := int64(math.MaxInt64)
	for p := w.endHead[n]; p != -1; p = w.dp[p].nextEnd {
		dpP := &w.dp[p]
		c := dpP.bestCost + int64(conn[int(dpP.rid)*cSize])
		if c < bestEnd {
			bestEnd = c
			last = p
		}
	}
	for cur := last; cur != -1; cur = w.dp[cur].backIdx {
		dpC := &w.dp[cur]
		if dpC.kind == 0 && dpC.entIdx >= 0 {
			w.outEnts = append(w.outEnts, dpC.entIdx)
		}
	}
	return w.outEnts
}

func splitNormDoc(doc string, charKeep []byte, normBuf []rune, emit func(runes []rune)) {
	segStart := 0
	processSeg := func(seg string) {
		a := 0
		for a < len(seg) {
			r, sz := utf8.DecodeRuneInString(seg[a:])
			if r >= 0 && int(r) < len(charKeep) && (charKeep[r]&1) != 0 {
				a += sz
			} else {
				break
			}
		}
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
			if (fl & 3) == 0 {
				normBuf = append(normBuf, r)
			}
		}
		if !hasJA || len(normBuf) == 0 {
			return
		}
		emit(normBuf)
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

func streamParquetDocs(pythonExe, streamPy, shardPath string, docBatchCh chan<- []string) int64 {
	cmd := exec.Command(pythonExe, streamPy, shardPath, "8192")
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		panic(err)
	}
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		panic(err)
	}
	br := bufio.NewReaderSize(stdout, 4<<20)
	var hdr [13]byte
	var docs int64
	for {
		if _, err := io.ReadFull(br, hdr[:]); err != nil {
			_ = cmd.Wait()
			panic(err)
		}
		n := binary.LittleEndian.Uint32(hdr[0:4])
		if n == 0xFFFFFFFF {
			break
		}
		elemSz := hdr[4]
		dataLen := binary.LittleEndian.Uint64(hdr[5:13])
		offBuf := make([]byte, int(n+1)*int(elemSz))
		if _, err := io.ReadFull(br, offBuf); err != nil {
			panic(err)
		}
		dataBuf := make([]byte, dataLen)
		if dataLen > 0 {
			if _, err := io.ReadFull(br, dataBuf); err != nil {
				panic(err)
			}
		}
		readOff := func(i int) uint64 {
			if elemSz == 4 {
				return uint64(binary.LittleEndian.Uint32(offBuf[i*4 : i*4+4]))
			}
			return binary.LittleEndian.Uint64(offBuf[i*8 : i*8+8])
		}
		baseOff := readOff(0)
		const subSz = 256
		for s := 0; s < int(n); s += subSz {
			e := min(s+subSz, int(n))
			batch := make([]string, e-s)
			for k := s; k < e; k++ {
				o0 := readOff(k) - baseOff
				o1 := readOff(k+1) - baseOff
				batch[k-s] = string(dataBuf[o0:o1])
			}
			docBatchCh <- batch
		}
		docs += int64(n)
	}
	if err := cmd.Wait(); err != nil {
		panic(err)
	}
	return docs
}

func defaultPythonExe() string {
	if v := os.Getenv("PYTHON_EXE"); v != "" {
		return v
	}
	for _, cand := range []string{"python3", "python"} {
		if p, err := exec.LookPath(cand); err == nil {
			return p
		}
	}
	return "python3"
}

func cmdViterbiRecal(args []string) {
	fs := flag.NewFlagSet("viterbi-recal", flag.ExitOnError)
	dictPath := fs.String("dict", "", "rev_dict.bin (required)")
	connPath := fs.String("conn", "", "connection.bin (required)")
	charKeepPath := fs.String("charkeep", "", "char_keep.bin (optional)")
	shardsDir := fs.String("shardsDir", os.Getenv("FINEWEB2_TRAIN_DIR"), "parquet dir (required or FINEWEB2_TRAIN_DIR)")
	numShards := fs.Int("shards", 2, "number of shards")
	workers := fs.Int("workers", 12, "worker goroutines")
	pythonExe := fs.String("python", defaultPythonExe(), "python exe")
	streamPy := fs.String("streamPy", filepath.Join("scripts", "stream_parquet.py"), "stream_parquet.py")
	outPath := fs.String("out", "", "output counts TSV (required)")
	if err := fs.Parse(args); err != nil {
		panic(err)
	}
	if *dictPath == "" || *connPath == "" || *shardsDir == "" || *outPath == "" {
		fmt.Fprintln(os.Stderr, "usage: clean_dict_rev viterbi-recal -dict <rev_dict.bin> -conn <connection.bin> -shardsDir <dir> -out <tsv> [-charkeep <path>] [-python <exe>] [-streamPy <path>]")
		os.Exit(2)
	}

	tStart := time.Now()
	eng := loadRevEngine(*dictPath, *connPath, *charKeepPath)
	files, err := filepath.Glob(filepath.Join(*shardsDir, "*.parquet"))
	if err != nil {
		panic(err)
	}
	sort.Strings(files)
	if len(files) > *numShards {
		files = files[:*numShards]
	}

	nSurfs := len(eng.uniqueSurfs)
	globalTF := make([]uint64, nSurfs)
	globalDF := make([]uint64, nSurfs)
	var totalTokens atomic.Int64
	var totalSents atomic.Int64
	var mu sync.Mutex

	docBatchCh := make(chan []string, (*workers)*4)
	var wg sync.WaitGroup
	for w := 0; w < *workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			rw := newRevWorker(eng)
			tf := make([]uint32, nSurfs)
			df := make([]uint32, nSurfs)
			seenDoc := make([]uint32, nSurfs)
			normBuf := make([]rune, 0, 512)
			var docID uint32
			var localToks, localSents int64
			for batch := range docBatchCh {
				for _, doc := range batch {
					docID++
					if docID == 0 {
						clear(seenDoc)
						docID = 1
					}
					splitNormDoc(doc, eng.charKeep, normBuf, func(runes []rune) {
						localSents++
						ents := rw.segmentEntries(runes)
						localToks += int64(len(ents))
						for _, eIdx := range ents {
							sid := eng.surfID[eIdx]
							tf[sid]++
							if seenDoc[sid] != docID {
								seenDoc[sid] = docID
								df[sid]++
							}
						}
					})
				}
			}
			totalTokens.Add(localToks)
			totalSents.Add(localSents)
			mu.Lock()
			for i := 0; i < nSurfs; i++ {
				if tf[i] > 0 {
					globalTF[i] += uint64(tf[i])
					globalDF[i] += uint64(df[i])
				}
			}
			mu.Unlock()
		}()
	}

	for si, sp := range files {
		ts := time.Now()
		d := streamParquetDocs(*pythonExe, *streamPy, sp, docBatchCh)
		fmt.Printf("  viterbi shard %d/%d (%s): docs=%d elapsed=%v\n",
			si+1, len(files), filepath.Base(sp), d, time.Since(ts).Round(time.Millisecond))
	}
	close(docBatchCh)
	wg.Wait()

	outF, err := os.Create(*outPath)
	if err != nil {
		panic(err)
	}
	bw := bufio.NewWriterSize(outF, 4<<20)
	nonZero := 0
	for i, s := range eng.uniqueSurfs {
		if globalTF[i] > 0 {
			nonZero++
			fmt.Fprintf(bw, "%s\t%d\t%d\n", s, globalTF[i], globalDF[i])
		}
	}
	_ = bw.Flush()
	outF.Close()
	fmt.Printf("Viterbi recalibration done in %v: sents=%d dictTokens=%d nonzeroSurfs=%d\n",
		time.Since(tStart).Round(time.Millisecond), totalSents.Load(), totalTokens.Load(), nonZero)
}
