package main

import (
	"bufio"
	"encoding/binary"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
)

const (
	flagStartKata  uint8 = 1 << 0
	flagEndKata    uint8 = 1 << 1
	flagStartAlnum uint8 = 1 << 2
	flagEndAlnum   uint8 = 1 << 3
)

type acNode struct {
	fail      int32
	dictFail  int32
	edgeStart int32
	patIdx    int32
	edgeLen   uint16
}

type acEdge struct {
	r     rune
	child int32
}

type patternMeta struct {
	surf    string
	runeLen uint8
	flags   uint8
	isRef   uint8
	uniCnt  uint64
}

func isKatakana(r rune) bool {
	return (r >= 'ァ' && r <= 'ヶ') || r == 'ー' || r == 'ヽ' || r == 'ヾ'
}

func isAlnum(r rune) bool {
	return (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') ||
		(r >= 'Ａ' && r <= 'Ｚ') || (r >= 'ａ' && r <= 'ｚ') || (r >= '０' && r <= '９')
}

func computeFlags(rs []rune) uint8 {
	var f uint8
	first := rs[0]
	last := rs[len(rs)-1]
	if isKatakana(first) {
		f |= flagStartKata
	}
	if isKatakana(last) {
		f |= flagEndKata
	}
	if isAlnum(first) {
		f |= flagStartAlnum
	}
	if isAlnum(last) {
		f |= flagEndAlnum
	}
	return f
}

type acAutomaton struct {
	nodes   []acNode
	edges   []acEdge
	rootBMP [65536]int32
	rootSMP []acEdge
	metas   []patternMeta
}

func loadPatterns(path string) []patternMeta {
	f, err := os.Open(path)
	if err != nil {
		panic(err)
	}
	defer f.Close()

	metas := make([]patternMeta, 0, 3_000_000)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<22)
	for sc.Scan() {
		line := sc.Text()
		t1 := strings.IndexByte(line, '\t')
		t2 := strings.IndexByte(line[t1+1:], '\t') + t1 + 1
		surf := line[:t1]
		isRef := uint8(0)
		if line[t1+1:t2] == "1" {
			isRef = 1
		}
		ucnt, _ := strconv.ParseUint(line[t2+1:], 10, 64)
		rc := utf8.RuneCountInString(surf)
		if rc == 0 || rc > 255 {
			continue
		}
		rs := []rune(surf)
		metas = append(metas, patternMeta{
			surf:    surf,
			runeLen: uint8(rc),
			flags:   computeFlags(rs),
			isRef:   isRef,
			uniCnt:  ucnt,
		})
	}
	if err := sc.Err(); err != nil {
		panic(err)
	}
	return metas
}

func buildAutomaton(metas []patternMeta) *acAutomaton {
	t0 := time.Now()
	nodes := make([]acNode, 1, len(metas)*4)
	nodes[0] = acNode{dictFail: -1, patIdx: -1}
	edges := make([]acEdge, 0, len(metas)*4)

	const maxDepth = 256
	stack := make([]int32, maxDepth)
	pending := make([][]acEdge, maxDepth)
	stack[0] = 0

	var prevRunes []rune
	flushDepth := func(d int) {
		u := stack[d]
		p := pending[d]
		if len(p) > 0 {
			nodes[u].edgeStart = int32(len(edges))
			nodes[u].edgeLen = uint16(len(p))
			edges = append(edges, p...)
			pending[d] = p[:0]
		}
	}

	for patIdx, m := range metas {
		curRunes := []rune(m.surf)
		lcp := 0
		limit := len(prevRunes)
		if len(curRunes) < limit {
			limit = len(curRunes)
		}
		for lcp < limit && prevRunes[lcp] == curRunes[lcp] {
			lcp++
		}
		for d := len(prevRunes); d > lcp; d-- {
			flushDepth(d)
		}
		for d := lcp; d < len(curRunes); d++ {
			child := int32(len(nodes))
			nodes = append(nodes, acNode{dictFail: -1, patIdx: -1})
			pending[d] = append(pending[d], acEdge{r: curRunes[d], child: child})
			stack[d+1] = child
		}
		nodes[stack[len(curRunes)]].patIdx = int32(patIdx)
		prevRunes = curRunes
	}
	for d := len(prevRunes); d >= 0; d-- {
		flushDepth(d)
	}

	ac := &acAutomaton{
		nodes: nodes,
		edges: edges,
		metas: metas,
	}
	for i := range ac.rootBMP {
		ac.rootBMP[i] = -1
	}
	r0 := &ac.nodes[0]
	for _, e := range ac.edges[r0.edgeStart : r0.edgeStart+int32(r0.edgeLen)] {
		if e.r >= 0 && e.r < 65536 {
			ac.rootBMP[e.r] = e.child
		} else {
			ac.rootSMP = append(ac.rootSMP, e)
		}
	}

	// BFS for fail & dictFail
	queue := make([]int32, 0, len(nodes))
	for _, e := range ac.edges[r0.edgeStart : r0.edgeStart+int32(r0.edgeLen)] {
		ac.nodes[e.child].fail = 0
		ac.nodes[e.child].dictFail = -1
		queue = append(queue, e.child)
	}
	for head := 0; head < len(queue); head++ {
		u := queue[head]
		nu := &ac.nodes[u]
		es := int(nu.edgeStart)
		el := int(nu.edgeLen)
		for idx := es; idx < es+el; idx++ {
			e := ac.edges[idx]
			v := e.child
			f := nu.fail
			for f != 0 && ac.findChild(f, e.r) < 0 {
				f = ac.nodes[f].fail
			}
			c := ac.findChild(f, e.r)
			if c >= 0 {
				ac.nodes[v].fail = c
			} else {
				ac.nodes[v].fail = 0
			}
			fv := ac.nodes[v].fail
			if ac.nodes[fv].patIdx >= 0 {
				ac.nodes[v].dictFail = fv
			} else {
				ac.nodes[v].dictFail = ac.nodes[fv].dictFail
			}
			queue = append(queue, v)
		}
	}
	fmt.Printf("Built AC automaton: patterns=%d nodes=%d edges=%d in %v\n",
		len(metas), len(nodes), len(edges), time.Since(t0).Round(time.Millisecond))
	return ac
}

func (ac *acAutomaton) findRootChild(r rune) int32 {
	if r >= 0 && r < 65536 {
		return ac.rootBMP[r]
	}
	s := ac.rootSMP
	lo, hi := 0, len(s)
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		if s[mid].r < r {
			lo = mid + 1
		} else if s[mid].r > r {
			hi = mid
		} else {
			return s[mid].child
		}
	}
	return -1
}

func (ac *acAutomaton) findChild(u int32, r rune) int32 {
	if u == 0 {
		return ac.findRootChild(r)
	}
	n := &ac.nodes[u]
	el := int(n.edgeLen)
	if el == 0 {
		return -1
	}
	es := int(n.edgeStart)
	if el <= 8 {
		for i := es; i < es+el; i++ {
			if ac.edges[i].r == r {
				return ac.edges[i].child
			}
		}
		return -1
	}
	lo, hi := es, es+el
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		mr := ac.edges[mid].r
		if mr < r {
			lo = mid + 1
		} else if mr > r {
			hi = mid
		} else {
			return ac.edges[mid].child
		}
	}
	return -1
}

func (ac *acAutomaton) scanDoc(docRunes []rune, docID uint32, tf, df, seenDoc []uint32) {
	state := int32(0)
	nRunes := len(docRunes)
	for i := 0; i < nRunes; i++ {
		r := docRunes[i]
		if state == 0 {
			c := ac.findRootChild(r)
			if c < 0 {
				continue
			}
			state = c
		} else {
			for state != 0 {
				c := ac.findChild(state, r)
				if c >= 0 {
					state = c
					break
				}
				state = ac.nodes[state].fail
			}
			if state == 0 {
				c := ac.findRootChild(r)
				if c >= 0 {
					state = c
				} else {
					continue
				}
			}
		}

		cur := state
		for cur > 0 {
			p := ac.nodes[cur].patIdx
			if p >= 0 {
				m := &ac.metas[p]
				end := i + 1
				start := end - int(m.runeLen)
				ok := true
				if m.flags != 0 {
					if (m.flags&flagStartKata) != 0 && start > 0 && isKatakana(docRunes[start-1]) {
						ok = false
					} else if (m.flags&flagEndKata) != 0 && end < nRunes && isKatakana(docRunes[end]) {
						ok = false
					} else if (m.flags&flagStartAlnum) != 0 && start > 0 && isAlnum(docRunes[start-1]) {
						ok = false
					} else if (m.flags&flagEndAlnum) != 0 && end < nRunes && isAlnum(docRunes[end]) {
						ok = false
					}
				}
				if ok {
					tf[p]++
					if seenDoc[p] != docID {
						seenDoc[p] = docID
						df[p]++
					}
				}
			}
			cur = ac.nodes[cur].dictFail
		}
	}
}

func streamParquetShard(pythonExe, streamPy, shardPath string, docBatchCh chan<- []string) (int64, error) {
	cmd := exec.Command(pythonExe, streamPy, shardPath, "8192")
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return 0, err
	}
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		return 0, err
	}

	br := bufio.NewReaderSize(stdout, 4<<20)
	var hdr [13]byte
	var docs int64
	for {
		if _, err := io.ReadFull(br, hdr[:]); err != nil {
			_ = cmd.Wait()
			return docs, err
		}
		n := binary.LittleEndian.Uint32(hdr[0:4])
		if n == 0xFFFFFFFF {
			break
		}
		elemSz := hdr[4]
		dataLen := binary.LittleEndian.Uint64(hdr[5:13])

		offBuf := make([]byte, int(n+1)*int(elemSz))
		if _, err := io.ReadFull(br, offBuf); err != nil {
			_ = cmd.Wait()
			return docs, err
		}
		dataBuf := make([]byte, dataLen)
		if dataLen > 0 {
			if _, err := io.ReadFull(br, dataBuf); err != nil {
				_ = cmd.Wait()
				return docs, err
			}
		}

		readOff := func(i int) uint64 {
			if elemSz == 4 {
				return uint64(binary.LittleEndian.Uint32(offBuf[i*4 : i*4+4]))
			}
			return binary.LittleEndian.Uint64(offBuf[i*8 : i*8+8])
		}
		baseOff := readOff(0)
		// Send sub-batches of 512 docs to workers
		const subSz = 512
		for s := 0; s < int(n); s += subSz {
			e := s + subSz
			if e > int(n) {
				e = int(n)
			}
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
		return docs, err
	}
	return docs, nil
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

func main() {
	patternsPath := flag.String("patterns", "", "sorted patterns TSV (required)")
	shardsDir := flag.String("shardsDir", os.Getenv("FINEWEB2_TRAIN_DIR"), "FineWeb2-ja parquet dir (required or FINEWEB2_TRAIN_DIR)")
	numShards := flag.Int("shards", 12, "number of shards to scan")
	workers := flag.Int("workers", 6, "worker goroutines")
	pythonExe := flag.String("python", defaultPythonExe(), "python executable")
	streamPy := flag.String("streamPy", filepath.Join("scripts", "stream_parquet.py"), "stream_parquet.py path")
	outPath := flag.String("out", "", "output counts TSV (required)")
	metaOut := flag.String("metaOut", "", "output scan metadata (required)")
	flag.Parse()
	if *patternsPath == "" || *shardsDir == "" || *outPath == "" || *metaOut == "" {
		fmt.Fprintln(os.Stderr, "usage: ac_count -patterns <path> -shardsDir <dir> -out <path> -metaOut <path> [-python <exe>] [-streamPy <path>]")
		os.Exit(2)
	}

	tStart := time.Now()
	metas := loadPatterns(*patternsPath)
	ac := buildAutomaton(metas)

	files, err := filepath.Glob(filepath.Join(*shardsDir, "*.parquet"))
	if err != nil {
		panic(err)
	}
	sort.Strings(files)
	if len(files) > *numShards {
		files = files[:*numShards]
	}
	fmt.Printf("Scanning %d shards with %d workers...\n", len(files), *workers)

	nPat := len(metas)
	globalTF := make([]uint64, nPat)
	globalDF := make([]uint64, nPat)
	var totalDocs atomic.Int64
	var totalRunes atomic.Int64
	var mu sync.Mutex

	docBatchCh := make(chan []string, (*workers)*4)
	var wg sync.WaitGroup
	for w := 0; w < *workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			tf := make([]uint32, nPat)
			df := make([]uint32, nPat)
			seenDoc := make([]uint32, nPat)
			runesBuf := make([]rune, 0, 16384)
			var docID uint32
			var localRunes int64
			for batch := range docBatchCh {
				for _, doc := range batch {
					docID++
					if docID == 0 {
						clear(seenDoc)
						docID = 1
					}
					runesBuf = runesBuf[:0]
					for _, r := range doc {
						runesBuf = append(runesBuf, r)
					}
					localRunes += int64(len(runesBuf))
					ac.scanDoc(runesBuf, docID, tf, df, seenDoc)
				}
			}
			totalRunes.Add(localRunes)
			mu.Lock()
			for i := 0; i < nPat; i++ {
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
		d, err := streamParquetShard(*pythonExe, *streamPy, sp, docBatchCh)
		if err != nil {
			panic(fmt.Errorf("shard %s: %w", sp, err))
		}
		td := totalDocs.Add(d)
		fmt.Printf("  shard %d/%d (%s): docs=%d total_docs=%d elapsed=%v\n",
			si+1, len(files), filepath.Base(sp), d, td, time.Since(ts).Round(time.Millisecond))
	}
	close(docBatchCh)
	wg.Wait()

	// Write outputs
	outF, err := os.Create(*outPath)
	if err != nil {
		panic(err)
	}
	bw := bufio.NewWriterSize(outF, 4<<20)
	nonZero := 0
	for i, m := range metas {
		if globalTF[i] > 0 {
			nonZero++
		}
		fmt.Fprintf(bw, "%s\t%d\t%d\t%d\t%d\n", m.surf, globalTF[i], globalDF[i], m.isRef, m.uniCnt)
	}
	if err := bw.Flush(); err != nil {
		panic(err)
	}
	outF.Close()

	metaText := fmt.Sprintf("shards=%d\ndocs=%d\nrunes=%d\npatterns=%d\nnonzero=%d\nelapsed=%v\n",
		len(files), totalDocs.Load(), totalRunes.Load(), nPat, nonZero, time.Since(tStart).Round(time.Millisecond))
	if err := os.WriteFile(*metaOut, []byte(metaText), 0644); err != nil {
		panic(err)
	}
	fmt.Print(metaText)
}
