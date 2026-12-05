package main

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"os/exec"
	"sync"
)

// vocabIndex maps candidate surfaces and lowercased fallbacks to dense integer IDs
// so worker goroutines can count into lock-free local slices.
type vocabIndex struct {
	surfaces    []string
	exactToID   map[string]int32
	lowerToID   map[string]int32 // maps lowercased word -> ID of lowercase surface (if present)
	lowerExists map[string]bool  // true if an all-lowercase surface exists in vocab
}

func newVocabIndex(surfaces []string) *vocabIndex {
	idx := &vocabIndex{
		surfaces:    surfaces,
		exactToID:   make(map[string]int32, len(surfaces)*2),
		lowerToID:   make(map[string]int32, len(surfaces)*2),
		lowerExists: make(map[string]bool, len(surfaces)*2),
	}
	for i, s := range surfaces {
		id := int32(i)
		idx.exactToID[s] = id
		if isAllLowerAscii(s) {
			idx.lowerToID[s] = id
			idx.lowerExists[s] = true
		}
	}
	// Also populate lowerToID for readings that only have a cased form (e.g. "iPhone", "January")
	// so ALL-CAPS occurrences like "JANUARY" or "IPHONE" still contribute to total count.
	for i, s := range surfaces {
		low := toLowerAscii(s)
		if _, ok := idx.lowerToID[low]; !ok {
			idx.lowerToID[low] = int32(i)
		}
	}
	return idx
}

type surfaceCounts struct {
	total    []uint64 // all occurrences (exact + lowercased fallback)
	allExact []uint64 // exact case matches everywhere
	midExact []uint64 // exact case matches outside sentence-initial positions
}

func newSurfaceCounts(n int) surfaceCounts {
	return surfaceCounts{
		total:    make([]uint64, n),
		allExact: make([]uint64, n),
		midExact: make([]uint64, n),
	}
}

func (c *surfaceCounts) merge(other surfaceCounts) {
	for i := range c.total {
		c.total[i] += other.total[i]
		c.allExact[i] += other.allExact[i]
		c.midExact[i] += other.midExact[i]
	}
}

func isAsciiAlpha(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')
}

func isAsciiUpper(b byte) bool {
	return b >= 'A' && b <= 'Z'
}

func isAsciiLower(b byte) bool {
	return b >= 'a' && b <= 'z'
}

func isAllLowerAscii(s string) bool {
	for i := 0; i < len(s); i++ {
		if isAsciiUpper(s[i]) {
			return false
		}
	}
	return true
}

func isTitleCaseAscii(b []byte) bool {
	if len(b) < 2 || !isAsciiUpper(b[0]) {
		return false
	}
	for i := 1; i < len(b); i++ {
		if isAsciiUpper(b[i]) {
			return false
		}
	}
	return true
}

func toLowerAscii(s string) string {
	var buf []byte
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c >= 'A' && c <= 'Z' {
			if buf == nil {
				buf = make([]byte, len(s))
				copy(buf, s[:i])
			}
			buf[i] = c + ('a' - 'A')
		} else if buf != nil {
			buf[i] = c
		}
	}
	if buf == nil {
		return s
	}
	return string(buf)
}

func toLowerBytes(src []byte, dst []byte) []byte {
	dst = dst[:0]
	for _, c := range src {
		if c >= 'A' && c <= 'Z' {
			dst = append(dst, c+('a'-'A'))
		} else {
			dst = append(dst, c)
		}
	}
	return dst
}

// countDocument scans a single UTF-8 document and accumulates word counts into
// worker-local slices without allocating per token.
func countDocument(doc []byte, idx *vocabIndex, cnt *surfaceCounts, tokBuf, lowBuf []byte) (tokensSeen uint64) {
	atSentenceStart := true
	n := len(doc)
	i := 0

	for i < n {
		b := doc[i]
		if isAsciiAlpha(b) {
			tokBuf = tokBuf[:0]
			for i < n {
				c := doc[i]
				if isAsciiAlpha(c) {
					tokBuf = append(tokBuf, c)
					i++
					continue
				}
				if c == '\'' {
					// Keep apostrophe only if followed by ASCII alpha.
					if i+1 < n && isAsciiAlpha(doc[i+1]) {
						tokBuf = append(tokBuf, '\'')
						i++
						continue
					}
					break
				}
				// UTF-8 right single quotation mark U+2019 (0xE2 0x80 0x99) -> ASCII '\''
				if c == 0xE2 && i+2 < n && doc[i+1] == 0x80 && doc[i+2] == 0x99 {
					if i+3 < n && isAsciiAlpha(doc[i+3]) {
						tokBuf = append(tokBuf, '\'')
						i += 3
						continue
					}
					break
				}
				break
			}

			tokensSeen++
			if len(tokBuf) <= 64 {
				// Go compiler optimizes map lookup with string(byteSlice) to zero-alloc.
				if id, ok := idx.exactToID[string(tokBuf)]; ok {
					cnt.allExact[id]++
					if !atSentenceStart {
						cnt.midExact[id]++
						cnt.total[id]++
					} else {
						// At sentence start, if a TitleCase token has a lowercase counterpart
						// (e.g. "May" vs "may", "Apple" vs "apple"), attribute total count to
						// the lowercase form so sentence-initial capitalization doesn't skew casing.
						lowBuf = toLowerBytes(tokBuf, lowBuf)
						if isTitleCaseAscii(tokBuf) && idx.lowerExists[string(lowBuf)] {
							if lowID, lok := idx.lowerToID[string(lowBuf)]; lok {
								cnt.total[lowID]++
							} else {
								cnt.total[id]++
							}
						} else {
							cnt.total[id]++
						}
					}
				} else {
					lowBuf = toLowerBytes(tokBuf, lowBuf)
					if lowID, ok := idx.lowerToID[string(lowBuf)]; ok {
						cnt.total[lowID]++
					}
				}
			}

			atSentenceStart = false
			continue
		}

		// Update sentence-start tracker on punctuation/newlines.
		switch b {
		case '.', '!', '?', '\n', '\r':
			atSentenceStart = true
		case ' ', '\t', '"', '\'', '(', '[', '{':
			// preserve atSentenceStart across whitespace/opening quotes/brackets
		default:
			if b >= '0' && b <= '9' {
				atSentenceStart = false
			}
		}
		i++
	}
	return tokensSeen
}

type textBatch struct {
	cnt    uint32
	elemSz uint8
	offBuf []byte
	data   []byte
}

func countParquetFiles(
	pythonBin string,
	streamScript string,
	parquetPaths []string,
	batchSize int,
	workers int,
	idx *vocabIndex,
) (surfaceCounts, uint64, uint64, error) {
	if workers < 1 {
		workers = 1
	}

	batchCh := make(chan textBatch, workers*2)
	workerResults := make([]surfaceCounts, workers)
	workerDocs := make([]uint64, workers)
	workerToks := make([]uint64, workers)

	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		workerResults[w] = newSurfaceCounts(len(idx.surfaces))
		wg.Add(1)
		go func(wid int) {
			defer wg.Done()
			cnt := &workerResults[wid]
			tokBuf := make([]byte, 0, 64)
			lowBuf := make([]byte, 0, 64)
			var docs, toks uint64

			for batch := range batchCh {
				n := int(batch.cnt)
				if batch.elemSz == 4 {
					base := int64(int32(binary.LittleEndian.Uint32(batch.offBuf[0:4])))
					for k := 0; k < n; k++ {
						s := int64(int32(binary.LittleEndian.Uint32(batch.offBuf[k*4:(k+1)*4]))) - base
						e := int64(int32(binary.LittleEndian.Uint32(batch.offBuf[(k+1)*4:(k+2)*4]))) - base
						if e > s && s >= 0 && e <= int64(len(batch.data)) {
							toks += countDocument(batch.data[s:e], idx, cnt, tokBuf, lowBuf)
						}
						docs++
					}
				} else {
					base := int64(binary.LittleEndian.Uint64(batch.offBuf[0:8]))
					for k := 0; k < n; k++ {
						s := int64(binary.LittleEndian.Uint64(batch.offBuf[k*8:(k+1)*8])) - base
						e := int64(binary.LittleEndian.Uint64(batch.offBuf[(k+1)*8:(k+2)*8])) - base
						if e > s && s >= 0 && e <= int64(len(batch.data)) {
							toks += countDocument(batch.data[s:e], idx, cnt, tokBuf, lowBuf)
						}
						docs++
					}
				}
			}
			workerDocs[wid] = docs
			workerToks[wid] = toks
		}(w)
	}

	var streamErr error
	for _, pqPath := range parquetPaths {
		if err := streamSingleParquet(pythonBin, streamScript, pqPath, batchSize, batchCh); err != nil {
			streamErr = fmt.Errorf("stream %s: %w", pqPath, err)
			break
		}
	}
	close(batchCh)
	wg.Wait()

	if streamErr != nil {
		return surfaceCounts{}, 0, 0, streamErr
	}

	total := newSurfaceCounts(len(idx.surfaces))
	var totalDocs, totalToks uint64
	for w := 0; w < workers; w++ {
		total.merge(workerResults[w])
		totalDocs += workerDocs[w]
		totalToks += workerToks[w]
	}
	return total, totalDocs, totalToks, nil
}

const inlineParquetStreamer = `
import struct, sys
import pyarrow as pa
import pyarrow.parquet as pq

out = sys.stdout.buffer
pf = pq.ParquetFile(sys.argv[1])
batch_size = int(sys.argv[2]) if len(sys.argv) >= 3 else 8192

for batch in pf.iter_batches(batch_size=batch_size, columns=["text"]):
    arr = batch.column(0)
    if len(arr) == 0:
        continue
    if arr.null_count > 0:
        arr = arr.fill_null("")
    if not (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type)):
        arr = arr.cast(pa.large_string())
    elem_sz = 4 if pa.types.is_string(arr.type) else 8
    fmt = "<i" if elem_sz == 4 else "<q"
    bufs = arr.buffers()
    off_buf, data_buf = bufs[1], bufs[2]
    n = len(arr)
    arr_off = arr.offset
    off_view = memoryview(off_buf)[arr_off * elem_sz : (arr_off + n + 1) * elem_sz]
    base_off = struct.unpack_from(fmt, off_view, 0)[0]
    last_off = struct.unpack_from(fmt, off_view, n * elem_sz)[0]
    data_len = last_off - base_off
    out.write(struct.pack("<IBQ", n, elem_sz, data_len))
    out.write(off_view)
    if data_len > 0 and data_buf is not None:
        out.write(memoryview(data_buf)[base_off:last_off])

out.write(struct.pack("<IBQ", 0xFFFFFFFF, 0, 0))
out.flush()
`

func streamSingleParquet(pythonBin, streamScript, pqPath string, batchSize int, out chan<- textBatch) error {
	var cmd *exec.Cmd
	if streamScript != "" {
		if _, err := os.Stat(streamScript); err == nil {
			cmd = exec.Command(pythonBin, streamScript, pqPath, fmt.Sprintf("%d", batchSize))
		}
	}
	if cmd == nil {
		cmd = exec.Command(pythonBin, "-c", inlineParquetStreamer, pqPath, fmt.Sprintf("%d", batchSize))
	}
	cmd.Stderr = os.Stderr
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	if err := cmd.Start(); err != nil {
		return err
	}

	r := bufio.NewReaderSize(stdout, 1<<20)
	var hdr [13]byte
	for {
		if _, err := io.ReadFull(r, hdr[:]); err != nil {
			_ = cmd.Wait()
			return fmt.Errorf("read header: %w", err)
		}
		cnt := binary.LittleEndian.Uint32(hdr[0:4])
		if cnt == 0xFFFFFFFF {
			break
		}
		elemSz := hdr[4]
		if elemSz != 4 && elemSz != 8 {
			_ = cmd.Wait()
			return fmt.Errorf("unexpected elem_sz: %d", elemSz)
		}
		dataLen := binary.LittleEndian.Uint64(hdr[5:13])

		offBytes := int(cnt+1) * int(elemSz)
		offBuf := make([]byte, offBytes)
		if _, err := io.ReadFull(r, offBuf); err != nil {
			_ = cmd.Wait()
			return fmt.Errorf("read offsets: %w", err)
		}
		data := make([]byte, dataLen)
		if dataLen > 0 {
			if _, err := io.ReadFull(r, data); err != nil {
				_ = cmd.Wait()
				return fmt.Errorf("read text data: %w", err)
			}
		}
		out <- textBatch{
			cnt:    cnt,
			elemSz: elemSz,
			offBuf: offBuf,
			data:   data,
		}
	}

	return cmd.Wait()
}
