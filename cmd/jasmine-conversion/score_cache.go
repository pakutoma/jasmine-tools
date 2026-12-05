package main

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"unsafe"
)

// scoreCacheStream は prune-apply のテーブル別メタスコア (float32 配列, 入力 .npy と厳密 1:1 順) を
// NAS 等へストリーミング永続化・再利用するためのリーダ/ライタ。
type scoreCacheReader struct {
	f      *os.File
	r      *bufio.Reader
	path   string
	expect int64
	readN  int64
}

type scoreCacheWriter struct {
	f       *os.File
	w       *bufio.Writer
	tmpPath string
	dstPath string
	expect  int64
	wroteN  int64
}

func openScoreCache(cacheDir, name string, expectN int64) (*scoreCacheReader, *scoreCacheWriter) {
	if cacheDir == "" || expectN <= 0 {
		return nil, nil
	}
	check(os.MkdirAll(cacheDir, 0o755))
	dst := filepath.Join(cacheDir, name+"_scores.f32")
	wantBytes := expectN * 4
	if fi, err := os.Stat(dst); err == nil && !fi.IsDir() && fi.Size() == wantBytes {
		f, err := os.Open(dst)
		check(err)
		fmt.Printf("[score-cache:HIT] %s (n=%d, %.2fGB)\n", dst, expectN, float64(wantBytes)/1e9)
		return &scoreCacheReader{
			f:      f,
			r:      bufio.NewReaderSize(f, 8<<20),
			path:   dst,
			expect: expectN,
		}, nil
	}
	tmp := dst + ".tmp"
	f, err := os.Create(tmp)
	check(err)
	fmt.Printf("[score-cache:BUILD] %s (n=%d, %.2fGB)\n", dst, expectN, float64(wantBytes)/1e9)
	return nil, &scoreCacheWriter{
		f:       f,
		w:       bufio.NewWriterSize(f, 8<<20),
		tmpPath: tmp,
		dstPath: dst,
		expect:  expectN,
	}
}

func (sr *scoreCacheReader) readInto(dst []float32) {
	if len(dst) == 0 {
		return
	}
	buf := unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), len(dst)*4)
	_, err := io.ReadFull(sr.r, buf)
	check(err)
	sr.readN += int64(len(dst))
}

func (sr *scoreCacheReader) readOne() float32 {
	var b [4]byte
	_, err := io.ReadFull(sr.r, b[:])
	check(err)
	sr.readN++
	return math.Float32frombits(binary.LittleEndian.Uint32(b[:]))
}

func (sr *scoreCacheReader) close() {
	if sr == nil {
		return
	}
	err := sr.f.Close()
	check(err)
	if sr.readN != sr.expect {
		panic(fmt.Sprintf("scoreCacheReader %s short read: got=%d expect=%d", sr.path, sr.readN, sr.expect))
	}
}

func (sw *scoreCacheWriter) writeSlice(src []float32) {
	if len(src) == 0 {
		return
	}
	buf := unsafe.Slice((*byte)(unsafe.Pointer(&src[0])), len(src)*4)
	_, err := sw.w.Write(buf)
	check(err)
	sw.wroteN += int64(len(src))
}

func (sw *scoreCacheWriter) writeOne(v float32) {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
	_, err := sw.w.Write(b[:])
	check(err)
	sw.wroteN++
}

func (sw *scoreCacheWriter) close() {
	if sw == nil {
		return
	}
	check(sw.w.Flush())
	check(sw.f.Close())
	if sw.wroteN != sw.expect {
		_ = os.Remove(sw.tmpPath)
		panic(fmt.Sprintf("scoreCacheWriter %s count mismatch: wrote=%d expect=%d", sw.dstPath, sw.wroteN, sw.expect))
	}
	_ = os.Remove(sw.dstPath)
	check(os.Rename(sw.tmpPath, sw.dstPath))
	fmt.Printf("[score-cache:SAVED] %s (n=%d)\n", sw.dstPath, sw.wroteN)
}
