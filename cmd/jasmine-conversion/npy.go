package main

// .npy の読み (大きい表はメモリに写像して、複数の goroutine で共有する) と .npz の書き出し。

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"fmt"
	"os"
	"regexp"
	"strconv"
	"strings"
	"unsafe"
)

type npyArray struct {
	descr string
	shape []int
	data  []byte // 中身 (ヘッダの後ろ)
}

var npyDict = regexp.MustCompile(`'descr':\s*'([^']+)'.*'shape':\s*\(([^)]*)\)`)

// mmapNpy: .npy を読み取り専用でメモリに写像する (閉じない。プロセスの終わりまで使う)。
func mmapNpy(path string) npyArray {
	f, err := os.Open(path)
	check(err)
	st, err := f.Stat()
	check(err)
	size := st.Size()
	var data []byte
	if size > 0 {
		data = mmapReadOnly(f, size)
	}
	return parseNpy(data, path)
}

func readNpy(path string) npyArray {
	data, err := os.ReadFile(path)
	check(err)
	return parseNpy(data, path)
}

func parseNpy(data []byte, path string) npyArray {
	if len(data) < 10 || string(data[:6]) != "\x93NUMPY" {
		panic("not npy: " + path)
	}
	var hl, off int
	if data[6] == 1 {
		hl, off = int(binary.LittleEndian.Uint16(data[8:])), 10
	} else {
		hl, off = int(binary.LittleEndian.Uint32(data[8:])), 12
	}
	m := npyDict.FindStringSubmatch(string(data[off : off+hl]))
	if m == nil {
		panic("bad npy header: " + path)
	}
	var shape []int
	for _, s := range strings.Split(m[2], ",") {
		if s = strings.TrimSpace(s); s != "" {
			n, err := strconv.Atoi(s)
			check(err)
			shape = append(shape, n)
		}
	}
	return npyArray{descr: m[1], shape: shape, data: data[off+hl:]}
}

func (a npyArray) n() int {
	n := 1
	for _, s := range a.shape {
		n *= s
	}
	return n
}

func asSlice[T any](a npyArray, descr string) []T {
	if a.descr != descr {
		panic(fmt.Sprintf("npy dtype %s, want %s", a.descr, descr))
	}
	if a.n() == 0 {
		return nil
	}
	return unsafe.Slice((*T)(unsafe.Pointer(&a.data[0])), a.n())
}

// ---------------------------------------------------------------- .npz

type npzEntry struct {
	name  string
	descr string
	shape []int
	data  []byte
}

func npyHeaderBytes(descr string, shape []int) []byte {
	sh := make([]string, len(shape))
	for i, s := range shape {
		sh[i] = strconv.Itoa(s)
	}
	shs := strings.Join(sh, ", ")
	if len(shape) == 1 {
		shs += ","
	}
	dict := fmt.Sprintf("{'descr': '%s', 'fortran_order': False, 'shape': (%s), }", descr, shs)
	total := 10 + len(dict) + 1
	h := dict + strings.Repeat(" ", (64-total%64)%64) + "\n"
	var b bytes.Buffer
	b.WriteString("\x93NUMPY\x01\x00")
	binary.Write(&b, binary.LittleEndian, uint16(len(h)))
	b.WriteString(h)
	return b.Bytes()
}

func npyBytes(descr string, shape []int, data []byte) []byte {
	hdr := npyHeaderBytes(descr, shape)
	out := make([]byte, len(hdr)+len(data))
	copy(out, hdr)
	copy(out[len(hdr):], data)
	return out
}

func toBytes[T any](s []T) []byte {
	if len(s) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*int(unsafe.Sizeof(s[0])))
}

// unicodeArray: Python の str の配列 ('<U最大の長さ'、1 字 4 バイト)。
func unicodeArray(ss []string) (string, []byte) {
	width := 1
	rs := make([][]rune, len(ss))
	for i, s := range ss {
		rs[i] = []rune(s)
		width = max(width, len(rs[i]))
	}
	b := make([]byte, 4*width*len(ss))
	for i, r := range rs {
		for j, c := range r {
			binary.LittleEndian.PutUint32(b[4*(i*width+j):], uint32(c))
		}
	}
	return fmt.Sprintf("<U%d", width), b
}

func decodeUnicodeArray(a npyArray) []string {
	if !strings.HasPrefix(a.descr, "<U") {
		panic("not unicode npy: " + a.descr)
	}
	width, err := strconv.Atoi(a.descr[2:])
	check(err)
	n := a.n()
	out := make([]string, n)
	var runes []rune
	for i := 0; i < n; i++ {
		runes = runes[:0]
		base := i * width * 4
		for j := 0; j < width; j++ {
			c := rune(binary.LittleEndian.Uint32(a.data[base+j*4:]))
			if c == 0 {
				break
			}
			runes = append(runes, c)
		}
		out[i] = string(runes)
	}
	return out
}

func writeNpz(path string, entries []npzEntry) {
	f, err := os.Create(path)
	check(err)
	z := zip.NewWriter(f)
	for _, e := range entries {
		w, err := z.CreateHeader(&zip.FileHeader{Name: e.name + ".npy", Method: zip.Store})
		check(err)
		_, err = w.Write(npyHeaderBytes(e.descr, e.shape))
		check(err)
		if len(e.data) > 0 {
			_, err = w.Write(e.data)
			check(err)
		}
	}
	check(z.Close())
	check(f.Close())
}
