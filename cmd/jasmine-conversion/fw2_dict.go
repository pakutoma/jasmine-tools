package main

import (
	"bufio"
	"encoding/binary"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode/utf8"
)

const (
	revMagic = "KKCRD01\x00"
)

type revEntry struct {
	surf string
	yomi string
	lid  int16
	rid  int16
	cost int32
}

type revDictData struct {
	maxLen  int
	nounIdx int
	numIdx  int
	entries []revEntry
}

func isRevDigit(r rune) bool {
	return (r >= '0' && r <= '9') || (r >= '０' && r <= '９')
}

func isRevLatin(r rune) bool {
	return (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z') || (r >= 'Ａ' && r <= 'Ｚ') || (r >= 'ａ' && r <= 'ｚ')
}

// toKanjiNumber: KkcReverseConvertTest.toKanjiNumber と完全同一 (1..9999 の算用数字を位取り漢数字に)。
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
	units := [3]struct {
		val int
		ch  rune
	}{
		{1000, '千'},
		{100, '百'},
		{10, '十'},
	}
	for _, u := range units {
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

func toKanjiNumberInt(v int) string {
	const kj = "〇一二三四五六七八九"
	kjRunes := []rune(kj)
	var sb strings.Builder
	x := v
	units := [3]struct {
		val int
		ch  rune
	}{
		{1000, '千'},
		{100, '百'},
		{10, '十'},
	}
	for _, u := range units {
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
	return sb.String()
}

func loadRevDictBin(path string) *revDictData {
	f, err := os.Open(path)
	check(err)
	defer f.Close()
	r := bufio.NewReaderSize(f, 1<<20)

	var magic [8]byte
	_, err = io.ReadFull(r, magic[:])
	check(err)
	if string(magic[:]) != revMagic {
		panic("bad rev_dict.bin magic")
	}
	var hdr [16]byte
	_, err = io.ReadFull(r, hdr[:])
	check(err)
	n := int(binary.LittleEndian.Uint32(hdr[0:4]))
	maxLen := int(binary.LittleEndian.Uint32(hdr[4:8]))
	nounIdx := int(int32(binary.LittleEndian.Uint32(hdr[8:12])))
	numIdx := int(int32(binary.LittleEndian.Uint32(hdr[12:16])))

	entries := make([]revEntry, n)
	var recBuf [12]byte
	for i := 0; i < n; i++ {
		_, err = io.ReadFull(r, recBuf[:])
		check(err)
		lid := int16(binary.LittleEndian.Uint16(recBuf[0:2]))
		rid := int16(binary.LittleEndian.Uint16(recBuf[2:4]))
		cost := int32(binary.LittleEndian.Uint32(recBuf[4:8]))
		sLen := int(binary.LittleEndian.Uint16(recBuf[8:10]))
		yLen := int(binary.LittleEndian.Uint16(recBuf[10:12]))

		buf := make([]byte, sLen+yLen)
		_, err = io.ReadFull(r, buf)
		check(err)
		entries[i] = revEntry{
			surf: string(buf[:sLen]),
			yomi: string(buf[sLen:]),
			lid:  lid,
			rid:  rid,
			cost: cost,
		}
	}
	return &revDictData{
		maxLen:  maxLen,
		nounIdx: nounIdx,
		numIdx:  numIdx,
		entries: entries,
	}
}

func loadCharKeep(path string) []byte {
	b, err := os.ReadFile(path)
	check(err)
	if len(b) != 0x110000 {
		panic(fmt.Sprintf("bad char_keep.bin len=%d", len(b)))
	}
	return b
}

func loadConnBin(path string, size int) []int32 {
	raw, err := os.ReadFile(path)
	check(err)
	if len(raw) != size*size*4 {
		panic(fmt.Sprintf("connection.bin size mismatch: %d vs %d", len(raw), size*size*4))
	}
	m := make([]int32, size*size)
	for i := range m {
		m[i] = int32(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return m
}

func cmdBuildVocab(args []string) {
	fs := flag.NewFlagSet("build-vocab", flag.ExitOnError)
	assets := defaultAssetsDir()
	dictPath := fs.String("dict", filepath.Join(assets, "rev_dict.bin"), "rev_dict.bin path")
	charKeepPath := fs.String("charkeep", filepath.Join(assets, "char_keep.bin"), "char_keep.bin path")
	vecPath := fs.String("vec", "", "existing vectors.tsv path (optional)")
	outPath := fs.String("out", filepath.Join(assets, "fixed_vocab.txt"), "output fixed_vocab.txt path")
	check(fs.Parse(args))

	dict := loadRevDictBin(*dictPath)
	charKeep := loadCharKeep(*charKeepPath)

	vocabSet := make(map[string]struct{}, 1_800_000)
	add := func(s string) {
		if s == "" || strings.ContainsAny(s, "\t\r\n") {
			return
		}
		vocabSet[s] = struct{}{}
	}

	// 1. 辞書全表記 (numClass 適用) と先頭漢数字リスト用セット
	kanjiSet := make(map[string]struct{}, 9999)
	for v := 1; v <= 9999; v++ {
		kanjiSet[toKanjiNumberInt(v)] = struct{}{}
	}
	isKanjiNumRune := func(r rune) bool {
		switch r {
		case '〇', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十', '百', '千':
			return true
		}
		return false
	}

	seenRawSurf := make(map[string]struct{}, 1_500_000)
	kanjiExpanded := 0
	for _, e := range dict.entries {
		if _, ok := seenRawSurf[e.surf]; ok {
			continue
		}
		seenRawSurf[e.surf] = struct{}{}
		add(numClass(e.surf))

		// 2. 先頭が漢数字(1..9999) + 接尾辞の展開 ("0".."0000" + numClass(rest))
		r0, _ := utf8.DecodeRuneInString(e.surf)
		if isKanjiNumRune(r0) {
			rs := []rune(e.surf)
			maxP := min(len(rs)-1, 7) // 最長 "九千九百九十九" = 7文字
			for p := 1; p <= maxP; p++ {
				if !isKanjiNumRune(rs[p-1]) {
					break
				}
				if _, ok := kanjiSet[string(rs[:p])]; ok {
					restNC := numClass(string(rs[p:]))
					for z := 1; z <= 4; z++ {
						add(strings.Repeat("0", z) + restNC)
					}
					kanjiExpanded++
				}
			}
		}
	}

	// 3. <X> および数字連なり "0" * 1..512
	add("<X>")
	for L := 1; L <= 512; L++ {
		add(strings.Repeat("0", L))
	}

	// 4. vectors.tsv の全見出し語
	vecCount := 0
	if *vecPath != "" {
		vf, err := os.Open(*vecPath)
		check(err)
		sc := bufio.NewScanner(vf)
		sc.Buffer(make([]byte, 1<<20), 1<<24)
		for sc.Scan() {
			w, _, ok := strings.Cut(sc.Text(), "\t")
			if ok {
				add(w)
				vecCount++
			}
		}
		check(sc.Err())
		check(vf.Close())
	}

	// 5. 未知1文字フォールバック用 BMP 非サロゲート・非除外 1文字
	bmpSingles := 0
	for cp := 0; cp <= 0xFFFF; cp++ {
		if cp >= 0xD800 && cp <= 0xDFFF {
			continue
		}
		fl := charKeep[cp]
		if (fl&1) != 0 || (fl&2) != 0 {
			continue
		}
		r := rune(cp)
		if isRevDigit(r) || isRevLatin(r) {
			continue
		}
		add(string(r))
		bmpSingles++
	}

	// 6. <UNK> を除いてソートし、末尾に <UNK> を配置
	delete(vocabSet, "<UNK>")
	words := make([]string, 0, len(vocabSet)+1)
	for w := range vocabSet {
		words = append(words, w)
	}
	slices.Sort(words)
	words = append(words, "<UNK>")

	V := len(words)
	maxAllowed := (1 << shift) - 3 // V + 2 < 2^21
	fmt.Printf("fixed_vocab stats: raw_surfs=%d kanji_prefixes=%d vec=%d bmp_1ch=%d total_V=%d limit=%d\n",
		len(seenRawSurf), kanjiExpanded, vecCount, bmpSingles, V, maxAllowed)
	if V > maxAllowed {
		panic(fmt.Sprintf("VOCAB SIZE EXCEEDED shift=%d limit: V=%d > %d", shift, V, maxAllowed))
	}

	f, err := os.Create(*outPath)
	check(err)
	bw := bufio.NewWriterSize(f, 1<<22)
	for _, w := range words {
		_, err = bw.WriteString(w)
		check(err)
		err = bw.WriteByte('\n')
		check(err)
	}
	check(bw.Flush())
	check(f.Close())
	fmt.Printf("wrote %s (V=%d)\n", *outPath, V)
}
