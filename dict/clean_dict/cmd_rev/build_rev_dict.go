package main

import (
	"bufio"
	"encoding/binary"
	"flag"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
	"unicode/utf16"
)

type dictKey struct {
	surf string
	lid  int16
	rid  int16
}

type rawEntry struct {
	surf string
	yomi string
	lid  int16
	rid  int16
	cost int32
}

func utf16Len(s string) int {
	n := 0
	for _, r := range s {
		n += utf16.RuneLen(r)
	}
	return n
}

func cmdBuildRevDict(args []string) {
	fs := flag.NewFlagSet("build-rev-dict", flag.ExitOnError)
	sysPath := fs.String("sys", "", "mozc_system.tsv (required)")
	extPath := fs.String("ext", "", "clean_selected.tsv (optional)")
	outPath := fs.String("out", "", "output rev_dict.bin (required)")
	if err := fs.Parse(args); err != nil {
		panic(err)
	}
	if *sysPath == "" || *outPath == "" {
		fmt.Fprintln(os.Stderr, "usage: clean_dict_rev build-rev-dict -sys <mozc_system.tsv> -out <rev_dict.bin> [-ext <clean_selected.tsv>]")
		os.Exit(2)
	}

	best := make(map[dictKey]rawEntry, 2_200_000)
	add := func(yomi, surf string, lid, rid int16, cost int32) {
		k := dictKey{surf: surf, lid: lid, rid: rid}
		if cur, ok := best[k]; !ok || cost < cur.cost {
			best[k] = rawEntry{surf: surf, yomi: yomi, lid: lid, rid: rid, cost: cost}
		}
	}

	readFile := func(path string, isExt bool) int {
		f, err := os.Open(path)
		if err != nil {
			panic(err)
		}
		defer f.Close()
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<22)
		n := 0
		for sc.Scan() {
			p := strings.Split(sc.Text(), "\t")
			var yomi, surf string
			var lid, rid, cost int
			var err error
			if !isExt {
				if len(p) == 5 {
					yomi, surf = p[0], p[1]
					lid, err = strconv.Atoi(p[2])
					if err != nil { panic(err) }
					rid, err = strconv.Atoi(p[3])
					if err != nil { panic(err) }
					cost, err = strconv.Atoi(p[4])
					if err != nil { panic(err) }
				} else if len(p) == 6 && p[2] == "SPELLING_CORRECTION" {
					yomi, surf = p[0], p[1]+"\t"+p[2]
					lid, _ = strconv.Atoi(p[3])
					rid, _ = strconv.Atoi(p[4])
					cost, _ = strconv.Atoi(p[5])
				} else {
					continue
				}
			} else {
				if len(p) < 6 {
					continue
				}
				yomi, surf = p[1], p[2]
				lid, _ = strconv.Atoi(p[3])
				rid, _ = strconv.Atoi(p[4])
				cost, _ = strconv.Atoi(p[5])
			}
			add(yomi, surf, int16(lid), int16(rid), int32(cost))
			n++
		}
		if err := sc.Err(); err != nil {
			panic(err)
		}
		return n
	}

	nSys := readFile(*sysPath, false)
	nExt := 0
	if *extPath != "" {
		nExt = readFile(*extPath, true)
	}

	entries := make([]rawEntry, 0, len(best))
	maxLen := 1
	for _, e := range best {
		entries = append(entries, e)
		l := utf16Len(e.surf)
		if l > maxLen {
			maxLen = l
		}
	}
	if maxLen > 32 {
		maxLen = 32
	}

	sort.Slice(entries, func(i, j int) bool {
		return entries[i].surf < entries[j].surf
	})

	minEntry := func(target string) int {
		idx := sort.Search(len(entries), func(i int) bool {
			return entries[i].surf >= target
		})
		bestIdx := -1
		bestCost := int32(1 << 30)
		for k := idx; k < len(entries) && entries[k].surf == target; k++ {
			if entries[k].cost < bestCost {
				bestCost = entries[k].cost
				bestIdx = k
			}
		}
		if bestIdx < 0 {
			panic("missing entry for " + target)
		}
		return bestIdx
	}

	nounIdx := minEntry("テスト")
	numIdx := minEntry("一")

	outF, err := os.Create(*outPath)
	if err != nil {
		panic(err)
	}
	bw := bufio.NewWriterSize(outF, 4<<20)
	_, _ = bw.WriteString("KKCRD01\x00")
	var hdr [16]byte
	binary.LittleEndian.PutUint32(hdr[0:4], uint32(len(entries)))
	binary.LittleEndian.PutUint32(hdr[4:8], uint32(maxLen))
	binary.LittleEndian.PutUint32(hdr[8:12], uint32(int32(nounIdx)))
	binary.LittleEndian.PutUint32(hdr[12:16], uint32(int32(numIdx)))
	_, _ = bw.Write(hdr[:])

	var rec [12]byte
	for _, e := range entries {
		binary.LittleEndian.PutUint16(rec[0:2], uint16(e.lid))
		binary.LittleEndian.PutUint16(rec[2:4], uint16(e.rid))
		binary.LittleEndian.PutUint32(rec[4:8], uint32(e.cost))
		binary.LittleEndian.PutUint16(rec[8:10], uint16(len(e.surf)))
		binary.LittleEndian.PutUint16(rec[10:12], uint16(len(e.yomi)))
		_, _ = bw.Write(rec[:])
		_, _ = bw.WriteString(e.surf)
		_, _ = bw.WriteString(e.yomi)
	}
	if err := bw.Flush(); err != nil {
		panic(err)
	}
	outF.Close()
	fmt.Printf("wrote %s: sys=%d ext=%d dedup_entries=%d maxLen=%d nounIdx=%d numIdx=%d\n",
		*outPath, nSys, nExt, len(entries), maxLen, nounIdx, numIdx)
}
