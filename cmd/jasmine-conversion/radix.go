package main

// radixSort: 64 ビットの鍵を 8 ビットずつ下の桁から並べる (LSD)。vals があれば鍵と同じ順に動かす。
// 全部の鍵で同じ値の桁は飛ばす (語の番号の鍵は上の桁が 0)。比較のソートより大きな配列でずっと速い。
func radixSort(keys []uint64, vals []uint32) {
	n := len(keys)
	if n < 2 {
		return
	}
	var count [8][256]int
	for _, k := range keys {
		for d := 0; d < 8; d++ {
			count[d][byte(k>>(8*d))]++
		}
	}
	srcK, dstK := keys, make([]uint64, n)
	var srcV, dstV []uint32
	if vals != nil {
		srcV, dstV = vals, make([]uint32, n)
	}
	for d := 0; d < 8; d++ {
		c := &count[d]
		if c[byte(srcK[0]>>(8*d))] == n {
			continue // この桁は全部同じ
		}
		sum := 0
		for i := 0; i < 256; i++ {
			c[i], sum = sum, sum+c[i]
		}
		sh := uint(8 * d)
		if vals != nil {
			for i, k := range srcK {
				b := byte(k >> sh)
				dstK[c[b]] = k
				dstV[c[b]] = srcV[i]
				c[b]++
			}
			srcV, dstV = dstV, srcV
		} else {
			for _, k := range srcK {
				b := byte(k >> sh)
				dstK[c[b]] = k
				c[b]++
			}
		}
		srcK, dstK = dstK, srcK
	}
	// 並べ終えた列が呼び出し側の配列でなければ書き戻す
	if &srcK[0] != &keys[0] {
		copy(keys, srcK)
		if vals != nil {
			copy(vals, srcV)
		}
	}
}
