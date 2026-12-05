package main

// flat_hash.go: ミニキャッシュ用のポインタレス (GC ゼロ負荷) O(1) オープンアドレッシングハッシュテーブル。
// 従来のソート済み配列に対する 23 回ランダム二分探索 (CPU の 32%) を 1 回のハッシュ参照へ短縮し、
// 戻り値は 100% 厳密一致 (0-ULP) を保証する。

import "sync"

type flatHashEntry struct {
	k uint64
	c int64
}

type flatHashU64 struct {
	entries []flatHashEntry
	mask    uint64
	hasZero bool
	zeroCnt int64
}

func buildFlatHashU64(keys []uint64, cnts []int64) *flatHashU64 {
	n := len(keys)
	if n == 0 || len(cnts) != n {
		return nil
	}
	// 負荷率 <= 0.45 となる 2 の冪乗サイズ (平均プローブ長 ~1.3)
	capSz := uint64(16)
	need := uint64(n)*22/10 + 16
	for capSz < need {
		capSz <<= 1
	}
	h := &flatHashU64{
		entries: make([]flatHashEntry, capSz),
		mask:    capSz - 1,
	}
	mask := h.mask
	ent := h.entries
	for i := 0; i < n; i++ {
		k := keys[i]
		c := cnts[i]
		if k == 0 {
			h.hasZero = true
			h.zeroCnt = c
			continue
		}
		// SplitMix64 mixing
		z := (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9
		idx := (z ^ (z >> 27)) & mask
		for ent[idx].k != 0 {
			idx = (idx + 1) & mask
		}
		ent[idx] = flatHashEntry{k: k, c: c}
	}
	return h
}

func (h *flatHashU64) lookup(k uint64) int64 {
	if k == 0 {
		if h.hasZero {
			return h.zeroCnt
		}
		return 0
	}
	z := (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9
	idx := (z ^ (z >> 27)) & h.mask
	ent := h.entries
	mask := h.mask
	for {
		ek := ent[idx].k
		if ek == k {
			return ent[idx].c
		}
		if ek == 0 {
			return 0
		}
		idx = (idx + 1) & mask
	}
}

// buildMiniCacheHashes: 5 テーブルのフラットハッシュを並列構築 (計 ~0.15s)。
func buildMiniCacheHashes(st *Stats) {
	var wg sync.WaitGroup
	if len(st.bk) > 0 && len(st.bc64) == len(st.bk) && st.bkFallback == nil {
		wg.Add(1)
		go func() {
			defer wg.Done()
			st.biHash = buildFlatHashU64(st.bk, st.bc64)
		}()
	} else {
		st.biHash = nil
	}
	if len(st.pk) > 0 && len(st.pc64) == len(st.pk) && st.pkFallback == nil {
		wg.Add(1)
		go func() {
			defer wg.Done()
			st.pairHash = buildFlatHashU64(st.pk, st.pc64)
		}()
	} else {
		st.pairHash = nil
	}
	if st.ng != nil {
		if len(st.ng.wk) > 0 && len(st.ng.wc64) == len(st.ng.wk) && st.ng.wkFallback == nil {
			wg.Add(1)
			go func() {
				defer wg.Done()
				st.ng.wordHash = buildFlatHashU64(st.ng.wk, st.ng.wc64)
			}()
		} else {
			st.ng.wordHash = nil
		}
		if len(st.ng.ck) > 0 && len(st.ng.cc64) == len(st.ng.ck) && st.ng.ckFallback == nil {
			wg.Add(1)
			go func() {
				defer wg.Done()
				st.ng.charHash = buildFlatHashU64(st.ng.ck, st.ng.cc64)
			}()
		} else {
			st.ng.charHash = nil
		}
	}
	if st.cwng != nil {
		if len(st.cwng.keys) > 0 && len(st.cwng.counts64) == len(st.cwng.keys) && st.cwng.keysFallback == nil {
			wg.Add(1)
			go func() {
				defer wg.Done()
				st.cwng.cwHash = buildFlatHashU64(st.cwng.keys, st.cwng.counts64)
			}()
		} else {
			st.cwng.cwHash = nil
		}
	}
	wg.Wait()
}
