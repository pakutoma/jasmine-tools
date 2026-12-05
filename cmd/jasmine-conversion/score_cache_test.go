package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestScoreCacheRoundtrip(t *testing.T) {
	tmp := t.TempDir()
	vals := []float32{0.0, 1.25, 3.5, 1024.75, 1e-5, 99999.5}

	// 1) 初回: キャッシュミス -> 書き出し -> close でアトミック確定
	r, w := openScoreCache(tmp, "test_tbl", int64(len(vals)))
	if r != nil || w == nil {
		t.Fatalf("expected cache miss writer, got r=%v w=%v", r, w)
	}
	w.writeSlice(vals[:4])
	w.writeOne(vals[4])
	w.writeOne(vals[5])
	w.close()

	// 2) 2回目: キャッシュヒット -> 完全一致読み込み
	r2, w2 := openScoreCache(tmp, "test_tbl", int64(len(vals)))
	if r2 == nil || w2 != nil {
		t.Fatalf("expected cache hit reader, got r=%v w=%v", r2, w2)
	}
	got := make([]float32, 4)
	r2.readInto(got)
	got = append(got, r2.readOne(), r2.readOne())
	r2.close()
	for i := range vals {
		if got[i] != vals[i] {
			t.Fatalf("idx %d: got=%v want=%v", i, got[i], vals[i])
		}
	}

	// 3) 件数不一致時はキャッシュヒットさせず安全に再構築モードへ入る
	r3, w3 := openScoreCache(tmp, "test_tbl", int64(len(vals)+1))
	if r3 != nil || w3 == nil {
		t.Fatalf("expected miss on size mismatch, got r=%v w=%v", r3, w3)
	}
	_ = w3.f.Close()
	_ = os.Remove(filepath.Join(tmp, "test_tbl_scores.f32.tmp"))
}
