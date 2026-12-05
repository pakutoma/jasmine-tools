package main

// bench / evalset: 格子の上で JasmineConversion の変換を回して評価する (tools/kkc_draft.py の cmd_bench、tools/kkc_draft_evalset.py)。
// D0 (Mozc の 1 位) から始めて左から判断し、GBDT の 1 位が D0 の語と違えば替えて、残りを Mozc のコストで解き直す。
// しきい値は valid で決める。モデルは Python (LightGBM) で学習したもの (models/<組>.txt)。

import (
	"archive/zip"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

var variants = map[string][]string{
	"B-ngram":     {"mozc", "local", "cooc", "right", "ngram", "cngram"},
	"B-w2v+ngram": {"mozc", "local", "cooc", "right", "vec_w2v", "ngram", "cngram"},
	"B-w2v":       {"mozc", "local", "cooc", "right", "vec_w2v"},
	"B-novec":     {"mozc", "local", "cooc", "right"},
	// 右の文脈 (10/29、ユーザー「先に右文脈のbcを実装しますか」): rfar = (c) 文末までの共起、ralt = (b) 続きの上位 k 通り
	"B-ngram+rc":      {"mozc", "local", "cooc", "right", "ngram", "cngram", "rfar"},
	"B-ngram+rb":      {"mozc", "local", "cooc", "right", "ngram", "cngram", "ralt"},
	"B-ngram+rbc":     {"mozc", "local", "cooc", "right", "ngram", "cngram", "rfar", "ralt"},
	"B-w2v+ngram+rbc": {"mozc", "local", "cooc", "right", "vec_w2v", "ngram", "cngram", "rfar", "ralt"},
	// 連接のコスト (10/30、ユーザー「GBDTのconnを入れてもらえますか」): 前の語 → 候補、候補 → 続きの 1 語目、と D0 との差
	"B-w2v+ngram+rbc+conn": {"mozc", "local", "cooc", "right", "vec_w2v", "ngram", "cngram", "rfar", "ralt", "conn"},
	// 共起を抜く (10/29、ユーザー「Bから共起を抜いてw2vとngram（とrbc）を入れたものも計測して」「右の共起も抜いてください」)。
	// -cooc は左文脈との共起 (cooc) と右の 2 語との共起 (right) を抜き、rbc は残す。-pair は共起の表を一切使わない
	// (続きの文末までの共起 rfar と、続きの 5 通りの共起 ralt.pmi_max も抜く)。"!" で始まるものはその列を外す
	"B-w2v+ngram+rbc-cooc": {"mozc", "local", "vec_w2v", "ngram", "cngram", "rfar", "ralt"},
	"B-w2v+ngram+rb-pair":  {"mozc", "local", "vec_w2v", "ngram", "cngram", "ralt", "!ralt.pmi_max"},
}

func featureNames(st *Stats) []string {
	names := []string{
		"mozc.la_gap", "mozc.la_rank", "mozc.is_d0", "mozc.word_cost", "mozc.read_len", "mozc.surf_len",
		"mozc.same_span", "mozc.region_start", "mozc.n_cands", "mozc.n_left", "mozc.kanji", "mozc.kata", "mozc.hira",
		"local.log_uni", "local.log_df", "local.bi_prev", "local.bi_next",
		"local.d_log_uni", "local.d_log_df", "local.d_bi_prev", "local.d_bi_next",
		"cooc.pmi_max", "cooc.pmi_mean", "cooc.pmi_max_n2", "cooc.n_pairs", "cooc.log_n_max",
		"cooc.d_pmi_max", "cooc.d_pmi_mean", "cooc.d_pmi_max_n2", "cooc.d_n_pairs", "cooc.d_log_n_max",
		"lnear.pmi_max", "lnear.n_pairs", "lnear.d_pmi_max", "lnear.d_n_pairs",
		"right.pmi_max", "right.n_pairs", "right.d_pmi_max", "right.d_n_pairs",
	}
	if st.vec != nil {
		names = append(names,
			"vec_w2v.cos_mean", "vec_w2v.cos_max", "vec_w2v.rcos_mean", "vec_w2v.rcos_max", "vec_w2v.cos_prev", "vec_w2v.cos_next",
			"vec_w2v.d_cos_mean", "vec_w2v.d_cos_max", "vec_w2v.d_rcos_mean", "vec_w2v.d_rcos_max", "vec_w2v.d_cos_prev", "vec_w2v.d_cos_next",
		)
	}
	names = append(names,
		"ngram.lp_c", "ngram.lp_n1", "ngram.lp_n2", "ngram.lp_mean",
		"ngram.d_lp_mean", "ngram.lp_c_minus_d0", "ngram.d_lp_n1", "ngram.d_lp_n2",
		"ngram.log_tri_c", "ngram.log_tri_n1", "ngram.log_tri_n2",
		"ngram.d_log_tri_c", "ngram.d_log_tri_n1", "ngram.d_log_tri_n2",
		"ngram.n_terms",
		"cngram.lp_first", "cngram.lp_word_mean", "cngram.lp_next_first", "cngram.lp_next_mean", "cngram.lp_window_mean", "cngram.lp_window_sum",
		"cngram.d_lp_first", "cngram.d_lp_word_mean", "cngram.d_lp_next_first", "cngram.d_lp_next_mean", "cngram.d_lp_window_mean", "cngram.d_lp_window_sum",
		"rfar.pmi_max", "rfar.pmi_mean", "rfar.pmi_max_n2", "rfar.n_pairs", "rfar.log_n_max", "rfar.n_words",
		"rfar.d_pmi_max", "rfar.d_pmi_mean", "rfar.d_pmi_max_n2", "rfar.d_n_pairs", "rfar.d_log_n_max",
		"ralt.lp_max", "ralt.clp_max", "ralt.pmi_max",
		"ralt.d_lp_max", "ralt.d_clp_max", "ralt.d_pmi_max",
		"ralt.lp_gain", "ralt.clp_gain", "ralt.pmi_gain",
	)
	if st.vec != nil {
		names = append(names, "ralt.cos_max", "ralt.d_cos_max", "ralt.cos_gain")
	}
	names = append(names, "conn.prev", "conn.next", "conn.d_prev", "conn.d_next")
	names = append(names, "lag.la_no_wcost")
	names = append(names, ablLrPmiCols...)
	if st.vec != nil {
		names = append(names, ablLrCosCols...)
	}
	names = append(names, ablCbndCols...)
	names = append(names, ablMitCols...)
	if st.vec != nil {
		names = append(names, ablMitVecCols...)
	}
	if st.cwng != nil {
		names = append(names, cwnCols...)
	}
	names = append(names, ctypeCols...)
	if st.vec != nil && st.vecOut != nil {
		names = append(names, w2v2Cols...)
	}
	return names
}

var (
	ablLrPmiCols = []string{
		"lr.n_words",
		"lr.pmi_max", "lr.d_pmi_max",
		"lr.d_pmi_max_zero",
		"lr.pmi_2nd", "lr.d_pmi_2nd",
		"lr.pmi_pos_2nd", "lr.d_pmi_pos_2nd",
		"lr.pmi_top2_sum", "lr.d_pmi_top2_sum",
		"lr.pmi_pos_sum", "lr.d_pmi_pos_sum",
	}
	ablLrCosCols = []string{
		"lr.cos_max", "lr.d_cos_max",
		"lr.cos_2nd", "lr.d_cos_2nd",
		"lr.cos_top2_sum", "lr.d_cos_top2_sum",
		"lr.cos_pos_sum", "lr.d_cos_pos_sum",
	}
	ablCbndCols = []string{
		"cbnd.left_lp", "cbnd.d_left_lp",
		"cbnd.left_rev_lp", "cbnd.d_left_rev_lp",
		"cbnd.left_pmi", "cbnd.d_left_pmi",
		"cbnd.left_pmi_zero", "cbnd.d_left_pmi_zero",
		"cbnd.right_lp", "cbnd.d_right_lp",
		"cbnd.right_rev_lp", "cbnd.d_right_rev_lp",
		"cbnd.right_pmi", "cbnd.d_right_pmi",
		"cbnd.right_pmi_zero", "cbnd.d_right_pmi_zero",
		"cbnd.both_lp_sum", "cbnd.d_both_lp_sum",
		"cbnd.both_pmi_sum", "cbnd.d_both_pmi_sum",
	}
	ablMitCols = []string{
		"mozc.cand_end", "mozc.d_cand_end",
		"cooc.sppmi_max", "cooc.d_sppmi_max", "cooc.sppmi_mean", "cooc.d_sppmi_mean", "cooc.sppmi_decay_sum", "cooc.d_sppmi_decay_sum",
		"lnear.sppmi_max", "lnear.d_sppmi_max",
		"right.sppmi_max", "right.d_sppmi_max",
		"rfar.sppmi_max", "rfar.d_sppmi_max", "rfar.sppmi_mean", "rfar.d_sppmi_mean", "rfar.sppmi_decay_sum", "rfar.d_sppmi_decay_sum",
		"ralt.sppmi_max", "ralt.d_sppmi_max", "ralt.sppmi_gain",
		"ralt.clp_max_full", "ralt.d_clp_max_full", "ralt.clp_gain_z",
		"ralt.wlp_max", "ralt.d_wlp_max", "ralt.lp_max_eos", "ralt.d_lp_max_eos", "ralt.lp_gain_z",
		"ngram.lp_c_safe", "ngram.lp_c_safe_minus_d0",
		"ngram.lp_mean_safe", "ngram.d_lp_mean_safe",
		"ngram.lp_n1_eos", "ngram.d_lp_n1_eos",
		"ngram.lp_chain_eos", "ngram.d_lp_chain_eos",
		"ngram.log_tri_n1_eos", "ngram.d_log_tri_n1_eos",
		"cngram.lp_next_first_eos", "cngram.d_lp_next_first_eos",
		"cngram.lp_next_mean_eos", "cngram.d_lp_next_mean_eos",
		"lr.sppmi_max", "lr.d_sppmi_max",
		"lr.sppmi_top2_sum", "lr.d_sppmi_top2_sum",
		"lr.sppmi_pos_sum", "lr.d_sppmi_pos_sum",
		"lr.sppmi_mean", "lr.d_sppmi_mean",
		"lr.sppmi_decay_sum", "lr.d_sppmi_decay_sum",
		"lr.fpmi_mean", "lr.d_fpmi_mean",
		"lr.fpmi_min", "lr.d_fpmi_min",
		"cbnd.left_sppmi", "cbnd.d_left_sppmi",
		"cbnd.right_sppmi", "cbnd.d_right_sppmi",
		"cbnd.both_sppmi_sum", "cbnd.d_both_sppmi_sum",
	}
	ablMitVecCols = []string{
		"ralt.cos_gain_z",
		"lr.cos_mean", "lr.d_cos_mean",
		"lr.cos_decay_mean", "lr.d_cos_decay_mean",
		"lr.cos_near", "lr.d_cos_near",
	}
)

// optInCols: 後から足した列。群の名前 (rfar など) では選ばれず、組が列の名前で書いたときだけ入る (前のモデルの列を変えないため)。
var optInCols = []string{
	"local.d_log_df",
	"cooc.d_pmi_mean", "cooc.d_pmi_max_n2", "cooc.d_log_n_max",
	"lnear.pmi_max", "lnear.n_pairs", "lnear.d_pmi_max", "lnear.d_n_pairs",
	"right.d_pmi_max", "right.d_n_pairs",
	"vec_w2v.rcos_mean", "vec_w2v.rcos_max", "vec_w2v.cos_prev",
	"vec_w2v.d_rcos_mean", "vec_w2v.d_rcos_max", "vec_w2v.d_cos_prev", "vec_w2v.d_cos_next",
	"ngram.d_lp_n1", "ngram.d_lp_n2",
	"ngram.log_tri_n1", "ngram.log_tri_n2",
	"ngram.d_log_tri_c", "ngram.d_log_tri_n1", "ngram.d_log_tri_n2",
	"cngram.lp_next_first", "cngram.lp_next_mean",
	"cngram.d_lp_first", "cngram.d_lp_next_first", "cngram.d_lp_next_mean", "cngram.d_lp_window_sum",
	"rfar.pmi_max_n2", "rfar.log_n_max", "rfar.d_pmi_mean", "rfar.d_pmi_max_n2", "rfar.d_n_pairs", "rfar.d_log_n_max",
	"ralt.d_pmi_max", "ralt.lp_gain", "ralt.pmi_gain",
	"ralt.cos_max", "ralt.d_cos_max", "ralt.cos_gain",
}

// 特徴量の整理 (11/13、docs/PLAN-kkc-b-feature-ablation-20261113.md) および左右対称化 + 代替候補 ralt 分離保持 (11/15)。列の名前で書いたものはその列を入れる
var (
	ablAll = []string{"mozc", "local", "cooc", "right", "vec_w2v", "ngram", "cngram", "rfar", "ralt"}
	symNoRalt = []string{
		"mozc.la_gap", "mozc.read_len", "mozc.surf_len", "mozc.same_span", "mozc.region_start",
		"mozc.n_cands", "mozc.n_left", "mozc.kanji", "mozc.kata", "mozc.hira",
		"local.log_uni", "local.log_df", "local.bi_prev", "local.bi_next",
		"local.d_log_uni", "local.d_log_df", "local.d_bi_prev", "local.d_bi_next",
		"cooc.pmi_max", "cooc.pmi_mean", "cooc.pmi_max_n2", "cooc.n_pairs", "cooc.log_n_max",
		"cooc.d_pmi_max", "cooc.d_pmi_mean", "cooc.d_pmi_max_n2", "cooc.d_n_pairs", "cooc.d_log_n_max",
		"lnear.pmi_max", "lnear.n_pairs", "lnear.d_pmi_max", "lnear.d_n_pairs",
		"right.pmi_max", "right.n_pairs", "right.d_pmi_max", "right.d_n_pairs",
		"vec_w2v.cos_mean", "vec_w2v.cos_max", "vec_w2v.rcos_mean", "vec_w2v.rcos_max", "vec_w2v.cos_prev", "vec_w2v.cos_next",
		"vec_w2v.d_cos_mean", "vec_w2v.d_cos_max", "vec_w2v.d_rcos_mean", "vec_w2v.d_rcos_max", "vec_w2v.d_cos_prev", "vec_w2v.d_cos_next",
		"ngram.lp_c", "ngram.lp_n1", "ngram.lp_n2", "ngram.lp_mean",
		"ngram.d_lp_mean", "ngram.lp_c_minus_d0", "ngram.d_lp_n1", "ngram.d_lp_n2",
		"ngram.log_tri_c", "ngram.log_tri_n1", "ngram.log_tri_n2",
		"ngram.d_log_tri_c", "ngram.d_log_tri_n1", "ngram.d_log_tri_n2",
		"ngram.n_terms",
		"cngram.lp_first", "cngram.lp_word_mean", "cngram.lp_next_first", "cngram.lp_next_mean", "cngram.lp_window_mean", "cngram.lp_window_sum",
		"cngram.d_lp_first", "cngram.d_lp_word_mean", "cngram.d_lp_next_first", "cngram.d_lp_next_mean", "cngram.d_lp_window_mean", "cngram.d_lp_window_sum",
		"rfar.pmi_max", "rfar.pmi_mean", "rfar.pmi_max_n2", "rfar.n_pairs", "rfar.log_n_max", "rfar.n_words",
		"rfar.d_pmi_max", "rfar.d_pmi_mean", "rfar.d_pmi_max_n2", "rfar.d_n_pairs", "rfar.d_log_n_max",
	}
	symRalt = []string{
		"ralt.lp_max", "ralt.clp_max", "ralt.pmi_max",
		"ralt.d_lp_max", "ralt.d_clp_max", "ralt.d_pmi_max",
		"ralt.lp_gain", "ralt.clp_gain", "ralt.pmi_gain",
		"ralt.cos_max", "ralt.d_cos_max", "ralt.cos_gain",
	}
	ablV3  = []string{"mozc.la_gap", "mozc.same_span", "mozc.read_len", "mozc.surf_len", "mozc.kanji", "mozc.kata", "mozc.hira", "mozc.n_cands",
		"cngram.lp_word_mean", "cngram.d_lp_word_mean", "cngram.lp_window_mean", "cngram.d_lp_window_mean",
		"ngram.lp_c", "ngram.lp_c_minus_d0", "ngram.lp_n1", "ngram.lp_mean", "ngram.d_lp_mean",
		"local.log_uni", "local.d_log_uni",
		"vec_w2v.cos_mean", "vec_w2v.d_cos_mean", "vec_w2v.cos_max", "vec_w2v.d_cos_max",
		"cooc.pmi_max_n2", "cooc.pmi_mean", "cooc.d_pmi_max"}
	ablV3e = append(slices.Clone(ablV3), "rfar.pmi_mean", "rfar.d_pmi_max", "ralt.lp_max", "ralt.clp_max", "ralt.d_lp_max", "ralt.d_clp_max", "ralt.clp_gain")
	ablV4  = []string{"mozc.la_gap", "mozc.word_cost", "mozc.read_len", "mozc.same_span", "mozc.hira",
		"local.log_uni", "local.bi_prev", "local.d_log_uni", "local.d_bi_prev", "local.d_bi_next",
		"cooc.pmi_max_n2", "cooc.pmi_mean", "cooc.d_pmi_max",
		"vec_w2v.cos_mean", "vec_w2v.cos_max", "vec_w2v.cos_next", "vec_w2v.d_cos_mean", "vec_w2v.d_cos_max",
		"ngram.lp_c", "ngram.lp_n1", "ngram.lp_mean", "ngram.d_lp_mean", "ngram.lp_c_minus_d0", "ngram.log_tri_c",
		"cngram.lp_word_mean", "cngram.lp_window_mean", "cngram.d_lp_word_mean", "cngram.d_lp_window_mean",
		"rfar.pmi_mean", "rfar.d_pmi_max",
		"ralt.lp_max", "ralt.clp_max", "ralt.pmi_max", "ralt.d_lp_max", "ralt.d_clp_max"}
)

func init() {
	variants["V0"] = ablAll
	variants["V2_56"] = append(slices.Clone(ablAll), "!mozc.is_d0", "!mozc.la_rank", "!mozc.word_cost")
	variants["V2-noralt"] = symNoRalt
	variants["V2"] = append(slices.Clone(symNoRalt), symRalt...)
	variants["V3"] = ablV3
	variants["V3d"] = append(slices.Clone(ablV3), "rfar", "ralt")
	variants["V3e"] = ablV3e
	variants["V3f"] = append(slices.Clone(ablV3e), "rfar.d_pmi_mean", "ralt.d_pmi_max")
	variants["V4"] = ablV4
	variants["V4a"] = append(slices.Clone(ablV4), "!mozc.word_cost")
	// 端末に入っている M1 (11/11) を同じ口で測るための別名。列は B-w2v+ngram+rbc と同じ
	variants["M1"] = variants["B-w2v+ngram+rbc"]
	lrCols := append(slices.Clone(ablLrPmiCols), ablLrCosCols...)
	optInCols = append(optInCols, "lag.la_no_wcost")
	optInCols = append(optInCols, lrCols...)
	optInCols = append(optInCols, ablCbndCols...)
	optInCols = append(optInCols, ablMitCols...)
	optInCols = append(optInCols, ablMitVecCols...)
	optInCols = append(optInCols, cwnCols...)
	optInCols = append(optInCols, ctypeCols...)
	optInCols = append(optInCols, w2v2Cols...)
	variants["V2-lr"] = append(slices.Clone(variants["V2"]), lrCols...)
	variants["V2-cbnd"] = append(slices.Clone(variants["V2"]), ablCbndCols...)
	variants["V2-lanow"] = append(slices.Clone(variants["V2"]), "lag.la_no_wcost")
}

// variantBase: 組の名前の後ろの -s<種> (同じ組を種を替えて学習したモデル、V4-s2 など) を外す。
func variantBase(name string) string {
	if i := strings.LastIndex(name, "-s"); i > 0 {
		if _, err := strconv.Atoi(name[i+2:]); err == nil {
			return name[:i]
		}
	}
	return name
}

func variantCols(st *Stats, name string) []int {
	groups, ok := variants[variantBase(name)]
	if !ok {
		panic("unknown variant " + name)
	}
	var cols []int
	for k, n := range featureNames(st) {
		g, _, _ := strings.Cut(n, ".")
		byGroup := slices.Contains(groups, g) && !slices.Contains(optInCols, n)
		if (byGroup || slices.Contains(groups, n)) && !slices.Contains(groups, "!"+n) {
			cols = append(cols, k)
		}
	}
	return cols
}

// modelCols: モデルに feature_names があれば featureNames(st) から名前引きで列番号を解決する (旧 56 列・新 98 列の両方を正しく評価できる)。
func modelCols(st *Stats, m *lgbModel, variant string) []int {
	if len(m.featureNames) == 0 {
		return variantCols(st, variant)
	}
	idx := map[string]int{}
	for k, n := range featureNames(st) {
		idx[n] = k
	}
	cols := make([]int, len(m.featureNames))
	for i, n := range m.featureNames {
		k, ok := idx[n]
		if !ok {
			panic("unknown feature in model " + variant + ": " + n)
		}
		cols[i] = k
	}
	return cols
}

// ---------------------------------------------------------------- 格子

type matrix struct {
	size int
	m    []int32
}

func loadMatrix() *matrix {
	d := filepath.Join(kkcDir(), "draft")
	var meta struct{ Size int `json:"size"` }
	b, err := os.ReadFile(filepath.Join(d, "connection.json"))
	check(err)
	check(json.Unmarshal(b, &meta))
	raw, err := os.ReadFile(filepath.Join(d, "connection.bin"))
	check(err)
	m := make([]int32, len(raw)/4)
	for i := range m {
		m[i] = int32(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return &matrix{meta.Size, m}
}

type latticeWord struct {
	surf                       string
	start, len, lid, rid, cost int
	g                          int64
	next                       int
}

func (w *latticeWord) UnmarshalJSON(b []byte) error {
	var a []any
	if err := json.Unmarshal(b, &a); err != nil {
		return err
	}
	w.surf = a[0].(string)
	w.start, w.len, w.lid, w.rid, w.cost = int(a[1].(float64)), int(a[2].(float64)), int(a[3].(float64)), int(a[4].(float64)), int(a[5].(float64))
	w.g = int64(a[6].(float64))
	w.next = int(a[7].(float64))
	return nil
}

type draftItem struct {
	ID       string        `json:"id"`
	Left     string        `json:"left"`
	Reading  string        `json:"reading"`
	Words    []latticeWord `json:"words"`
	expected []string
	byStart  map[int][]int
	conn     *matrix
}

func halfDigits(s string) string {
	return strings.Map(func(r rune) rune {
		if r >= '０' && r <= '９' {
			return '0' + (r - '０')
		}
		return r
	}, s)
}

func (it *draftItem) correct(s string) bool { return slices.Contains(it.expected, halfDigits(s)) }

func (it *draftItem) la(prev, i int) int64 {
	r := 0
	if prev >= 0 {
		r = it.Words[prev].rid
	}
	w := &it.Words[i]
	return int64(it.conn.m[r*it.conn.size+w.lid]) + int64(w.cost) + w.g
}

func (it *draftItem) follow(i int) []int {
	var out []int
	for ; i >= 0; i = it.Words[i].next {
		out = append(out, i)
	}
	return out
}

func (it *draftItem) d0() []int {
	idx := it.byStart[0]
	if len(idx) == 0 {
		return nil
	}
	best := idx[0]
	for _, i := range idx[1:] {
		if it.la(-1, i) < it.la(-1, best) {
			best = i
		}
	}
	return it.follow(best)
}

func (it *draftItem) surface(path []int) string {
	var b strings.Builder
	for _, i := range path {
		b.WriteString(it.Words[i].surf)
	}
	return b.String()
}

// candidates: pos から始まる語を先読みのコスト la の小さい順 (同じなら格子の順) に maxCandidates 個。
func (it *draftItem) candidates(prev, pos int) ([]int, []Cand) {
	idx := slices.Clone(it.byStart[pos])
	la := map[int]int64{}
	for _, i := range idx {
		la[i] = it.la(prev, i)
	}
	sort.SliceStable(idx, func(a, b int) bool { return la[idx[a]] < la[idx[b]] })
	if len(idx) > maxCandidates {
		idx = idx[:maxCandidates]
	}
	cands := make([]Cand, len(idx))
	for k, i := range idx {
		w := &it.Words[i]
		c := Cand{surf: w.surf, start: w.start, len: w.len, lid: w.lid, rid: w.rid, cost: w.cost, la: la[i]}
		c.next1Lid = -1
		if n1 := w.next; n1 >= 0 {
			c.next1Lid = it.Words[n1].lid
			c.next1 = it.Words[n1].surf
			if n2 := it.Words[n1].next; n2 >= 0 {
				c.next2 = it.Words[n2].surf
			}
		}
		// 右の文脈 (JasmineConversionSampleTest.rightJson と同じ作り方)
		for r := w.next; r >= 0; r = it.Words[r].next {
			c.rest = append(c.rest, it.Words[r].surf)
		}
		alts := slices.Clone(it.byStart[w.start+w.len])
		sort.SliceStable(alts, func(a, b int) bool { return it.la(i, alts[a]) < it.la(i, alts[b]) })
		for _, a := range alts {
			p := [2]string{it.Words[a].surf, ""}
			if a2 := it.Words[a].next; a2 >= 0 {
				p[1] = it.Words[a2].surf
			}
			if !slices.Contains(c.alts, p) && len(c.alts) < rightAlternatives {
				c.alts = append(c.alts, p)
			}
		}
		cands[k] = c
	}
	return idx, cands
}

func loadItems(name string, conn *matrix) []*draftItem {
	ans := answers(name)
	var items []*draftItem
	forJSONL(filepath.Join(kkcDir(), "draft", name+"_lattices.jsonl"), func(b []byte) {
		it := &draftItem{conn: conn, byStart: map[int][]int{}}
		check(json.Unmarshal(b, it))
		for _, e := range ans[it.ID] {
			it.expected = append(it.expected, halfDigits(e))
		}
		for i, w := range it.Words {
			it.byStart[w.start] = append(it.byStart[w.start], i)
		}
		items = append(items, it)
	})
	return items
}

// answers: 件の番号 → 正解の表記の候補 (kkc_draft.answers と同じ。データセットの元のファイルから読む)。
func answers(name string) map[string][]string {
	out := map[string][]string{}
	readLines := func(p string) []string {
		b, err := os.ReadFile(p)
		check(err)
		return strings.Split(strings.ReplaceAll(string(b), "\r\n", "\n"), "\n")
	}
	if name == "bench1000" {
		i := 0
		for _, line := range readLines(filepath.Join(root, "app", "src", "androidTest", "assets", "ime_bench_1000.tsv")) {
			c := strings.Split(line, "\t")
			if len(c) == 2 && strings.TrimSpace(c[0]) != "" && strings.TrimSpace(c[1]) != "" {
				out[fmt.Sprintf("bench1000-%d", i)] = []string{c[0]}
				i++
			}
		}
		return out
	}
	tsv := map[string]string{
		"ajimee":             filepath.Join(root, "app", "src", "test", "resources", "ajimee", "jwtd_v2_v1_evaluation_items.tsv"),
		"fineweb-homophones": filepath.Join(kkcDir(), "fineweb-homophones", "fineweb-homophones.tsv"),
	}[name]
	if tsv != "" {
		unesc := strings.NewReplacer(`\\`, `\`, `\t`, "\t", `\n`, "\n")
		for _, line := range readLines(tsv) {
			if strings.TrimSpace(line) == "" {
				continue
			}
			c := strings.Split(line, "\t")
			var es []string
			for _, e := range strings.Split(c[4], "|") {
				es = append(es, unescPy(e, unesc))
			}
			out[name+"-"+c[0]] = es
		}
		return out
	}
	forJSONL(filepath.Join(kkcDir(), "draft", name+"_items.jsonl"), func(b []byte) {
		var r struct {
			ID       string   `json:"id"`
			Expected []string `json:"expected"`
		}
		check(json.Unmarshal(b, &r))
		out[r.ID] = r.Expected
	})
	return out
}

// unescPy: Python の s.replace('\\t', '\t').replace('\\n', '\n').replace('\\\\', '\\') と同じ順に置き換える。
func unescPy(s string, _ *strings.Replacer) string {
	s = strings.ReplaceAll(s, `\t`, "\t")
	s = strings.ReplaceAll(s, `\n`, "\n")
	return strings.ReplaceAll(s, `\\`, `\`)
}

// ---------------------------------------------------------------- 1 件の判断 (特徴量と点は確定した経路の頭ごとに 1 度だけ作る)

type itemDecisions struct {
	st     *Stats
	it     *draftItem
	seg    *segmenter
	own    *Own
	ngo    *ngOwn
	cwo    *CWordOwn
	ctx    []string
	lw     []string
	lcw    []string
	feat   map[string]*headFeat
	models map[string]*lgbModel
	cols   map[string][]int
}

type headFeat struct {
	idx    []int
	X      []float32 // nil なら候補が 1 つ以下
	d0     int
	scores map[string][]float64
}

func headKey(h []int) string {
	var b strings.Builder
	for _, x := range h {
		b.WriteString(strconv.Itoa(x))
		b.WriteByte(',')
	}
	return b.String()
}

func (d *itemDecisions) features(head []int) *headFeat {
	key := headKey(head)
	if f, ok := d.feat[key]; ok {
		return f
	}
	it := d.it
	prev, pos := -1, 0
	if len(head) > 0 {
		prev = head[len(head)-1]
		pos = it.Words[prev].start + it.Words[prev].len
	}
	idx, cands := it.candidates(prev, pos)
	hf := &headFeat{idx: idx, scores: map[string][]float64{}}
	if len(cands) >= 2 {
		j := len(head)
		var prefixCtx, prefixWords []string
		for k, i := range head {
			s := it.Words[i].surf
			prefixWords = append(prefixWords, s)
			if k < j && isContent(s) {
				prefixCtx = append(prefixCtx, s)
			}
		}
		var p *string
		prevRid := 0
		if prev >= 0 {
			s := it.Words[prev].surf
			p = &s
			prevRid = it.Words[prev].rid
		}
		f := &fctx{st: d.st, own: d.own, ngOwn: d.ngo, cwOwn: d.cwo, ctx: d.ctx, prefixCtx: prefixCtx, prev: p, prevRid: prevRid, regStart: j == 0,
			left: it.Left, leftWords: d.lw, prefix: prefixWords, leftCWords: d.lcw}
		hf.X, hf.d0 = decisionFeatures(f, cands)
	}
	d.feat[key] = hf
	return hf
}

func (d *itemDecisions) score(variant string, hf *headFeat) []float64 {
	if s, ok := hf.scores[variant]; ok {
		return s
	}
	cols := d.cols[variant]
	all := featureCount(d.st)
	K := len(hf.idx)
	s := make([]float64, K)
	row := make([]float32, len(cols))
	for k := 0; k < K; k++ {
		for c, col := range cols {
			row[c] = hf.X[k*all+col]
		}
		s[k] = d.models[variant].predict(row)
	}
	hf.scores[variant] = s
	return s
}

// convert: D0 から始めて左から判断する。limit = 修正の回数の上限 (-1 で上限なし)。返り値は (表記, 修正の回数)。
func (d *itemDecisions) convert(variant string, tau float64, limit int) (string, int) {
	it := d.it
	path := it.d0()
	if len(path) == 0 {
		return it.Reading, 0
	}
	fixes := 0
	for j := 0; j < len(path); j++ {
		if limit >= 0 && fixes >= limit {
			break
		}
		hf := d.features(path[:j])
		if hf.X != nil {
			s := d.score(variant, hf)
			best := 0
			for k := range s {
				if s[k] > s[best] {
					best = k
				}
			}
			if best != hf.d0 && s[best]-s[hf.d0] > tau {
				path = append(slices.Clone(path[:j]), it.follow(hf.idx[best])...)
				fixes++
			}
		}
	}
	return it.surface(path), fixes
}

func newItemDecisions(st *Stats, it *draftItem, name string, seg *segmenter, models map[string]*lgbModel, cols map[string][]int) *itemDecisions {
	sid := ""
	if strings.HasPrefix(name, "valid") {
		sid, _, _ = strings.Cut(it.ID, "#")
	}
	d := &itemDecisions{st: st, it: it, seg: seg, own: newOwn(st, sid), feat: map[string]*headFeat{}, models: models, cols: cols}
	if d.own.active {
		d.ngo = st.ng.own(sid)
	}
	if st.cwng != nil && sid != "" {
		d.cwo = st.cwng.Own(sid)
	}
	d.ctx = seg.leftContext(it.Left)
	if it.Left != "" {
		d.lw = seg.segment(it.Left)
		d.lcw = seg.cwContentWords(it.Left)
	}
	return d
}

// ---------------------------------------------------------------- bench

// tuneSet はしきい値を決める組 (学習側の文の 1 割。評価の数としては出さない)。evalSets は評価の組。
const tuneSet = "valid"

var evalSets = []string{"natrand", "fineweb-homophones", "bench1000", "ajimee"}
var taus = []float64{0.0, 0.25, 0.5, 1.0, 2.0}

type limitSpec struct {
	name  string
	limit int
}

var limits = []limitSpec{{"L1", 1}, {"Linf", -1}}

func cmdBench(args []string) {
	fs := flag.NewFlagSet("bench", flag.ExitOnError)
	out := fs.String("out", outDir(), "出力のフォルダ (bench_report.json)")
	reportName := fs.String("report", "bench_report.json", "出力レポートのファイル名")
	models := fs.String("models", filepath.Join(outDir(), "models"), "モデルのフォルダ")
	feat := fs.String("feat", outDir(), "評価側の判断の点の特徴量 (feat_eval_*.npz) のフォルダ")
	tuneSetFlag := fs.String("tune-set", tuneSet, "しきい値探索用の組 (linf-tau0 時は省略)")
	linfTau0 := fs.Bool("linf-tau0", false, "実機互換の Linf・tau=0 固定のみで高速評価する (L1 / tau探索 / feat_eval を省略)")
	prefetch := fs.Bool("prefetch", false, "シーケンシャル 1 パス事前取得キャッシュ (+ mmap フォールバック) を使う")
	saveCache := fs.String("save-cache", "", "-prefetch で構築した bench ミニキャッシュを保存するフォルダ")
	loadCache := fs.String("load-cache", "", "保存済み bench ミニキャッシュを読み込むフォルダ")
	filterScores := fs.String("filter-scores", "", "オンザフライ枝刈り用 effScore フォルダ (bi_eff.npy 等)")
	filterThresh := fs.String("filter-thresh", "", "オンザフライ枝刈りしきい値 JSON")
	w2vCache := fs.String("w2v-cache", "", "w2v ミニキャッシュ (.bin)。-load-cache 併用時は loadStatsFast で高速起動")
	w2vSymSign := fs.String("w2v-sym-sign", "", "Phase 5 対称 1 本 w2v 符号ベクトル (.f32)。量子化後 vec_out = vec_in * sign を生成")
	quantCounts := fs.String("quant-counts", "", "オンザフライカウント量子化検証: log8 | log9 | log11")
	quantW2V := fs.String("quant-w2v", "", "オンザフライ W2V 量子化検証: int8 | nf4")
	packedDir := fs.String("packed-dir", "", "Pack v2 実パックフォルダを直接読み込んで評価する")
	threads := fs.Int("threads", runtime.NumCPU(), "並べる数")
	check(fs.Parse(args))
	vnames := fs.Args()
	t0 := time.Now()
	var st *Stats
	if *packedDir != "" {
		st = loadStatsFromPackV2(*packedDir)
	} else if *loadCache != "" && *w2vCache != "" {
		st = loadStatsFast(*w2vCache, true, true, true)
	} else {
		st = loadStats()
		if *w2vCache != "" {
			st.vec, st.vecOut = loadW2VMiniCache(*w2vCache, true)
		}
	}
	var symSign []float32
	if *w2vSymSign != "" {
		if st.vec == nil {
			panic(fmt.Sprintf("-w2v-sym-sign=%s specified, but st.vec is nil (vectors.tsv not loaded)", *w2vSymSign))
		}
		symSign = loadSymSignF32(*w2vSymSign, st.vec.dim)
		if st.vecOut == nil {
			st.vecOut = &Vectors{dim: st.vec.dim}
		}
	}
	if len(featureNames(st)) != featureCount(st) {
		panic(fmt.Sprintf("featureNames=%d != featureCount=%d", len(featureNames(st)), featureCount(st)))
	}
	conn := st.conn
	if conn == nil {
		conn = loadMatrix()
	}
	ms, cols := map[string]*lgbModel{}, map[string][]int{}
	for _, v := range vnames {
		ms[v] = loadLGBM(filepath.Join(*models, v+".txt"))
		cols[v] = modelCols(st, ms[v], v)
		if len(ms[v].featureNames) != len(cols[v]) {
			panic(fmt.Sprintf("%s: model has %d features, variant %d", v, len(ms[v].featureNames), len(cols[v])))
		}
	}
	runLimits := limits
	runTaus := taus
	var runSets []string
	if *linfTau0 {
		runLimits = []limitSpec{{"Linf", -1}}
		runTaus = []float64{0.0}
		runSets = slices.Clone(evalSets)
	} else {
		runSets = append([]string{*tuneSetFlag}, evalSets...)
	}
	sets := map[string][]*draftItem{}
	for _, name := range runSets {
		sets[name] = loadItems(name, conn)
	}
	var maxes map[string]int64
	if *loadCache != "" {
		keepFallback := !(*filterScores != "" && *filterThresh != "")
		maxes = loadMiniCache(*loadCache, st, keepFallback)
	} else if *prefetch {
		maxes = prefetchBenchSets(st, sets, runSets, *threads, *saveCache)
	}
	if *filterScores != "" && *filterThresh != "" {
		applyMiniCacheFilter(st, *filterScores, *filterThresh)
	}
	if *quantCounts != "" {
		applyQuantCounts(st, *quantCounts, maxes)
	}
	if *quantW2V != "" {
		quantizeVectors(st.vec, *quantW2V)
		if symSign != nil && st.vec != nil {
			st.vecOut = buildSymOutVectors(st.vec, symSign[:st.vec.dim])
			fmt.Printf("[quant:w2v] applied %s + w2v sym sign (single-table dim=%d)\n", *quantW2V, st.vec.dim)
		} else {
			quantizeVectors(st.vecOut, *quantW2V)
			fmt.Printf("[quant:w2v] applied %s\n", *quantW2V)
		}
	} else if symSign != nil && st.vec != nil {
		st.vecOut = buildSymOutVectors(st.vec, symSign[:st.vec.dim])
		fmt.Printf("[w2v-sym] built vecOut from symSign (unquantized dim=%d)\n", st.vec.dim)
	}
	// 件ごとに、全部の組・しきい値・上限の変換を並べて回す
	type itemOut struct {
		a       bool
		results map[string]map[int]map[float64][2]any // 組 → 上限 → しきい値 → (表記, 修正の回数)
	}
	outs := map[string][]itemOut{}
	for _, name := range runSets {
		items := sets[name]
		res := make([]itemOut, len(items))
		var wg sync.WaitGroup
		next := make(chan int, len(items))
		for k := range items {
			next <- k
		}
		close(next)
		for w := 0; w < *threads; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				seg := &segmenter{st: st, cache: map[string][]string{}}
				for k := range next {
					it := items[k]
					d := newItemDecisions(st, it, name, seg, ms, cols)
					o := itemOut{a: it.correct(it.surface(it.d0())), results: map[string]map[int]map[float64][2]any{}}
					for _, v := range vnames {
						o.results[v] = map[int]map[float64][2]any{}
						for _, l := range runLimits {
							o.results[v][l.limit] = map[float64][2]any{}
							for _, tau := range runTaus {
								s, nf := d.convert(v, tau, l.limit)
								o.results[v][l.limit][tau] = [2]any{s, nf}
							}
						}
					}
					res[k] = o
				}
			}()
		}
		wg.Wait()
		outs[name] = res
		fmt.Printf("converted %s %d items %.0fs\n", name, len(items), time.Since(t0).Seconds())
	}
	report := map[string]any{}
	A := map[string]any{}
	for _, name := range evalSets {
		c := 0
		for _, o := range outs[name] {
			if o.a {
				c++
			}
		}
		A[name] = map[string]int{"correct": c, "n": len(outs[name])}
	}
	report["A"] = A
	for _, v := range vnames {
		vr := map[string]any{}
		for _, l := range runLimits {
			bestTau := 0.0
			sweep := map[string]int{}
			if !*linfTau0 {
				bestC := -1
				for _, tau := range runTaus {
					c := 0
					for k, o := range outs[*tuneSetFlag] {
						if sets[*tuneSetFlag][k].correct(o.results[v][l.limit][tau][0].(string)) {
							c++
						}
					}
					sweep[fmt.Sprint(tau)] = c
					if c > bestC {
						bestTau, bestC = tau, c
					}
				}
			}
			r := map[string]any{"tau": bestTau, "valid_sweep": sweep}
			totCorrect := 0
			for _, name := range evalSets {
				correct, fixed, broken, changed := 0, 0, 0, 0
				for k, o := range outs[name] {
					it := sets[name][k]
					x := o.results[v][l.limit][bestTau]
					ok := it.correct(x[0].(string))
					a := o.a
					if ok {
						correct++
					}
					if ok && !a {
						fixed++
					}
					if a && !ok {
						broken++
					}
					if x[1].(int) > 0 {
						changed++
					}
				}
				totCorrect += correct
				m := map[string]any{"correct": correct, "n": len(outs[name]), "fixed": fixed, "broken": broken, "items_changed": changed}
				r[name] = m
			}
			r["total_correct"] = totCorrect
			vr[l.name] = r
		}
		report[v] = vr
		if *linfTau0 {
			fmt.Printf("%s Linf=%v total=%d\n", v, summaryOf(vr["Linf"]), vr["Linf"].(map[string]any)["total_correct"])
		} else {
			fmt.Printf("%s L1=%v Linf=%v\n", v, summaryOf(vr["L1"]), summaryOf(vr["Linf"]))
		}
	}
	if !*linfTau0 {
		// 先生の答えを入れて進めた評価側の判断の点で、修正 1 回のしきい値のときの替えた数・直した数・壊した数 (シャード単位で省メモリ集計)
		totals := map[string]map[string]int{}
		for k := 0; ; k++ {
			ev := loadFeatShard(*feat, "eval", k)
			if ev == nil {
				break
			}
			for _, v := range vnames {
				tau := report[v].(map[string]any)["L1"].(map[string]any)["tau"].(float64)
				m := decisionMetrics(st, ms[v], cols[v], ev, tau)
				t := totals[v]
				if t == nil {
					t = map[string]int{}
					totals[v] = t
				}
				for key, val := range m {
					t[key] += val
				}
			}
		}
		for _, v := range vnames {
			if m := totals[v]; m != nil {
				report[v].(map[string]any)["L1"].(map[string]any)["eval_decisions"] = m
				fmt.Println(v, "eval_decisions", m)
			}
		}
	}
	b, err := json.MarshalIndent(report, "", " ")
	check(err)
	check(os.MkdirAll(*out, 0o755))
	check(os.WriteFile(filepath.Join(*out, *reportName), b, 0o644))
}

func summaryOf(r any) map[string]any {
	out := map[string]any{}
	for k, v := range r.(map[string]any) {
		if m, ok := v.(map[string]any); ok {
			if c, ok := m["correct"]; ok {
				out[k] = c
			}
		} else if k == "tau" {
			out[k] = v
		}
	}
	return out
}

// ---------------------------------------------------------------- 評価側の判断の点

type featSet struct {
	X                []float32
	cols             int
	groups, d0, gold []int64
}

func readZipNpy(f *zip.File) npyArray {
	r, err := f.Open()
	check(err)
	defer r.Close()
	b, err := io.ReadAll(r)
	check(err)
	return parseNpy(b, f.Name)
}

func loadFeat(dir, name string) *featSet {
	fs := &featSet{}
	for k := 0; ; k++ {
		s := loadFeatShard(dir, name, k)
		if s == nil {
			if k == 0 {
				return nil
			}
			break
		}
		fs.cols = s.cols
		fs.X = append(fs.X, s.X...)
		fs.groups = append(fs.groups, s.groups...)
		fs.d0 = append(fs.d0, s.d0...)
		fs.gold = append(fs.gold, s.gold...)
	}
	return fs
}

func loadFeatShard(dir, name string, k int) *featSet {
	p := filepath.Join(dir, fmt.Sprintf("feat_%s_%d.npz", name, k))
	z, err := zip.OpenReader(p)
	if err != nil {
		return nil
	}
	defer z.Close()
	fs := &featSet{}
	for _, f := range z.File {
		a := readZipNpy(f)
		switch strings.TrimSuffix(f.Name, ".npy") {
		case "X":
			fs.cols = a.shape[1]
			fs.X = asSlice[float32](a, "<f4")
		case "groups":
			fs.groups = asSlice[int64](a, "<i8")
		case "d0":
			fs.d0 = asSlice[int64](a, "<i8")
		case "gold":
			fs.gold = asSlice[int64](a, "<i8")
		}
	}
	return fs
}

func decisionMetrics(st *Stats, m *lgbModel, cols []int, fs *featSet, tau float64) map[string]int {
	n := len(fs.groups)
	off := make([]int, n+1)
	for g := 0; g < n; g++ {
		off[g+1] = off[g] + int(fs.groups[g])
	}
	var changed, fixed, broken, w2w, d0wrong int
	var mu sync.Mutex
	var wg sync.WaitGroup
	per := (n + runtime.NumCPU() - 1) / runtime.NumCPU()
	for s := 0; s < n; s += per {
		wg.Add(1)
		go func(a, b int) {
			defer wg.Done()
			row := make([]float32, len(cols))
			var c, f, br, ww int
			for g := a; g < b; g++ {
				best, bestS, d0S := 0, math.Inf(-1), 0.0
				for k := 0; k < off[g+1]-off[g]; k++ {
					x := fs.X[(off[g]+k)*fs.cols : (off[g]+k+1)*fs.cols]
					for i, col := range cols {
						row[i] = x[col]
					}
					s := m.predict(row)
					if s > bestS {
						best, bestS = k, s
					}
					if k == int(fs.d0[g]) {
						d0S = s
					}
				}
				d0, gold := int(fs.d0[g]), int(fs.gold[g])
				if best != d0 && bestS-d0S > tau {
					c++
					switch {
					case best == gold:
						f++
					case d0 == gold:
						br++
					default:
						ww++
					}
				}
			}
			mu.Lock()
			changed, fixed, broken, w2w = changed+c, fixed+f, broken+br, w2w+ww
			mu.Unlock()
		}(s, min(n, s+per))
	}
	wg.Wait()
	for g := 0; g < n; g++ {
		if fs.d0[g] != fs.gold[g] {
			d0wrong++
		}
	}
	return map[string]int{"decisions": n, "d0_wrong": d0wrong, "changed": changed, "fixed": fixed, "broken": broken, "wrong_to_wrong": w2w}
}

// ---------------------------------------------------------------- evalset

// evalset: 格子を書き出した任意の評価の組で JasmineConversion を回す (kkc_draft_evalset.py と同じ。しきい値 0、修正の上限なし)。
func cmdEvalset(args []string) {
	fs := flag.NewFlagSet("evalset", flag.ExitOnError)
	out := fs.String("out", outDir(), "出力のフォルダ (<name>_report.json)")
	models := fs.String("models", filepath.Join(outDir(), "models"), "モデルのフォルダ")
	threads := fs.Int("threads", runtime.NumCPU(), "並べる数")
	prefetch := fs.Bool("prefetch", false, "必要キーを全評価セット分まとめてプリフェッチ")
	quantCounts := fs.String("quant-counts", "", "カウント量子化シミュレーション (log11|log9|log8)")
	quantW2V := fs.String("quant-w2v", "", "W2V 量子化シミュレーション (int8|nf4)")
	w2vSymSign := fs.String("w2v-sym-sign", "", "Phase 5 対称 1 本 w2v 符号ベクトル (.f32)。量子化後 vec_out = vec_in * sign を生成")
	packedDir := fs.String("packed-dir", "", "Pack v2 実パックフォルダを直接読み込んで評価する")
	check(fs.Parse(args))
	names := strings.Split(fs.Arg(0), ",")
	vnames := fs.Args()[1:]
	var st *Stats
	if *packedDir != "" {
		st = loadStatsFromPackV2(*packedDir)
	} else {
		st = loadStats()
	}
	var symSign []float32
	if *w2vSymSign != "" {
		if st.vec == nil {
			panic(fmt.Sprintf("-w2v-sym-sign=%s specified, but st.vec is nil (vectors.tsv not loaded)", *w2vSymSign))
		}
		symSign = loadSymSignF32(*w2vSymSign, st.vec.dim)
		if st.vecOut == nil {
			st.vecOut = &Vectors{dim: st.vec.dim}
		}
	}
	conn := loadMatrix()
	ms, cols := map[string]*lgbModel{}, map[string][]int{}
	for _, v := range vnames {
		ms[v] = loadLGBM(filepath.Join(*models, v+".txt"))
		cols[v] = modelCols(st, ms[v], v)
	}
	sets := map[string][]*draftItem{}
	for _, name := range names {
		sets[name] = loadItems(name, conn)
	}
	var maxes map[string]int64
	if *prefetch {
		maxes = prefetchBenchSets(st, sets, names, *threads, "")
	}
	if *quantCounts != "" {
		applyQuantCounts(st, *quantCounts, maxes)
	}
	if *quantW2V != "" {
		quantizeVectors(st.vec, *quantW2V)
		if symSign != nil && st.vec != nil {
			st.vecOut = buildSymOutVectors(st.vec, symSign[:st.vec.dim])
			fmt.Printf("[quant:w2v] applied %s + w2v sym sign (single-table dim=%d)\n", *quantW2V, st.vec.dim)
		} else {
			quantizeVectors(st.vecOut, *quantW2V)
			fmt.Printf("[quant:w2v] applied %s\n", *quantW2V)
		}
	} else if symSign != nil && st.vec != nil {
		st.vecOut = buildSymOutVectors(st.vec, symSign[:st.vec.dim])
		fmt.Printf("[w2v-sym] built vecOut from symSign (unquantized dim=%d)\n", st.vec.dim)
	}
	check(os.MkdirAll(*out, 0o755))
	for _, name := range names {
		items := sets[name]
		rows := make([]map[string]any, len(items))
		next := make(chan int, len(items))
		for k := range items {
			next <- k
		}
		close(next)
		var wg sync.WaitGroup
		for w := 0; w < *threads; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				seg := &segmenter{st: st, cache: map[string][]string{}}
				for k := range next {
					it := items[k]
					d := newItemDecisions(st, it, name, seg, ms, cols)
					r := map[string]any{"id": it.ID, "left": it.Left, "reading": it.Reading, "expected": it.expected, "A": it.surface(it.d0())}
					for _, v := range vnames {
						r[v], _ = d.convert(v, 0, -1)
					}
					rows[k] = r
				}
			}()
		}
		wg.Wait()
		summary := map[string]int{}
		for k, r := range rows {
			for _, v := range append([]string{"A"}, vnames...) {
				if items[k].correct(r[v].(string)) {
					summary[v]++
				}
			}
		}
		for _, v := range vnames {
			fmt.Println(name, v, summary[v], "/", len(rows))
		}
		fmt.Println(name, "A", summary["A"], "/", len(rows))
		b, err := json.MarshalIndent(map[string]any{"n": len(rows), "summary": summary, "items": rows}, "", " ")
		check(err)
		check(os.WriteFile(filepath.Join(*out, name+"_report.json"), b, 0o644))
	}
}
