package main

// LightGBM のテキストのモデル (save_model) を読んで予測する (数値の分かれ目だけ。カテゴリの分かれ目は使っていない)。
// 予測は LightGBM の Tree::NumericalDecision と同じ: 欠損の扱い (decision_type の 2〜3 ビット目) と既定の向き (1 ビット目)。
//
// Third-party specification reference (independent Go re-implementation):
//   - Microsoft LightGBM (https://github.com/microsoft/LightGBM, MIT License):
//     save_model text format and Tree::NumericalDecision inference semantics.

import (
	"bufio"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// lgbNode: 16 バイト固定長のフラット決定木ノード (1 キャッシュライン 64B に 4 ノード)。
// thr は任意の有限 float32 v に対して float64(v) <= origThr <=> v <= thr が 100% 厳密同値になる最大の float32。
type lgbNode struct {
	thr   float32
	feat  int32
	left  int32
	right int32
}

type lgbTree struct {
	feature     []int
	threshold   []float64
	decision    []uint8
	left, right []int
	leaf        []float64
	nodes       []lgbNode
}

type lgbModel struct {
	objective    string
	expLink      bool
	canFast      bool
	featureNames []string
	trees        []lgbTree
	purity       *lgbModel // オプション: 無偏分解 E[sgn|x] = E[abs|x] * max(2*p_+(x)-1, purityEps) 用純符号率モデル
	purityEps    float64
}

// f64ToMaxLEF32: 任意の有限 float32 v について float64(v) <= thr <=> v <= ret となる厳密な float32 しきい値。
func f64ToMaxLEF32(thr float64) float32 {
	if math.IsNaN(thr) {
		return float32(math.NaN())
	}
	if thr >= float64(math.MaxFloat32) {
		return float32(math.Inf(1))
	}
	if thr < -float64(math.MaxFloat32) {
		return float32(math.Inf(-1))
	}
	t := float32(thr)
	if float64(t) > thr {
		t = math.Nextafter32(t, float32(math.Inf(-1)))
	}
	return t
}

// compileFast: zero_as_missing ノードが 0 個のモデルに対し、16B フラットノード配列を構築する。
func (m *lgbModel) compileFast() {
	can := true
	for ti := range m.trees {
		t := &m.trees[ti]
		n := len(t.feature)
		for ni := 0; ni < n; ni++ {
			missing := (t.decision[ni] >> 2) & 3
			if missing == 1 { // zero_as_missing (±1e-35 特殊分岐が必要)
				can = false
				break
			}
		}
		if !can {
			break
		}
	}
	m.canFast = can
	if !can {
		for ti := range m.trees {
			m.trees[ti].nodes = nil
		}
		return
	}
	for ti := range m.trees {
		t := &m.trees[ti]
		n := len(t.feature)
		if n == 0 {
			t.nodes = nil
			continue
		}
		nodes := make([]lgbNode, n)
		for ni := 0; ni < n; ni++ {
			nodes[ni] = lgbNode{
				thr:   f64ToMaxLEF32(t.threshold[ni]),
				feat:  int32(t.feature[ni]),
				left:  int32(t.left[ni]),
				right: int32(t.right[ni]),
			}
		}
		t.nodes = nodes
	}
}

func loadLGBM(path string) *lgbModel {
	f, err := os.Open(path)
	check(err)
	defer f.Close()
	m := &lgbModel{}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<28)
	var cur *lgbTree
	ints := func(s string) []int {
		fs := strings.Fields(s)
		out := make([]int, len(fs))
		for i, x := range fs {
			v, err := strconv.Atoi(x)
			check(err)
			out[i] = v
		}
		return out
	}
	floats := func(s string) []float64 {
		fs := strings.Fields(s)
		out := make([]float64, len(fs))
		for i, x := range fs {
			v, err := strconv.ParseFloat(x, 64)
			check(err)
			out[i] = v
		}
		return out
	}
	for sc.Scan() {
		line := sc.Text()
		if line == "end of trees" {
			break
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		switch k {
		case "objective":
			if cur == nil {
				m.objective = strings.TrimSpace(v)
				m.expLink = strings.HasPrefix(m.objective, "tweedie") ||
					strings.HasPrefix(m.objective, "poisson") ||
					strings.HasPrefix(m.objective, "gamma")
			}
		case "feature_names":
			if cur == nil {
				m.featureNames = strings.Fields(v)
			}
		case "Tree":
			m.trees = append(m.trees, lgbTree{})
			cur = &m.trees[len(m.trees)-1]
		case "num_cat":
			if cur != nil && v != "0" {
				panic("categorical splits are not supported")
			}
		case "split_feature":
			cur.feature = ints(v)
		case "threshold":
			cur.threshold = floats(v)
		case "decision_type":
			for _, x := range ints(v) {
				cur.decision = append(cur.decision, uint8(x))
			}
		case "left_child":
			cur.left = ints(v)
		case "right_child":
			cur.right = ints(v)
		case "leaf_value":
			cur.leaf = floats(v)
		}
	}
	check(sc.Err())
	m.compileFast()
	// 同フォルダに <base>_purity.txt が存在すれば自動で純符号率モデルを添付 (abs * max(2*p_+ - 1, eps))
	if strings.HasSuffix(path, ".txt") && !strings.HasSuffix(path, "_purity.txt") {
		pPath := strings.TrimSuffix(path, ".txt") + "_purity.txt"
		if _, err := os.Stat(pPath); err == nil {
			m.purity = loadLGBM(pPath)
			m.purityEps = 0.05
			cfgPath := filepath.Join(filepath.Dir(path), "purity_config.json")
			if b, err := os.ReadFile(cfgPath); err == nil {
				var cfg struct {
					Eps float64 `json:"eps"`
				}
				if json.Unmarshal(b, &cfg) == nil && cfg.Eps > 0 {
					m.purityEps = cfg.Eps
				}
			}
		}
	}
	return m
}

func (t *lgbTree) predict(x []float32) float64 {
	if len(t.feature) == 0 {
		return t.leaf[0]
	}
	node := 0
	for node >= 0 {
		fval := float64(x[t.feature[node]])
		dt := t.decision[node]
		missing := (dt >> 2) & 3 // 0: なし、1: 0、2: NaN
		if math.IsNaN(fval) && missing != 2 {
			fval = 0
		}
		var goLeft bool
		if missing == 1 && fval >= -1e-35 && fval <= 1e-35 || missing == 2 && math.IsNaN(fval) {
			goLeft = dt&2 != 0
		} else {
			goLeft = fval <= t.threshold[node]
		}
		if goLeft {
			node = t.left[node]
		} else {
			node = t.right[node]
		}
	}
	return t.leaf[^node]
}

// remapFeatures: モデルの featureNames を、入力配列 allNames のインデックスへ再マップする。
// これにより列サブセット (例: 155 列リランカーや log_homo 除去版 meta_v2) でもフル特徴量配列を直接推論できる。
func (m *lgbModel) remapFeatures(allNames []string) {
	if len(m.featureNames) == 0 {
		return
	}
	idx := make(map[string]int, len(allNames))
	for i, nm := range allNames {
		idx[nm] = i
	}
	fmap := make([]int, len(m.featureNames))
	for i, nm := range m.featureNames {
		pos, ok := idx[nm]
		if !ok {
			panic("lgbm remapFeatures: unknown feature " + nm)
		}
		fmap[i] = pos
	}
	for ti := range m.trees {
		tf := m.trees[ti].feature
		for ni := range tf {
			tf[ni] = fmap[tf[ni]]
		}
	}
	m.compileFast()
	if m.purity != nil {
		m.purity.remapFeatures(allNames)
	}
}

// predictFast: NaN を含まない有限 []float32 向けの 16B フラットノード高速推論。
// zero_as_missing を含むモデルは自動的に通常の厳密 predict へフォールバックする。
func (m *lgbModel) predictFast(x []float32) float64 {
	if !m.canFast {
		return m.predict(x)
	}
	s := 0.0
	for i := range m.trees {
		t := &m.trees[i]
		nodes := t.nodes
		if len(nodes) == 0 {
			s += t.leaf[0]
			continue
		}
		node := int32(0)
		for node >= 0 {
			nd := &nodes[node]
			if x[nd.feat] <= nd.thr {
				node = nd.left
			} else {
				node = nd.right
			}
		}
		s += t.leaf[^node]
	}
	return s
}

// predict: 1 行 (モデルの列の順に並べた特徴量) の生の点 (木の和)。
func (m *lgbModel) predict(x []float32) float64 {
	s := 0.0
	for i := range m.trees {
		s += m.trees[i].predict(x)
	}
	return s
}
