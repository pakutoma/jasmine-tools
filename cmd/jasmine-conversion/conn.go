package main

// 連接のコストの特徴量 (10/30、ユーザー「GBDTのconnを入れてもらえますか」)。
// 今までの mozc の列は先読みのコスト (連接 + 語のコスト + 文末までの最良) の D0 との差だけで、連接のコストは別の列になかった。
// 前の語 → 候補 と 候補 → 続きの 1 語目 (Mozc の続き) の連接のコストを、そのままの値と D0 との差で入れる。
// 連接のコストは文の長さに関係なく比べられるので、そのままの値も入れる。

func connFeatures(f *fctx, cands []Cand, d0 int, col func() []float64) {
	m := f.st.conn
	prev, next, dp, dn := col(), col(), col(), col()
	for k, c := range cands {
		prev[k] = float64(m.m[f.prevRid*m.size+c.lid])
		nl := 0 // 続きがなければ文末 (EOS の lid は 0)
		if c.next1Lid >= 0 {
			nl = c.next1Lid
		}
		next[k] = float64(m.m[c.rid*m.size+nl])
	}
	for k := range cands {
		dp[k] = prev[k] - prev[d0]
		dn[k] = next[k] - next[d0]
	}
}
