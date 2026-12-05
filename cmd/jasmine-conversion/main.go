// kkcgo: JasmineConversion (下書きの GBDT) の学習の段の Go 版 (ユーザー「学習に関わるPythonのスクリプトをすべてマルチスレッドのGolangで書き直して」10/28)。
// Python 版と同じ出力を作る。word2vec (gensim) と LightGBM の学習は Python のまま (ユーザー決定)。
//
//	go run ./tools/kkcgo stats   [-gold G -out D -skip N]  語の数え上げ (unigram.tsv、word2vec 用の w2v_corpus.txt)
//	go run ./tools/kkcgo tables                           共起などの表
//	go run ./tools/kkcgo ngrams                           n-gram の表
//	go run ./tools/kkcgo features [-out D] [train valid eval]  判断の点の特徴量 (feat_<name>_<k>.npz)
//	go run ./tools/kkcgo bench [-out D] B-ngram B-w2v+ngram   valid でしきい値を決めて natrand / fineweb-homophones / bench1000 / ajimee で変換
//	go run ./tools/kkcgo evalset fwajimee B-ngram ...         格子を書き出した評価の組で変換 (<name>_report.json)
//	go run ./tools/kkcgo pack                             端末向けに縮めた表 (木の形、無劣化。packed/)
//
// コーパスは環境変数 KKC_CORPUS (既定 corpus_natfull)。作業フォルダはリポジトリの根。
package main

import (
	"fmt"
	"os"
	"runtime/pprof"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: kkcgo stats|tables|ngrams")
		os.Exit(2)
	}
	if p := os.Getenv("KKCGO_CPUPROFILE"); p != "" { // 速さを調べるとき
		f, err := os.Create(p)
		check(err)
		check(pprof.StartCPUProfile(f))
		defer pprof.StopCPUProfile()
	}
	switch os.Args[1] {
	case "stats":
		cmdStats(os.Args[2:])
	case "tables":
		cmdTables(os.Args[2:])
	case "ngrams":
		cmdNgrams(os.Args[2:])
	case "features":
		cmdFeatures(os.Args[2:])
	case "bench":
		cmdBench(os.Args[2:])
	case "evalset":
		cmdEvalset(os.Args[2:])
	case "evalbench":
		cmdEvalBench(os.Args[2:])
	case "explain":
		cmdExplain(os.Args[2:])
	case "pack":
		cmdPack(os.Args[2:])
	case "build-vocab":
		cmdBuildVocab(os.Args[2:])
	case "rev-parity":
		cmdRevParity(os.Args[2:])
	case "table-parity":
		cmdTableParity(os.Args[2:])
	case "build-fw2":
		cmdBuildFw2(os.Args[2:])
	case "merge-fw2":
		cmdMergeFw2(os.Args[2:])
	case "filter-parent":
		cmdFilterParent(os.Args[2:])
	case "prune-sample":
		cmdPruneSample(os.Args[2:])
	case "prune-apply":
		cmdPruneApply(os.Args[2:])
	case "build-cwn-id":
		cmdBuildCwnID(os.Args[2:])
	case "prune-info-curves":
		cmdPruneInfoCurves(os.Args[2:])
	case "meta-attr":
		cmdMetaAttr(os.Args[2:])
	case "prune-sample-v2":
		cmdPruneSampleV2(os.Args[2:])
	case "pack-samples":
		cmdPackSamples(os.Args[2:])
	case "pack-w2v-cache":
		cmdPackW2VCache(os.Args[2:])
	case "dump-cwn-ctx":
		cmdDumpCwnCtx(os.Args[2:])
	case "dump-lattice":
		cmdDumpLattice(os.Args[2:])
	case "dump-samples":
		cmdDumpSamples(os.Args[2:])
	case "completion-replay":
		cmdCompletionReplay(os.Args[2:])
	case "completion-candidates":
		cmdCompletionCandidates(os.Args[2:])
	case "completion-suggest":
		cmdCompletionSuggest(os.Args[2:])
	case "score-completions":
		cmdScoreCompletions(os.Args[2:])
	default:
		fmt.Fprintln(os.Stderr, "unknown command:", os.Args[1])
		os.Exit(2)
	}
}
