# Jasmine 変換 学習・評価手順書

本ドキュメントは、**Jasmine 変換**（Mozc ラティスに対する高密度統計テーブル Pack v2 + LightGBM 第 2 パスリランカー `model.txt`）の**学習パイプライン（ゼロからの再構築）**および**公式ベンチマーク評価**の実行手順をまとめたものです。

---

## 全体構成

```text
[Stage 0] Mozc OSS 辞書・連接行列のエクスポート       (scripts/export_mozc_dict.py)
   ↓
[Stage 1] 拡張辞書（SudachiDict + NEologd）抽出・較正  (dict/clean_dict/)
   ↓
[Stage 2] FineWeb-2 統計構築・マージ・内容語 ID 変換   (cmd/jasmine-conversion)
   ↓
[Stage 3] Word2Vec 学習 (CUDA) & 対称 1 本圧縮        (training/w2v_cuda/, build_w2v_sym1_v100.py)
   ↓
[Stage 4] 学習文抽出・読み推定・ラティス/決定点生成    (training/scripts/ + cmd/jasmine-conversion dump-samples)
   ↓
[Stage 5] Meta-v2 枝刈りモデル学習・有効スコアカーブ   (train_meta_v2*.py, meta-attr, prune-info-curves)
   ↓
[Stage 6] Phase 5 容量配分・実体化・Pack v2 生成      (run_phase5_step1 / step2, prune-apply, pack)
   ↓
[Stage 7] 2 段階 RFE・LightGBM HPO・最終モデル確定    (run_pass2_slow_rfe, run_phase5_step4_hpo, run_packv2_top3_retrain)
   ↓
[Eval]    公式ベンチマーク評価 (AJIMEE-Bench / Anthy) (evalbench, eval_zenz.py, build_summary.py)
```

---

## 事前準備

### 1. ツールチェーンと依存パッケージ

- **Go**: `1.26` 以上（`go.mod` 準拠）
- **Python**: `3.11` 以上
- **CUDA Toolkit (`nvcc`)**: Word2Vec 学習（`training/w2v_cuda/w2v_cuda.cu`）および CUDA Permutation Importance（`training/exp_fw2_full/cuda_tree_pi.cu`）のビルドに必要
  - 既存ビルド例は Volta（`-arch=sm_70` / V100）指定のため、利用する GPU に合わせて `-arch=sm_XX` を調整してください。
- **LightGBM (CUDA 対応)**: Phase 5 の Optuna / RFE / HPO スクリプトは GPU 学習（`device="cuda"`）を使用します。

```bash
# Python 依存パッケージ
pip install -r requirements.txt

# Go CLI のビルドと単体テスト
go test ./...
go build -o jasmine-conversion ./cmd/jasmine-conversion
```

### 2. 外部データ・リポジトリ

| 資源 | 入手元・リビジョン | 用途 |
| :--- | :--- | :--- |
| **google/mozc** | [google/mozc (`183f4c76...`)](https://github.com/google/mozc/commit/183f4c761ca8b20e791ba32e1a73a67361480b7b) | システム辞書・品詞 ID・連接行列 |
| **FineWeb-2 (ja)** | Hugging Face `HuggingFaceFW/fineweb-2` (`jpn_Jpan/train/*.parquet`) | 拡張辞書頻度較正・統計 N-gram・Word2Vec・学習文抽出 |
| **SudachiDict** | `small_lex.csv` / `core_lex.csv` / `notcore_lex.csv` | 拡張辞書候補抽出 |
| **NEologd** | `mecab-user-dict-seed.20200910.csv.xz` | 拡張辞書候補抽出 |
| **AJIMEE-Bench** | [azooKey/AJIMEE-Bench](https://github.com/azooKey/AJIMEE-Bench) (`JWTD_v2/v1/evaluation_items.json`) | 公式ベンチマーク評価（200 問） |
| **Anthy corpus.1** | `scripts/prepare_anthy_corpus1.py` で自動取得 | 公式ベンチマーク評価（1,745 問） |

> **パスの設定について**  
> `cmd/jasmine-conversion/`、`dict/clean_dict/`、`training/` 配下の各ツール・スクリプトは、CLI 引数または環境変数（`FINEWEB2_TRAIN_DIR`, `CLEAN_DICT_DIR`, `SUDACHI_DIR`, `KKC_WORK_DIR`, `KKC_DATA_DIR`, `KKC_WORK_ROOT`, `JASMINE_BIN` 等）で入出力パスを指定します。実行環境に合わせて指定してください。

---

## パート 1: 学習パイプライン

### Stage 0: Mozc OSS 辞書・連接行列のエクスポート

`google/mozc` の `src/data/dictionary_oss/` から、後段の全工程で使う `mozc_system.tsv`・`pos_table.tsv`・`connection.bin`・`connection.json` を書き出します。

```bash
python scripts/export_mozc_dict.py \
  --mozc-dict-dir /path/to/mozc/src/data/dictionary_oss \
  --out /path/to/work/clean_dict
```

---

### Stage 1: 拡張辞書（SudachiDict + NEologd）抽出・FineWeb-2 コスト較正

`dict/clean_dict/` を使い、Mozc システム辞書にない語彙を優先度順（`Mozc > Sudachi(small) > Sudachi(core) > Sudachi(notcore) > NEologd`）で抽出し、FineWeb-2 上の出現頻度から Mozc 互換コストへ較正します。

```bash
# 1-1. Go バイナリのビルド
(cd dict/clean_dict && go build -o ac_count .)
(cd dict/clean_dict/cmd_rev && go build -o clean_dict_rev .)

# 1-2. Phase 1: SudachiDict + NEologd 抽出・品詞マッピング・重複排除
#      出力: clean_candidates.tsv, phase1_stats.json
python dict/clean_dict/phase1_extract.py \
  --out-dir /path/to/work/clean_dict \
  --sudachi-dir /path/to/sudachidict \
  --neologd-xz /path/to/mecab-user-dict-seed.20200910.csv.xz

# 1-3. Aho-Corasick カウント用パターン表の準備
#      出力: ac_patterns.tsv
python dict/clean_dict/prepare_ac_patterns.py \
  --work-dir /path/to/work/clean_dict \
  --unigram /path/to/work/corpus_natfull/stats/unigram.tsv

# 1-4. FineWeb-2 Parquet 上の Aho-Corasick 出現数カウント (Pass 1)
./dict/clean_dict/ac_count \
  -patterns /path/to/work/clean_dict/ac_patterns.tsv \
  -shardsDir /path/to/fineweb-2/jpn_Jpan/train \
  -python python3 \
  -streamPy "$(pwd)/scripts/stream_parquet.py" \
  -out /path/to/work/clean_dict/ac_counts.tsv \
  -metaOut /path/to/work/clean_dict/ac_meta.txt

# 1-5. Pass 1 コスト回帰 (clean_selected_pass1.tsv 生成)
python dict/clean_dict/phase3_cost.py \
  --work-dir /path/to/work/clean_dict \
  --unigram /path/to/work/corpus_natfull/stats/unigram.tsv \
  --ac /path/to/work/clean_dict/ac_counts.tsv \
  --out /path/to/work/clean_dict/clean_scored_pass1.tsv \
  --selected /path/to/work/clean_dict/clean_selected_pass1.tsv \
  --report /path/to/work/clean_dict/phase3_report_pass1.json

# 1-6. Pass 1 拡張辞書込みの逆変換辞書構築 → Viterbi 再カウント (Pass 2)
./dict/clean_dict/cmd_rev/clean_dict_rev build-rev-dict \
  -sys /path/to/work/clean_dict/mozc_system.tsv \
  -ext /path/to/work/clean_dict/clean_selected_pass1.tsv \
  -out /path/to/work/clean_dict/rev_dict_pass1.bin

./dict/clean_dict/cmd_rev/clean_dict_rev viterbi-recal \
  -dict /path/to/work/clean_dict/rev_dict_pass1.bin \
  -conn /path/to/work/clean_dict/connection.bin \
  -shardsDir /path/to/fineweb-2/jpn_Jpan/train \
  -python python3 \
  -streamPy "$(pwd)/scripts/stream_parquet.py" \
  -out /path/to/work/clean_dict/viterbi_counts.tsv

# 1-7. Pass 2 最終コスト較正 → 最終 rev_dict.bin 構築
python dict/clean_dict/phase3_cost.py \
  --work-dir /path/to/work/clean_dict \
  --unigram /path/to/work/corpus_natfull/stats/unigram.tsv \
  --ac /path/to/work/clean_dict/ac_counts.tsv \
  --viterbi /path/to/work/clean_dict/viterbi_counts.tsv \
  --out /path/to/work/clean_dict/clean_scored_pass2.tsv \
  --selected /path/to/work/clean_dict/clean_selected.tsv \
  --report /path/to/work/clean_dict/phase3_report.json

./dict/clean_dict/cmd_rev/clean_dict_rev build-rev-dict \
  -sys /path/to/work/clean_dict/mozc_system.tsv \
  -ext /path/to/work/clean_dict/clean_selected.tsv \
  -out /path/to/work/clean_dict/rev_dict.bin

# 1-8. (任意) Android アプリ向け LOUDS 辞書アセット生成 (dict/app_dict)
go run ./dict/app_dict extension \
  -tsv /path/to/work/clean_dict/clean_selected.tsv \
  -src-filter sudachi -suffix sudachi \
  -pos-table /path/to/jasmine/app/src/main/assets/pos_table.dat \
  -out-dir /path/to/jasmine/app/src/main/assets/sudachi

go run ./dict/app_dict extension \
  -tsv /path/to/work/clean_dict/clean_selected.tsv \
  -src-filter neologd -suffix neologd \
  -pos-table /path/to/jasmine/app/src/main/assets/pos_table.dat \
  -out-dir /path/to/jasmine/app/src/main/assets/neologd
```

---

### Stage 2: FineWeb-2 統計テーブル構築（単語・内容語・文字 N-gram）

`cmd/jasmine-conversion` の Go CLI を使い、FineWeb-2 全シャードを逆変換 Viterbi で分かち書きし、語彙（`fixed_vocab.txt`）・単語 N-gram・内容語 N-gram・文字 N-gram・Word2Vec 用テキストサンプルを一括構築します。

> **リーク除外**: `build-fw2` 実行時、評価セット（`AJIMEE-Bench` 等）および学習文と重複する文・文書は `-excl-norm` / `-excl-keys` で統計から除外します。

```bash
# 2-1. 固定語彙 (fixed_vocab.txt) の構築
./jasmine-conversion build-vocab ...

# 2-2. FineWeb-2 シャード単位の逆変換・スピル出力 (scripts/stream_parquet.py を使用)
./jasmine-conversion build-fw2 ...

# 2-3. ブロック単位スピルデータのマージ → 親テーブル (tables/, stats/) 生成
./jasmine-conversion merge-fw2 ...

# 2-4. 親テーブルの最小頻度フィルタ (char_rev 等)
./jasmine-conversion filter-parent ...

# 2-5. 内容語 N-gram ID テーブル (tables_cword_id/) の構築
./jasmine-conversion build-cwn-id ...
```

---

### Stage 3: Word2Vec 学習（CUDA）と対称 1 本圧縮（`w2v_sym1`）

FineWeb-2 から抽出した `w2v_sample/sample_block_*.txt.gz` を使い、GPU 上で Skip-Gram Negative Sampling（256 次元、`window=5`, `negative=5`）を学習したのち、入力ベクトル $U$・出力ベクトル $V$ を厳密な対称低ランク分解（$M = \frac{1}{2}(UV^\top + VU^\top)$）で 1 本の埋め込み行列 + 符号ベクトルへ圧縮します。

```bash
# 3-1. CUDA Word2Vec バイナリのビルド (GPU アーキテクチャに合わせて -arch を指定)
nvcc -O3 -arch=sm_70 -std=c++17 -Xcompiler "-O3 -fopenmp" \
  training/w2v_cuda/w2v_cuda.cu -o w2v_cuda -lz

# 3-2. 学習実行・検証 (vectors.tsv / vectors_out.tsv を出力)
WORK_DIR=/path/to/work/w2v \
VOCAB=/path/to/work/clean_dict/fixed_vocab.txt \
INPUT_DIR=/path/to/work/w2v_sample \
OUT_DIR=/path/to/work/w2v_out \
bash training/w2v_cuda/run_full_w2v.sh

# 単体検証のみ行う場合:
python training/w2v_cuda/verify_vectors.py \
  --vectors /path/to/w2v_out/vectors.tsv \
  --vocab /path/to/clean_dict/fixed_vocab.txt \
  --dim 256

# 3-3. 対称 1 本圧縮 (w2v_sym1_emb_256.f32, w2v_sym1_sign.npy, w2v_sym1_minicache.bin)
python training/exp_fw2_full/build_w2v_sym1_v100.py \
  --in-tsv /path/to/w2v_out/vectors.tsv \
  --out-tsv /path/to/w2v_out/vectors_out.tsv \
  --out-dir /path/to/w2v_sym1
```

---

### Stage 4: 学習文抽出・読み推定・ラティス／決定点データ生成

GBDT リランカーの学習・検証用データ（`samples_yomi4b`）を用意します。

1. **統計と重複しない自然な学習文の抽出**:
   ```bash
   # FineWeb-2 から統計未使用文書を抽出し読み付け用チャンクを出力
   python training/scripts/kkc_natreg_sentences.py extract
   ```
2. **読み推定モデルによる読み付与**:
   - 公開している読み推定モデルで `inputs/chunk_*.jsonl` にひらがな読みを付与し、`outputs/*.jsonl` として保存します。
   - その後、読みを結合して学習・検証ソース JSONL を生成します：
   ```bash
   python training/scripts/kkc_natreg_sentences.py sources
   ```
3. **ラティス・決定点（`train_regions.jsonl` / `train_decisions.jsonl`）の生成**:
   （`-assets /path/to/jasmine/app/src/main/assets` を指定すると Android 同梱 LOUDS 辞書から直接生成します。`-max-sentences` の既定値は `0`（全件）です。旧 `JasmineConversionSampleTest` と同様に `train` を先頭 30,000 文に制限する場合は `-max-sentences 30000` を指定してください）
   ```bash
   ./jasmine-conversion dump-samples \
     -assets /path/to/jasmine/app/src/main/assets \
     -conn /path/to/work/clean_dict/connection.bin \
     -src /path/to/work/samples/train_src.jsonl \
     -out-dir /path/to/work/samples \
     -set train -region-mode natural -region-mix M1 -max-sentences 30000
   ```
4. **バイナリサンプルキャッシュ（`samples_yomi4b.bin`）および w2v キャッシュの生成**:
   ```bash
   ./jasmine-conversion pack-samples ...
   ./jasmine-conversion pack-w2v-cache ...
   ```

---

### Stage 5: Meta-v2 枝刈りモデル学習と有効スコアカーブ生成

各 N-gram / Word2Vec エントリが変換損失にどれだけ寄与するかを予測する **Meta-v2 枝刈りモデル**を学習し、全テーブルの Prefix Closure 込みサイズ-精度カーブおよびスコアキャッシュを構築します。

```bash
# 5-1. 100% Out-of-Fold 155 列リランカー 3 本の学習 (train 限定・valid ゼロ接触)
python training/exp_fw2_full/train_meta_v2_rerankers.py

# 5-2. 各キーの真の変換損失寄与 ΔL_e 計測 (meta-attr) と枝刈り学習データ生成 (prune-sample-v2)
./jasmine-conversion meta-attr ...
./jasmine-conversion prune-sample-v2 ...

# 5-3. Meta-v2 Tweedie abs モデル学習 (meta_<tbl>.txt)
python training/exp_fw2_full/train_meta_v2.py

# 5-4. Meta-v2 無偏 sgn 純符号率モデル学習 (meta_<tbl>_purity.txt)
python training/exp_fw2_full/train_meta_v2_sgn.py

# 5-5. フルコーパス上の Prefix Closure 込み有効スコアヒストグラム・カーブ生成
./jasmine-conversion prune-info-curves ...
```

---

### Stage 6: Phase 5 容量配分確定・テーブル実体化・Pack v2 生成

4 テーブル（`wng` / `chr` / `cwn` / `w2v`）の容量配分（`1GB` / `5GB` / `10GB`）を確定し、実テーブルの枝刈り・Pack v2 バイナリ圧縮（`-verify=true` 付き）・243 列候補プールの raw 特徴量抽出を実行します。

```bash
# 6-1. 4 テーブル容量配分 Optuna 探索 (または 13 点 5-seed 直接比較で配分確定)
python training/exp_fw2_full/run_phase5_4tbl_optuna_v100.py
# 既定比率固定の 13 点 5-seed 比較で phase5_step1_final_allocs.json を確定する場合:
python training/exp_fw2_full/run_phase5_step1_13pt_5seed_v100.py

# 6-2. 実 prune-apply → 対称 w2v 実体化 → pack -verify=true → 243 列 raw 特徴量抽出 (ローカル完結)
KKC_DATA_DIR=/path/to/work \
JASMINE_BIN=/path/to/jasmine-conversion \
python training/exp_fw2_full/run_phase5_step2_materialize.py \
  --allocs /path/to/phase5_step1_final_allocs.json \
  --budgets 10GB,5GB,1GB
```

> **Pack v2 単独コマンドでのビルド**  
> 個別にパック生成・検証を行う場合は `./jasmine-conversion pack` を直接実行できます（`1GB` は `-w2v-mode svdp5_nf4`、`5GB` / `10GB` は `-w2v-mode int8`、共通で `-count-mode log11 -w2v-which sym -skip-tables pair -verify=true`）。

---

### Stage 7: 2 段階 RFE・LightGBM HPO・最終 `model.txt` 確定

243 列の raw 特徴量（`cols_phase5_243_nopmi_w2vsym_full.json`）から、CUDA Permutation Importance を用いた 2 段階 RFE で最適な特徴量集合（149 列）を選定し、ハイパーパラメータ最適化（HPO）と最終モデル出力を行います。

```bash
# 7-1. CUDA Differential Tree Permutation Importance 共有ライブラリのビルド
nvcc -O3 -arch=sm_70 --shared -Xcompiler -fPIC \
  training/exp_fw2_full/cuda_tree_pi.cu \
  -o training/exp_fw2_full/libcuda_tree_pi.so

# 7-2. 2 段階 RFE (Stage 1: 5 列刻みスキャン → Stage 2: 1 列刻み精密探索)
python training/exp_fw2_full/run_pass2_slow_rfe_v100.py \
  --budget 5GB \
  --raw-dir /path/to/p5_4tbl_raw/p5_4tbl_5GB \
  --out-dir /path/to/rfe_5GB \
  --gpu 0

# 7-3. RFE 確定列 (c_opt) に対する LightGBM HPO (木本数上限 T_MAX <= 700) とモデル保存
python training/exp_fw2_full/run_phase5_step4_hpo_v100.py \
  --budget 5GB \
  --raw-dir /path/to/p5_4tbl_raw/p5_4tbl_5GB \
  --rfe-summary /path/to/rfe_5GB/rfe_5GB_summary.json \
  --out-dir /path/to/hpo_5GB \
  --gpu 0

# 7-4. (5GB / 10GB Pack v2 詰め直し版) Top-3 ハイパラ候補の 3-seed 再学習と最終確定
python training/exp_fw2_full/run_packv2_top3_retrain_v100.py \
  --budget 5GB \
  --raw-dir /path/to/p5_4tbl_raw/p5_4tbl_5GB \
  --rfe-summary /path/to/rfe_5GB/rfe_5GB_summary.json \
  --hpo-trials-jsonl /path/to/hpo_5GB/hpo_5GB_trials.jsonl \
  --out-dir /path/to/final_5GB \
  --gpu 0
```

確定した `model.txt` を対応する Pack v2 ディレクトリ（`1GB` / `5GB` / `10GB`）に配置すれば、配布可能なモデル一式が完成します。

---

## パート 2: 公式ベンチマーク評価手順

評価プロトコルは Zenzai 原論文（NLP2025 `P1-19` p.3）および `azooKey/AJIMEE-Bench` `utils.py` 準拠（**正規化なし・Acc@1・micro CER**）です。

### Eval 1: 評価データの準備

1. **`AJIMEE-Bench` (`JWTD_v2/v1`, 200 問)**:
   - [azooKey/AJIMEE-Bench](https://github.com/azooKey/AJIMEE-Bench) から `JWTD_v2/v1/evaluation_items.json` を取得します。
2. **`Anthy corpus.1` (1,745 問)**:
   ```bash
   python scripts/prepare_anthy_corpus1.py \
     --raw .tmp/anthy_corpus1_raw.txt \
     --out .tmp/anthy_corpus1_items.jsonl
   ```
3. **評価用ラティスと連接行列の用意**:
   - `connection.bin` / `connection.json` は Stage 0（`scripts/export_mozc_dict.py`）で生成します。
   - `ajimee_lattices.jsonl` / `anthy_corpus1_lattices.jsonl` は `./jasmine-conversion dump-lattice` で生成します（`-assets` による Android LOUDS 辞書読み込み、または `-sys` / `-ext` / `-symbol` による TSV 読み込みの両方に対応）：
   ```bash
   ./jasmine-conversion dump-lattice \
     -assets /path/to/jasmine/app/src/main/assets \
     -conn /path/to/work/clean_dict/connection.bin \
     -input /path/to/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json \
     -prefix ajimee \
     -out .tmp/ajimee_lattices.jsonl

   ./jasmine-conversion dump-lattice \
     -assets /path/to/jasmine/app/src/main/assets \
     -conn /path/to/work/clean_dict/connection.bin \
     -input .tmp/anthy_corpus1_items.jsonl \
     -out .tmp/anthy_corpus1_lattices.jsonl
   ```

### Eval 2: Jasmine（Pack v2 実パック）とベースライン D0 の評価

```bash
# 素の Mozc + 拡張辞書 (ベースライン D0)
./jasmine-conversion evalbench -d0-only \
  -name ajimee -label "Mozc + 拡張辞書 (D0)" \
  -conn /path/to/connection.bin \
  -lattices /path/to/ajimee_lattices.jsonl \
  -answers /path/to/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json \
  -answer-prefix ajimee \
  -out .tmp/mozc_d0_ajimee.json

./jasmine-conversion evalbench -d0-only \
  -name anthy_corpus1 -label "Mozc + 拡張辞書 (D0)" \
  -conn /path/to/connection.bin \
  -lattices /path/to/anthy_corpus1_lattices.jsonl \
  -answers .tmp/anthy_corpus1_items.jsonl \
  -out .tmp/mozc_d0_corpus1.json

# Jasmine 実パック (1GB / 5GB / 10GB の例: 5GB)
./jasmine-conversion evalbench \
  -packed-dir /path/to/5GB \
  -name ajimee -label "Jasmine 5GB (4.999 GB)" \
  -conn /path/to/connection.bin \
  -lattices /path/to/ajimee_lattices.jsonl \
  -answers /path/to/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json \
  -answer-prefix ajimee \
  -out .tmp/jasmine_5gb_ajimee.json

./jasmine-conversion evalbench \
  -packed-dir /path/to/5GB \
  -name anthy_corpus1 -label "Jasmine 5GB (4.999 GB)" \
  -conn /path/to/connection.bin \
  -lattices /path/to/anthy_corpus1_lattices.jsonl \
  -answers .tmp/anthy_corpus1_items.jsonl \
  -out .tmp/jasmine_5gb_corpus1.json
```

### Eval 3: `zenz` 比較実測（`llama-server`、`Q5_K_M` 統一）

```bash
# AJIMEE-Bench (原論文準拠・分割なし)
python scripts/eval_zenz.py \
  --model /path/to/zenz-v3.2-small-Q5_K_M.gguf \
  --label "zenz-v3.2-small (Q5_K_M)" \
  --dataset /path/to/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json \
  --dataset-name ajimee --prefix ajimee \
  --out .tmp/zenz_v32_small_q5_nosplit_ajimee.json

# AJIMEE-Bench (参考: splitted_input_for_limited_input_length あり)
python scripts/eval_zenz.py \
  --model /path/to/zenz-v3.2-small-Q5_K_M.gguf \
  --label "zenz-v3.2-small (Q5_K_M)" \
  --dataset /path/to/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json \
  --dataset-name ajimee --prefix ajimee --use-split \
  --out .tmp/zenz_v32_small_q5_ajimee.json

# Anthy corpus.1
python scripts/eval_zenz.py \
  --model /path/to/zenz-v3.2-small-Q5_K_M.gguf \
  --label "zenz-v3.2-small (Q5_K_M)" \
  --dataset .tmp/anthy_corpus1_items.jsonl \
  --dataset-name anthy_corpus1 \
  --out .tmp/zenz_v32_small_q5_corpus1.json
```

### Eval 4: 公式サマリー（`bench/results/summary.json`）の一括検算・更新

`.tmp/` 以下に全モデルの精度評価 JSON（20 本）が揃った状態で以下を実行すると、micro CER / macro CER / Acc@1 を検算して `bench/results/summary.json` を再生成します（既存の `speed_benchmark` セクションは保持されます）。

```bash
python scripts/build_summary.py
```

### Eval 5: Android 実機変換速度ベンチマーク（1 打鍵あたり逐次変換）

[Jasmine Android](https://github.com/pakutoma/jasmine-android) 実機での 1 打鍵あたり変換速度（`AJIMEE-Bench` 200 問・全 5,820 打鍵、変換エンジン直接呼び出し・空ユーザー辞書条件）を再現する手順です。

1. `bench/android/README.md` の手順に従い、`bench/android/app/src/benchmarkRelease/` を `jasmine-android` へ適用して `benchmarkRelease` APK をインストールし、ART AOT を固定します。
   ```bash
   ./gradlew :app:installBenchmarkRelease
   adb shell cmd package compile -m speed -f net.pakutoma.jasmine
   ```
2. `scripts/bench_android_speed.py` を実行して、`base`（素の Mozc + 拡張辞書）・`jasmine_5gb`（Jasmine 変換 標準版）・`zenz`（`zenz-v3.2-small` `Q5_K_M`, Android ARM64 `llama-server` CPU, `cache_prompt=true`）を同一端末・CPU 統一で計測します（初回インストール直後の `getExternalFilesDir()` 初期化も自動で行われます）。
   ```bash
   python scripts/bench_android_speed.py \
     --ajimee-json /path/to/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json \
     --pack-dir /path/to/5GB \
     --llama-pkg-dir /path/to/llama-android-arm64 \
     --zenz-model /path/to/zenz-v3.2-small-Q5_K_M.gguf \
     --models base,jasmine_5gb,zenz \
     --datasets ajimee \
     --app-warmup 1 \
     --app-runs 3 \
     --zenz-threads 6 \
     --zenz-cpu-mask 0x3F \
     --zenz-runs-ajimee 1
   ```
3. 3 モデル分の結果 JSON（`.tmp/speed_android_inc_{mozc_d0,jasmine_5gb,zenz_v32_small_q5}_ajimee.json`）が揃ったら、以下で `bench/results/summary.json` の `speed_benchmark` セクションを更新できます。
   - 速度セクションのみ更新する場合（既存の精度 `results` を保持、精度 JSON 20 本は不要）:
     ```bash
     python scripts/build_summary.py --speed-only
     ```
   - 精度 JSON 20 本＋速度 JSON 3 本を同時に再集計する場合:
     ```bash
     python scripts/build_summary.py --include-speed
     ```
