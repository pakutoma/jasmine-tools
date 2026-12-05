# jasmine-tools

**Jasmine 変換**（Mozc ラティスに対する高密度統計テーブル + LightGBM / GBDT 第 2 パスリランカー）の学習・テーブル圧縮（Pack v2）・辞書ビルダー・補完ランカー・参照評価実装（Go）および公式ベンチマークを管理するツール群リポジトリです。

配布モデルは Hugging Face（[pakutoma/jasmine-conversion](https://huggingface.co/pakutoma/jasmine-conversion)）で公開しており、以下の IME で共通に利用されます。

- **Android IME**: [Jasmine](https://github.com/pakutoma/jasmine)
- **Windows IME**: [JasmineMozc](https://github.com/pakutoma/jasmine-mozc)

---

## 公式変換精度ベンチマーク

外部公開データセット 2 種（[`AJIMEE-Bench` (`JWTD_v2/v1`)](https://github.com/azooKey/AJIMEE-Bench) 200 問および [Anthy `corpus.1.txt`](https://github.com/netsphere-labs/anthy/blob/master/corpus/corpus.1.txt) 1,745 問）において、**正規化なし**（NFKC 正規化・全角半角変換を一切行わない生文字列比較）で計測した結果です。

### 評価プロトコル（NLP2025 `P1-19` / `AJIMEE-Bench` 準拠）
- **評価指標**: Zenzai 原論文（NLP2025 `P1-19` p.3）および `azooKey/AJIMEE-Bench` `utils.py` と同一定義
  - **`Acc@1`**: 第 1 候補が許容解リスト（`expected_output`）のいずれかと完全一致した割合
  - **`CER`（micro 平均）**: $\text{CER} = \frac{\sum_i \text{EditDistance}(x_i, y_i)}{\sum_i \text{Length}(x_i)}$（複数許容解がある場合は最小 CER となる正解 $x_i$ を代表値として採用）
- **入力条件**: 原論文に合わせ、入力長制限のない手法（Jasmine・`zenz`）はすべて**分割なしの一括入力**で評価（原論文 p.6 記載の通り、`splitted_input_for_limited_input_length` は Google CGI API 等の入力長制限向け。`zenz` に分割を適用した参考値も下表に併記）。
- **Jasmine 変換**: Hugging Face 配布の Pack v2 実パック（`1GB` / `5GB` / `10GB`）と `model.txt` を Go 参照実装（`evalbench`、`Linf, tau=0`）で評価。ラティスは [google/mozc](https://github.com/google/mozc/commit/183f4c761ca8b20e791ba32e1a73a67361480b7b)（`183f4c761ca8b20e791ba32e1a73a67361480b7b`）相当の Mozc OSS システム辞書 + Apache-2.0 拡張辞書（`dict/`）で構築。
  - Android（Kotlin）および Windows（JasmineMozc C++）の実パック推論実装は、Go 参照実装と厳密なパリティ検証を行っています。
- **`zenz`（比較実測）**: 実用配布形式である **`Q5_K_M` 量子化**に統一し、`llama-server`（貪欲デコード、`top_k=1`、`MAX_TOKENS=128`、生成のみ）により同一条件で実測（`scripts/eval_zenz.py`）。

### 実測比較（同一条件・正規化なし・micro CER・`Q5_K_M` 統一）

| モデル（サイズ） | `AJIMEE-Bench` (`200`)<br>Acc@1 | `AJIMEE-Bench` (`200`)<br>CER | `Anthy corpus.1` (`1,745`)<br>Acc@1 | `Anthy corpus.1` (`1,745`)<br>CER |
| :--- | ---: | ---: | ---: | ---: |
| 素の Mozc + 拡張辞書（ベースライン `D0`） | 55.00% (`110/200`) | 4.99% | 63.67% (`1,111/1,745`) | 5.69% |
| `zenz-v3.2-small` (`Q5_K_M`, `70.4 MB`, 生成のみ) | 85.00% (`170/200`) | 1.77% | 69.74% (`1,217/1,745`) | 4.52% |
| `zenz-v2.5-medium` (`Q5_K_M`, `219.4 MB`, 生成のみ) | 87.00% (`174/200`) | 4.47% | 69.80% (`1,218/1,745`) | 4.58% |
| **Jasmine `1GB`** (`0.992 GB`) | **84.50%** (`169/200`) | **1.60%** | **70.43%** (`1,229/1,745`) | **4.35%** |
| **Jasmine `5GB`** (`4.999 GB`) | **88.50%** (`177/200`) | **1.23%** | **71.06%** (`1,240/1,745`) | **4.23%** |
| **Jasmine `10GB`** (`9.968 GB`) | **88.50%** (`177/200`) | **1.18%** | **70.43%** (`1,229/1,745`) | **4.33%** |

※ `zenz-v2.5-medium` の生成のみ・分割なし条件では、超長文 2 問で繰り返し崩壊が発生して CER が大きくなります（NLP2025 `P1-19` p.4 の記述と一致）。参考として、`AJIMEE-Bench` の `splitted_input_for_limited_input_length`（33 問）で長文分割して崩壊を回避した場合の実測値も下表に示します。また、同論文 Table 1 における外部参考値として、Google 日本語入力（CGI API、長文分割あり）は `54.0% / 6.7%`、`gpt-4o-2024-08-06` は `56.0% / 7.7%` が報告されています。

### `AJIMEE-Bench` 文脈あり / なし内訳

| モデル | 全体 (`200`)<br>Acc@1 / CER | 左文脈あり (`100`)<br>Acc@1 / CER | 左文脈なし (`100`)<br>Acc@1 / CER |
| :--- | :---: | :---: | :---: |
| 素の Mozc + 拡張辞書 (`D0`) | 55.00% / 4.99% | 52.00% / 6.08% | 58.00% / 3.98% |
| `zenz-v3.2-small` (`Q5_K_M`, 分割なし) | 85.00% / 1.77% | 82.00% / 2.13% | 88.00% / 1.45% |
| `zenz-v2.5-medium` (`Q5_K_M`, 分割なし) | 87.00% / 4.47% | 85.00% / 8.06% | 89.00% / 1.18% |
| *(参考)* `zenz-v3.2-small` (`Q5_K_M`, 公式分割あり) | 85.50% / 1.87% | 82.00% / 2.37% | 89.00% / 1.40% |
| *(参考)* `zenz-v2.5-medium` (`Q5_K_M`, 公式分割あり) | 87.50% / 1.28% | 86.00% / 1.38% | 89.00% / 1.18% |
| **Jasmine `1GB`** | **84.50%** / **1.60%** | 80.00% / 2.35% | 89.00% / 0.90% |
| **Jasmine `5GB`** | **88.50%** / **1.23%** | 87.00% / 1.82% | 90.00% / 0.68% |
| **Jasmine `10GB`** | **88.50%** / **1.18%** | 86.00% / 1.67% | 91.00% / 0.72% |

機械可読な集計サマリー（micro CER・macro CER・Android 実機変換速度を含む）は [bench/results/summary.json](bench/results/summary.json) に収録しています。

---

## 公式変換速度ベンチマーク（Android 実機・逐次入力）

[Jasmine Android](https://github.com/pakutoma/jasmine-android) の README に掲載している変換速度比較の詳細条件および実測値です。同一の Android 実機上で、かな漢字変換の実利用（1 文字入力するたびに変換候補を更新する逐次変換）を再現し、**CPU のみ・バッチサイズ 1**で**変換エンジンを直接呼び出した際の 1 打鍵あたりの処理時間**（IME の UI 描画や入力イベント処理は含まない）を計測しました。

### 実測結果（`AJIMEE-Bench` 200 問・計 5,820 打鍵）

| モデル・エンジン | 実行条件（同一実機・CPU） | 平均<br>（全 5,820 打鍵） | 中央値 (`p50`) | `p95` | 文末打鍵の平均<br>（200 問） | `zenz` 比<br>相対速度（平均） |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 素の Mozc + 拡張辞書 | CPU 1 スレッド（Android 実機 APK） | 2.14 ms | 1.32 ms | 4.91 ms | 2.68 ms | 33.5x |
| ニューラル変換モデル `zenz-v3.2-small` (`Q5_K_M`, `70.4 MB`) | CPU 6 スレッド最速設定（`llama-server`, KV キャッシュ有効） | 71.71 ms | 52.19 ms | 189.26 ms | 89.07 ms | 1.00x |
| **Jasmine 変換 標準版 (`5GB`)** | **CPU 1 スレッド（Android 実機 APK）** | **5.38 ms** | **4.40 ms** | **12.60 ms** | **5.82 ms** | **13.3x** |

### 計測環境・共通プロトコル

- **計測端末**: Samsung Galaxy S25（モデル番号 `SCG31` / SoC Snapdragon 8 Elite `SM8750` / CPU 8 コア / RAM 12 GB / Android 17）
- **データセットと逐次入力方式**: [`AJIMEE-Bench`](https://github.com/azooKey/AJIMEE-Bench) (`JWTD_v2/v1`) 全 200 問を分割なしで使用。各問題の読み文字列を先頭 1 文字から末尾まで 1 文字ずつ伸ばしながら逐次変換（`reading[0..k]`、`k = 1..len(reading)`）し、合計 **5,820 打鍵（ステップ）** の 1 打鍵あたり処理時間（平均・`p50`・`p95`）および各文の最終打鍵（200 問）の平均を集計しています。
- **ハードウェア条件の統一**: 3 対象すべて同一実機上で **CPU のみ**（NPU / GPU オフロードなし）・**バッチサイズ 1 の逐次実行**で計測しました。計測中は画面常時点灯（終了後に元設定へ復元）とし、バッテリー温度を前後で記録しています。
- **実 IME との適用範囲の差**:
  - ユーザー辞書・学習辞書の影響を排除するため、ハーネスは空のユーザー辞書・学習辞書（`userDictionaryRepository = null, learnRepository = null`）条件で計測します（公式実測値も初期状態の空ユーザー辞書で計測）。
  - 現行の Jasmine Android の IME 実行経路（`JasmineConversionRuntime`）には 100 文字の入力長上限がありますが、速度ベンチマークハーネスは `JasmineConversionDraftConverter.convert` を直接呼び出すため、`AJIMEE-Bench` 最長問題（`ajimee-1236`, 117 文字）の末尾 17 打鍵も含めて全 5,820 打鍵を統一計測しています。
- **文末打鍵出力の精度検算**: 各計測ランの文末打鍵（`k = len(reading)`）の第 1 候補出力を公式変換精度ベンチマークと比較しています（モデル別の差異は下記を参照）。

### 各エンジンの詳細な計測条件

1. **素の Mozc + 拡張辞書 / Jasmine 変換 標準版 (`5GB`)**（[bench/android/](bench/android/)・[scripts/bench_android_speed.py](scripts/bench_android_speed.py)）
   - **ビルドと AOT 固定**: 本番リリースと同等の R8 / ART 最適化（`debuggable = false`, `minifyEnabled = true`）を施した `benchmarkRelease` ビルドを端末にインストールし、`adb shell cmd package compile -m speed -f net.pakutoma.jasmine` で AOT コンパイルを固定しています。
   - **計測ハーネス**: 単一ワーカースレッド（CPU 1 スレッド）で動作する専用 Activity（`SpeedBenchmarkActivity`）から、組み込み拡張辞書（SudachiDict + NEologd）をロード済みの状態で各打鍵の処理時間を `System.nanoTime()` で計測しました。ウォームアップ 1 周（5,820 打鍵）ののち、各ラン開始前にテーブルキャッシュ・逐次変換キャッシュをリセットして本計測 **3 反復**を実行し、各指標の中央値を採用しています（プロファイラは無効）。
   - **素の Mozc + 拡張辞書（`mode=base`）**: `KanaKanjiEngine.getDraftCandidatesLatticeOnly(input, n = 1, ...)` により、後処理を除いた純粋なラティス構築＋最短経路探索を計測しました（3 ラン個別平均: `2.076` / `2.143` / `2.144 ms`、1 ラン合計 `12.47 s`、温度 `41.5℃ → 41.0℃`）。
     - 文末精度: `111/200`（`Acc@1 = 55.50%`, micro CER `4.94%`）。Go 参照実装 `D0`（`110/200 = 55.00%`, micro CER `4.99%`）とは、Android アプリ側のラティス探索の同点タイブレーク差等により `14/200` 問で出力差があります。
   - **Jasmine 変換 標準版 (`5GB`, `mode=jasmine`)**: Pack v2 実パック（`4.999 GB`）をロードし、ラティス構築（`KanaKanjiEngine.getDraftLatticeWords`）＋リランキング（`JasmineConversionDraftConverter.convert`、打鍵跨ぎの候補単位 3 分割キャッシュ・LightGBM L1/L2 木途中再開・高速後ろ向き Viterbi DP を含む）の合計時間を計測しました。
     - 3 ラン個別平均: `5.377` / `5.271` / `5.384 ms`（中央値 **`5.377 ms`**、内訳: ラティス構築 `0.620 ms` + Jasmine 推論部 `4.757 ms`、1 ラン合計 `31.29 s`）。なお本数値は 3 分割キャッシュ導入時の Galaxy S25 実測記録値（同一端末・同一 `benchmarkRelease` + AOT `speed`・同一 5,820 打鍵プロトコル）に基づきます。
     - 文末精度: `177/200`（`Acc@1 = 88.50%`, micro CER `1.23%`）。Go 参照実装と `200/200` 問すべて文字列一致（`diff = 0/200`）。なお、3 分割キャッシュ ON/OFF 間の 0-ULP ビット完全一致は Jasmine Android 側のユニットテスト（`JasmineConversionCacheTest`）で別途検証しています。

2. **ニューラル変換モデル `zenz-v3.2-small` (`Q5_K_M`, `70.4 MB`)**（[scripts/bench_android_speed.py](scripts/bench_android_speed.py)）
   - **ランタイムとスレッド設定**: 公式配布の `Q5_K_M` GGUF を同一端末上の Android ARM64 版 `llama-server`（`-ngl 0 -c 512 -np 1 --no-webui --override-kv tokenizer.ggml.pre=str:gpt-2 --override-kv tokenizer.ggml.eos_token_id=int:<stop_id>`）で CPU 実行しました。事前スイープ（`-t 1, 2, 4, 6, 8` × コア配置）で最速だった **Performance クラスタ 6 コア固定（`-t 6 --cpu-mask 0x3F --cpu-strict 1`）** を採用しています。
   - **推論・KV キャッシュ条件**: 貪欲デコード（`temperature = 0.0`, `top_k = 1`, `samplers = ["top_k"]`, `n_predict = 128`, `stop = ["</s>", "\uEE00", "\uEE01", "\uEE02"]`）とし、逐次入力でプロンプトのプレフィックスを再利用できるよう **`cache_prompt = true`** を有効化しています（実測 KV キャッシュヒット率 **`88.5%`**、平均デコード速度 `287.6 tok/s`）。
   - **計測対象時間**: 先頭 5 問（各最大 8 打鍵）のウォームアップ後に全 5,820 打鍵を連続実行し、サーバ起動・HTTP 通信・トークナイズ時間を除外した **`llama.cpp` 内部タイマー（`timings.prompt_ms + timings.predicted_ms`）** を採用しています（Zenz 側に有利な純粋推論時間ベース。内訳: `prompt_ms = 9.06 ms` + `predicted_ms = 62.66 ms` = `71.71 ms`、通信・トークナイズ込みの wall 平均は `83.59 ms`、1 ラン純推論合計 `417.36 s` / wall `487.25 s`、HTTP 500 失敗 `0` 件、温度 `33.3℃ → 41.9℃`）。
     - 文末精度: `Acc@1 = 170/200 (85.00%)` は一括公式評価と一致する一方、逐次入力時の KV キャッシュ再利用に伴う演算順差により長文崩れ箇所が変化し、micro CER は `4.68%`（一括公式評価では `1.77%`）となっています。

---

## モデルバリアント（Pack v2）

| バリアント | 合計サイズ（テーブル + `model.txt`） | 有効 N-gram 総件数 | Word2Vec 仕様（`w2v_which=sym`） | 特徴量数 |
| :--- | ---: | ---: | :--- | ---: |
| **`1GB`** | `0.992 GB` (`0.924 GiB`) | 3.78 億件 | `256d svdp5_nf4`（頻度上位 `900,000` 語、`118.8 MB`） | 149 列 |
| **`5GB`** | `4.999 GB` (`4.655 GiB`) | 20.77 億件 | `256d int8`（全語彙 `1,441,386` 語、`374.8 MB`） | 149 列 |
| **`10GB`** | `9.968 GB` (`9.283 GiB`) | 45.08 億件 | `256d int8`（全語彙 `1,441,386` 語、`374.8 MB`） | 149 列 |

---

## リポジトリ構成

```text
cmd/jasmine-conversion/   Go 実装（統計構築・Pack v2 生成・ラティス/サンプル生成 `dump-lattice`/`dump-samples`・参照評価 CLI `evalbench`）
dict/app_dict/            Jasmine Android 向け記号・拡張辞書 LOUDS アセット生成 Go ビルダー
dict/clean_dict/          拡張辞書（SudachiDict + NEologd）抽出・FineWeb-2 コスト較正パイプライン
dict/english_dict/        英語辞書（ESDB + FineWeb）生成 Go ビルダー
dict/mozc_dict/           JasmineMozc 向け拡張辞書（`dictionary_jasmine_*.txt`）変換 Go CLI
bench/android/            Android 実機変換速度ベンチマーク用ハーネス (`SpeedBenchmarkActivity.kt` / 適用手順)
bench/results/            公式ベンチマーク集計サマリー (summary.json)
scripts/                  補助・ベンチマーク用スクリプト (stream_parquet.py / export_mozc_dict.py / eval_zenz.py / bench_android_speed.py / prepare_anthy_corpus1.py / build_summary.py)
training/                 本番モデル学習パイプライン (Phase 5 Meta-v2 / 対称 w2v / RFE・HPO / CUDA Word2Vec / 学習文抽出)
TRAINING_AND_EVALUATION.md ゼロからの学習・Pack v2 生成・公式評価の全手順書
requirements.txt          Python 依存パッケージ一覧
```

ゼロからの学習・Pack v2 生成および公式ベンチマーク評価の詳しい手順は [TRAINING_AND_EVALUATION.md](TRAINING_AND_EVALUATION.md) を参照してください。

---

## ビルドとベンチマーク再現手順

### 1. ビルド・テスト
```bash
go test ./...
go build -o jasmine-conversion ./cmd/jasmine-conversion
```

### 2. 評価データの準備
- **`AJIMEE-Bench`**: [azooKey/AJIMEE-Bench](https://github.com/azooKey/AJIMEE-Bench)（`JWTD_v2/v1/evaluation_items.json`、CC-BY-SA 3.0）
- **`Anthy corpus.1`**: Public Domain。以下のスクリプトで取得・変換します。
  ```bash
  python scripts/prepare_anthy_corpus1.py \
    --raw .tmp/anthy_corpus1_raw.txt \
    --out .tmp/anthy_corpus1_items.jsonl
  ```
- **ラティス生成**: `./jasmine-conversion dump-lattice` で `ajimee` / `anthy_corpus1` の `*_lattices.jsonl` を生成します（`connection.bin` は `scripts/export_mozc_dict.py` で生成。`-assets <jasmine/app/src/main/assets>` で Android アプリ同梱 LOUDS 辞書から直接生成することも可能です）。
  ```bash
  # Android アプリ同梱 LOUDS 辞書から直接生成する場合 (アプリ実機ラティスとバイト完全一致)
  ./jasmine-conversion dump-lattice \
    -assets <path/to/jasmine/app/src/main/assets> \
    -conn <path/to/connection.bin> \
    -input <path/to/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json> \
    -prefix ajimee \
    -out .tmp/ajimee_lattices.jsonl

  # テキスト辞書 TSV から生成する場合
  ./jasmine-conversion dump-lattice \
    -sys <path/to/mozc_system.tsv> \
    -ext <path/to/clean_selected.tsv> \
    -symbol <path/to/symbol.tsv> -id-def <path/to/id.def> \
    -conn <path/to/connection.bin> \
    -input <path/to/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json> \
    -prefix ajimee \
    -out .tmp/ajimee_lattices.jsonl
  ```

### 3. `evalbench` の実行（正規化なし・micro CER）
```bash
# 素の Mozc + 拡張辞書 (D0)
./jasmine-conversion evalbench -d0-only \
  -name ajimee \
  -conn <path/to/connection.bin> \
  -lattices <path/to/ajimee_lattices.jsonl> \
  -answers <path/to/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json> \
  -answer-prefix ajimee

# Jasmine 実パック (例: 5GB)
./jasmine-conversion evalbench \
  -packed-dir <path/to/5GB> \
  -name ajimee \
  -conn <path/to/connection.bin> \
  -lattices <path/to/ajimee_lattices.jsonl> \
  -answers <path/to/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json> \
  -answer-prefix ajimee

# Anthy corpus.1 (例: 5GB)
./jasmine-conversion evalbench \
  -packed-dir <path/to/5GB> \
  -name anthy_corpus1 \
  -conn <path/to/connection.bin> \
  -lattices <path/to/anthy_corpus1_lattices.jsonl> \
  -answers .tmp/anthy_corpus1_items.jsonl
```

### 4. `zenz` 比較実測（`llama-server`、`Q5_K_M`）
```bash
# 原論文準拠 (分割なし)
python scripts/eval_zenz.py \
  --model <path/to/zenz-v3.2-small-Q5_K_M.gguf> \
  --label "zenz-v3.2-small (Q5_K_M)" \
  --dataset <path/to/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json> \
  --dataset-name ajimee --prefix ajimee \
  --out .tmp/zenz_v32_small_q5_nosplit_ajimee.json

# 参考: splitted_input_for_limited_input_length を使用する場合 (--use-split を付与)
python scripts/eval_zenz.py --use-split ...
```

### 5. Android 実機変換速度ベンチマーク（1 打鍵あたり逐次変換）

Android 実機上の変換速度ベンチマークは、[bench/android/](bench/android/) のハーネスと [scripts/bench_android_speed.py](scripts/bench_android_speed.py) で再現できます。

1. **ハーネスの適用と `benchmarkRelease` ビルド・AOT 固定**（詳細は [bench/android/README.md](bench/android/README.md) を参照）:
   - `bench/android/app/src/benchmarkRelease/` を [Jasmine Android](https://github.com/pakutoma/jasmine-android) の `app/src/` へコピーし、`app/build.gradle` に `benchmarkRelease` ビルドタイプを追加します。
   - USB デバッグ接続した端末へインストールし、ART AOT コンパイルを `speed` で固定します。
   ```bash
   ./gradlew :app:installBenchmarkRelease
   adb shell cmd package compile -m speed -f net.pakutoma.jasmine
   ```

2. **ベンチマークスクリプトの実行**（`AJIMEE-Bench` 200 問・全 5,820 打鍵）:
   ```bash
   python scripts/bench_android_speed.py \
     --ajimee-json <path/to/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json> \
     --pack-dir <path/to/5GB> \
     --llama-pkg-dir <path/to/llama-android-arm64> \
     --zenz-model <path/to/zenz-v3.2-small-Q5_K_M.gguf> \
     --models base,jasmine_5gb,zenz \
     --datasets ajimee \
     --app-warmup 1 \
     --app-runs 3 \
     --zenz-threads 6 \
     --zenz-cpu-mask 0x3F \
     --zenz-runs-ajimee 1
   ```
   - `--zenz-threads 0` を指定すると、対象端末で本計測と同条件（逐次打鍵・`cache_prompt=true`・指定 CPU マスク適用）のまま `1, 2, 4, 6, 8` スレッドを事前スイープして最速設定を自動選定します。
   - `--one-shot` を付けると逐次打鍵ではなく全文一括変換モードで計測します。
   - 結果は `.tmp/speed_android_inc_<model>_<dataset>.json` に保存されます（3 モデル分が揃ったら `python scripts/build_summary.py --speed-only` で `bench/results/summary.json` の速度セクションのみを更新できます）。

---

## データソースと参照仕様

### 本番配布モデル・辞書アセットの構築に使用する外部データ・辞書
- **システム辞書・連接行列・品詞体系**: [google/mozc](https://github.com/google/mozc/commit/183f4c761ca8b20e791ba32e1a73a67361480b7b)（BSD-3-Clause）
- **拡張辞書語彙**: [SudachiDict](https://github.com/WorksApplications/SudachiDict)（Apache-2.0、UniDic 等の上流帰属を含む）、[mecab-ipadic-NEologd](https://github.com/neologd/mecab-ipadic-neologd)（Apache-2.0）
- **統計 N-gram・Word2Vec・辞書コスト較正・学習文**: [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) `jpn_Jpan`（ODC-By 1.0 + Common Crawl Terms of Use）
- **英語辞書アセット（`dict/english_dict/`）**: [English Speller Database (ESDB)](https://wordlist.aspell.net/)（MIT-like License）および [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb)（ODC-By 1.0 + Common Crawl Terms of Use）

※ 本リポジトリには上記の外部データセット・辞書本体は同梱していません。これらから生成した配布モデル（Pack v2 / `model.txt`）や辞書アセットを再配布する場合は、各データソースのライセンスおよび帰属条件に従ってください。

※ 公式ベンチマークで使用する `AJIMEE-Bench`（CC-BY-SA 3.0）および `Anthy corpus.1.txt`（Public Domain）は評価専用であり、本番モデルの学習・統計構築には使用していません。

### 外部仕様・アルゴリズムを参照した独自再実装
以下のファイルは外部ソースコードの直接コピーではなく、公開仕様・データ体系・論文アルゴリズムを参照して独自に実装しています（参照元の詳細は各ファイルヘッダを参照してください）。
- Mozc `id.def` 品詞 ID 体系（`dict/clean_dict/pos_map.py`）
- LightGBM `save_model` / `Tree::NumericalDecision` 推論仕様（`cmd/jasmine-conversion/lgbm.go`）
- tongrams / Elias-Fano・Partitioned Elias-Fano アルゴリズム（`cmd/jasmine-conversion/pack_v2_codecs.go`）
- `AJIMEE-Bench` `utils.py` / Zenzai 原論文（NLP2025 `P1-19`）の評価指標定義（`cmd/jasmine-conversion/evalbench.go`, `scripts/eval_zenz.py`）

---

## スマホの予測補完

入力途中の完全一致変換と辞書補完を同じ候補欄に並べる参照 CLI は `scripts/phone-suggest.ps1`、Android 向け Java API は `runtime/completion/` にあります。[予測補完の学習・評価・再現手順](training/completion/README.md)

既定モデルには RTX A2000 で学習した軽量ステートレス GBDT（`D0` / `f18-t200-ew5`、18特徴・200木・206 KB、0.10% 厳格保護設定）を採用しました。予約済み FineWeb 1,000文の語・複合名詞（15,211確定）では、完全一致の Top-3 押し出し率を **0.060%（9/14,935件）** に抑えつつ、100確定あたり基本ルール `B` より **17.79 操作**、統計特徴入り線形ルール `B+` より **1.73 操作** 削減しました。Android 実機（SCG31）での純推論 `redraw` p95 は **0.051 ms**、統計パック検索込み `strip` p95 は **0.409 ms** です。[評価結果](training/completion/RESULTS.md)

## ライセンス

本リポジトリのソースコードは [Apache License 2.0](LICENSE) の下で提供されます（著作権表示は [NOTICE](NOTICE) を参照）。
