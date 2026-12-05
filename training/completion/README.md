# スマホ予測補完リランカー（学習・評価・参照実行）

入力途中の「完全一致変換（既存変換器の N-best 上位 4 件）」と「予測補完（システム辞書の読み前方一致 1〜3 文字・上位 16 件）」を同一の候補欄に並べるリランカーの実装・学習・評価ツールです。**本リポジトリと外部データ（配布統計パック・辞書アセット・連接行列・学習/評価コーパス）のみで学習・評価・単発クエリ推論まで完結**できます。

- **Go CLI（`cmd/jasmine-conversion`）**
  - `completion-replay`: 1打鍵ごとの観測ラティス・辞書前方一致補完・固有名詞プローブの生成
  - `completion-candidates`: Pack v2 統計パックと基礎変換器モデルを用いた N-best 候補プール生成・統計特徴抽出・履歴付与・リリース設定による順位付け
  - `completion-suggest`: 単発クエリの予測補完推論（`selection.json` の SHA-256 検証付き）
  - `score-completions`: 外部テスト（AJIMEE / Anthy / Mozc 回帰・姓）の採点
- **Java ランタイム（`runtime/completion/`）**: Android アプリ組み込み向けの参照 Java API（`CompletionRanking`, `CompletionRelease`, `PhoneSuggestions`）および採用モデル（`runtime/completion/release/selection.json`）
- **学習・評価ツール（`training/completion/`）**: 文書単位 OOF 交差フィッティング、線形ルール `B+` 最適化、LambdaRank 探索・学習、比較バンドル・配布設定生成（`policy_bundle.py`）、対応付きブートストラップ評価、任意の Windows / Android 実機レイテンシ計測

---

## 参照実行（単発クエリ）

外部データのパスを指定して `scripts/phone-suggest.ps1` を呼び出します（既定では Go CLI を使用するため、Android アプリリポジトリや JDK / Gradle キャッシュは不要です）。

```powershell
$assetsDir = $env:JASMINE_ASSETS_DIR      # 辞書アセットディレクトリ（pos_table.dat, id.def, system/ 等）
$packDir   = $env:JASMINE_PACK_DIR        # 配布用 5GB 統計パックのディレクトリ（model.txt を含む）
$connBin   = $env:JASMINE_CONNECTION_BIN  # connection.bin（隣接に connection.json が必要）

pwsh -NoProfile -File scripts/phone-suggest.ps1 `
    -Reading "とうきょう" `
    -Left "明日は" `
    -Assets $assetsDir `
    -Pack $packDir `
    -Connection $connBin
```

既定では `runtime/completion/release/selection.json` を読み込み、SHA-256 検証付きでモデルを開きます。Android アプリ側の Kotlin 変換器で参照実行・パリティ照合したい場合は `-Runtime java -JasmineRoot <path> -ConverterJar <jar>` を指定できます。

---

## テストの実行

```powershell
# Go 単体テスト
go test ./...

# Python 単体テスト（LightGBM 環境）
uv -q run --isolated --python 3.10 --with lightgbm==4.6.0 `
    python -m unittest discover -s training/completion -p "test_*.py" -v
```

---

## 学習・評価パイプラインの再現手順

以下は本リポジトリと外部データのみで完結する再現手順です。環境に合わせてパスと作業ディレクトリ `$WORK_DIR` を設定し、リポジトリルートから PowerShell 7 で実行します。CPU 環境で実行する場合は学習コマンドに `--device cpu` を付けてください（既定は `--device gpu`）。

```powershell
$WORK_DIR = $env:COMPLETION_WORK_DIR
$ASSETS   = $env:JASMINE_ASSETS_DIR        # 辞書アセットディレクトリ
$PACK     = $env:JASMINE_PACK_DIR          # 配布用 5GB 統計パック（model.txt を含む）
$CONN     = $env:JASMINE_CONNECTION_BIN    # connection.bin（隣接に connection.json）
$EXCLUDE  = $env:FW2_EXCLUDE_KEYS          # 統計パック除外キー一覧
$RAW_SRC  = $env:NATREG_RAW_JSONL          # id/raw の学習元 JSONL
$READINGS = @(Get-ChildItem -Path $env:NATREG_READINGS_GLOB | Sort-Object Name | Select-Object -ExpandProperty FullName)
$EXE      = Join-Path $WORK_DIR "jasmine-conversion.exe"
$PY       = @('-q', 'run', '--isolated', '--python', '3.10', '--with', 'lightgbm==4.6.0', 'python')
$TOOL     = './training/completion'

New-Item -ItemType Directory -Force $WORK_DIR | Out-Null
go build -trimpath -o $EXE ./cmd/jasmine-conversion
```

### 1. 文書単位の分割と 3-fold OOF 基礎変換器の学習・候補プール生成

```powershell
# 学習・開発ソースの文書単位分割
foreach ($split in 'train', 'dev') {
    & uv @PY "$TOOL/prepare.py" --raw $RAW_SRC --readings $READINGS --require-all-ids `
        --stats-exclusions $EXCLUDE --partition $split --out "$WORK_DIR/$split.jsonl"
}

# 3-fold OOF 分割計画（学習 15,000文 / 開発 2,400文）
& uv @PY "$TOOL/crossfit_base.py" plan --train "$WORK_DIR/train.jsonl" --dev "$WORK_DIR/dev.jsonl" `
    --train-sentences 15000 --dev-sentences 2400 --folds 3 --out "$WORK_DIR/partition"

# OOF 基礎変換器用のサンプル生成・Pack v2 統計特徴抽出・3-fold 学習
& $EXE dump-samples -src "$WORK_DIR/train.jsonl" -set oof -conn $CONN -assets $ASSETS `
    -region-mix M1 -natural-regions 5 -out-dir "$WORK_DIR/oof-samples"
& $EXE features -packed-dir $PACK -conn $CONN -samples "$WORK_DIR/oof-samples" `
    -out "$WORK_DIR/oof-features" oof
& uv @PY "$TOOL/crossfit_base.py" fit --source "$WORK_DIR/train.jsonl" --dev "$WORK_DIR/dev.jsonl" `
    --template "$PACK/model.txt" --features "$WORK_DIR/oof-features" `
    --regions "$WORK_DIR/oof-samples/oof_regions.jsonl" --folds 3 --out "$WORK_DIR/oof-models"

# 各分割のラティス・辞書補完生成と OOF 候補プール生成（語・複数語 + 固有名詞プローブ）
foreach ($shard in 'train-fold0', 'train-fold1', 'train-fold2', 'dev') {
    & $EXE completion-replay -src "$WORK_DIR/partition/$shard.jsonl" -conn $CONN `
        -assets $ASSETS -out "$WORK_DIR/partition/$shard-lattice.jsonl"
    & uv @PY "$TOOL/crossfit_base.py" replay --shard $shard --partition "$WORK_DIR/partition" `
        --models "$WORK_DIR/oof-models" --binary $EXE --pack $PACK --connection $CONN

    & $EXE completion-replay -src "$WORK_DIR/partition/$shard.jsonl" -conn $CONN `
        -assets $ASSETS -name-probes -out "$WORK_DIR/partition/$shard-names-lattice.jsonl"
    & uv @PY "$TOOL/crossfit_base.py" replay --shard $shard --name-probes --partition "$WORK_DIR/partition" `
        --models "$WORK_DIR/oof-models" --binary $EXE --pack $PACK --connection $CONN
}
```

### 2. 線形ルール `B+` 最適化・GBDT 探索・3-seed 全量学習・バンドル生成

```powershell
$DEV   = "$WORK_DIR/partition/dev-pool.jsonl"
$NAMES = "$WORK_DIR/partition/dev-names-pool.jsonl"
$POOLS = @(
    "$WORK_DIR/partition/train-fold0-pool.jsonl",
    "$WORK_DIR/partition/train-fold1-pool.jsonl",
    "$WORK_DIR/partition/train-fold2-pool.jsonl",
    "$WORK_DIR/partition/train-fold0-names-pool.jsonl",
    "$WORK_DIR/partition/train-fold1-names-pool.jsonl",
    "$WORK_DIR/partition/train-fold2-names-pool.jsonl"
)

# 統計特徴入り線形ルール B+ を dev で最適化
& uv @PY "$TOOL/linear_rule.py" --dev $DEV --out "$WORK_DIR/linear"

# 学習行列の構築（語・複数語・固有名詞）
& uv @PY "$TOOL/search_matrix.py" --input $POOLS `
    --rule "$WORK_DIR/linear/anchor.json" --out "$WORK_DIR/matrix"

# 段階探索（features -> targets -> tune -> refine -> state 3-seed 確認）
& uv @PY "$TOOL/search_round.py" --phase features --matrix "$WORK_DIR/matrix" `
    --dev $DEV --names $NAMES --linear "$WORK_DIR/linear/selection.json" --out "$WORK_DIR/round-features"
& uv @PY "$TOOL/choose_trial.py" --round "$WORK_DIR/round-features" --cap 0.001 `
    --linear "$WORK_DIR/linear/selection.json" --out "$WORK_DIR/choice-features.json" --spec-out "$WORK_DIR/parent-features.json"

foreach ($step in @(
    @{phase='targets'; parent='parent-features.json'},
    @{phase='tune';    parent='parent-targets.json'},
    @{phase='refine';  parent='parent-tune.json'}
)) {
    & uv @PY "$TOOL/search_round.py" --phase $step.phase --matrix "$WORK_DIR/matrix" `
        --dev $DEV --names $NAMES --linear "$WORK_DIR/linear/selection.json" `
        --parent "$WORK_DIR/$($step.parent)" --out "$WORK_DIR/round-$($step.phase)"
    & uv @PY "$TOOL/choose_trial.py" --round "$WORK_DIR/round-$($step.phase)" --cap 0.001 `
        --linear "$WORK_DIR/linear/selection.json" --out "$WORK_DIR/choice-$($step.phase).json" `
        --spec-out "$WORK_DIR/parent-$($step.phase).json"
}

& uv @PY "$TOOL/search_round.py" --phase state --matrix "$WORK_DIR/matrix" `
    --dev $DEV --names $NAMES --linear "$WORK_DIR/linear/selection.json" `
    --parent "$WORK_DIR/parent-refine.json" --seeds 17 37 73 --only stateless --out "$WORK_DIR/round-state"
& uv @PY "$TOOL/choose_trial.py" --round "$WORK_DIR/round-state" --cap 0.001 `
    --seeds 17 37 73 --only stateless --linear "$WORK_DIR/linear/selection.json" --out "$WORK_DIR/choice-final.json"

# 選定構成を 3 seed 全学習行で本学習し、比較バンドル・配布設定を生成
New-Item -ItemType Directory -Force "$WORK_DIR/full-models" | Out-Null
$choice = Get-Content -Raw "$WORK_DIR/choice-final.json" | ConvertFrom-Json
for ($i = 0; $i -lt $choice.seeds.Count; $i++) {
    $seed = $choice.seeds[$i]
    $trialDir = $choice.selected.models[$i]
    $fitInfo = Get-Content -Raw (Join-Path $trialDir 'fit/fit.json') | ConvertFrom-Json
    $spec = $fitInfo.spec
    $spec.trees = $fitInfo.trees
    $specPath = "$WORK_DIR/full-spec-$seed.json"
    $spec | ConvertTo-Json -Depth 10 | Set-Content -Encoding utf8NoBOM $specPath
    & uv @PY "$TOOL/train_trial.py" --matrix "$WORK_DIR/matrix" --spec $specPath `
        --out "$WORK_DIR/full-models/new.$seed" --full
}

& uv @PY "$TOOL/policy_bundle.py" --linear "$WORK_DIR/linear/selection.json" --cap 0.001 `
    --choice new "$WORK_DIR/choice-final.json" --full-models "$WORK_DIR/full-models" `
    --out "$WORK_DIR/bundle" --timing-out "$WORK_DIR/timing-bundle" `
    --export-release "$WORK_DIR/release" --deploy-policy new.17 --variant f18-t200-ew5
```

### 3. 予約済み評価・外部評価

```powershell
# 予約済み評価ソースからラティス・候補プール（および履歴付きプール）を生成
New-Item -ItemType Directory -Force "$WORK_DIR/primary", "$WORK_DIR/eval" | Out-Null
& $EXE completion-replay -src "$WORK_DIR/eval.jsonl" -conn $CONN `
    -assets $ASSETS -out "$WORK_DIR/primary/lattice.jsonl"
& $EXE completion-candidates -packed-dir $PACK -conn $CONN `
    -in "$WORK_DIR/primary/lattice.jsonl" -out "$WORK_DIR/primary/pool.jsonl"
& $EXE completion-candidates -packed-dir $PACK -history `
    -in "$WORK_DIR/primary/pool.jsonl" -out "$WORK_DIR/primary/history.jsonl"

# 同一バンドル（comparison.json）で複数方式を対応付き評価
& uv @PY "$TOOL/compare_policies.py" --manifest "$WORK_DIR/bundle/comparison.json" `
    --input "$WORK_DIR/primary/pool.jsonl" --sensitivity --out "$WORK_DIR/eval/word.json"
& uv @PY "$TOOL/compare_policies.py" --manifest "$WORK_DIR/bundle/comparison.json" `
    --input "$WORK_DIR/primary/pool.jsonl" --cohort multi --out "$WORK_DIR/eval/multi.json"

# 外部ベンチマーク採点（AJIMEE / Anthy / Mozc 回帰・姓）
& uv @PY "$TOOL/score_search_external.py" --pool "$WORK_DIR/external/pool.jsonl" `
    --bundle "$WORK_DIR/bundle" --binary $EXE --assertions "$WORK_DIR/external/assertions.json" `
    --out "$WORK_DIR/eval/external"
```

---

## 任意: Windows JVM / Android 実機レイテンシ・パリティ計測

Android アプリ側の Kotlin 変換器 JAR（`$JAR`）と Gradle キャッシュ / Android SDK がある環境では、`runtime/completion/*.java` のレイテンシおよび Python 学習側との完全一致を計測・検証できます。

```powershell
# Windows JVM レイテンシ・パリティ計測
& "$TOOL/windows-benchmark.ps1" -ConverterJar $JAR -Frozen "$WORK_DIR/timing-bundle" `
    -Pack $PACK -Pool "$WORK_DIR/latency-pool.jsonl" -Lattices "$WORK_DIR/latency-lattice.jsonl" `
    -Connection $CONN -Out "$WORK_DIR/timing-windows" -Passes 5

# Android 実機（adb 接続端末）での ART レイテンシ・パリティ計測
& "$TOOL/android-benchmark.ps1" -ConverterJar $JAR -Frozen "$WORK_DIR/timing-bundle" `
    -Pool "$WORK_DIR/latency-pool.jsonl" -Lattices "$WORK_DIR/latency-lattice.jsonl" `
    -Connection $CONN -Serial $env:ANDROID_SERIAL -PhonePack $env:ANDROID_PACK_DIR `
    -Work "$WORK_DIR/timing-android" -Passes 5

# Python 学習側と実機/Windows 出力の全打鍵表示順一致を検証
& uv @PY "$TOOL/verify_phone.py" --pool "$WORK_DIR/latency-pool.jsonl" `
    --config "$WORK_DIR/timing-bundle" --native "$WORK_DIR/timing-android/parity-android.jsonl"
```
