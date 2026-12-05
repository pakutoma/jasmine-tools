# Android 実機変換速度ベンチマークハーネス

[Jasmine Android](https://github.com/pakutoma/jasmine-android) のリリース向けソースツリーにはベンチマーク専用 Activity を同梱していないため、実機計測用の `benchmarkRelease` ソースセットをこのディレクトリに保管しています。

## 含まれるファイル

- `app/src/benchmarkRelease/AndroidManifest.xml`（`android.permission.DUMP` で ADB shell からの起動に制限）
- `app/src/benchmarkRelease/java/net/pakutoma/jasmine/SpeedBenchmarkActivity.kt`（入出力パスをアプリ専用ベンチディレクトリ配下に制限・デフォルトでユーザー辞書無効）

## 1. Jasmine Android への適用とビルド

1. `jasmine-android` リポジトリのルートへ `app/src/benchmarkRelease/` をコピーします。
   ```bash
   cp -r bench/android/app/src/benchmarkRelease /path/to/jasmine-android/app/src/
   ```

2. `/path/to/jasmine-android/app/build.gradle` の `android { buildTypes { ... } }` に、本番リリース同等の R8 / ART 最適化を有効にしつつデバッグ署名でローカルインストールできる `benchmarkRelease` ビルドタイプを追加します。
   ```groovy
   benchmarkRelease {
       initWith release
       debuggable false
       minifyEnabled true
       shrinkResources false
       signingConfig signingConfigs.debug
       matchingFallbacks = ['release']
   }
   ```

3. USB デバッグ接続した Android 実機へインストールし、ART AOT コンパイルを `speed` モードで固定します。
   ```bash
   cd /path/to/jasmine-android
   ./gradlew :app:installBenchmarkRelease
   adb shell cmd package compile -m speed -f net.pakutoma.jasmine
   ```
   ※ 新規インストール直後はアプリ固有の外部ストレージディレクトリ（`getExternalFilesDir()`）が未作成のため、`scripts/bench_android_speed.py` はファイル転送前に自動で `SpeedBenchmarkActivity` を引数なし起動して初期化します。

## 2. 計測の実行

本リポジトリの [`scripts/bench_android_speed.py`](../../scripts/bench_android_speed.py) で、以下 3 対象を同一端末・CPU 統一（逐次打鍵）で計測します。

- `base`: 素の Mozc + 拡張辞書（`KanaKanjiEngine.getDraftCandidatesLatticeOnly(..., n = 1)`）
- `jasmine_5gb`: Jasmine 変換 標準版 (`5GB`)（`KanaKanjiEngine.getDraftLatticeWords` + `JasmineConversionDraftConverter.convert`）
- `zenz`: `zenz-v3.2-small` (`Q5_K_M`)（Android ARM64 版 `llama-server`、`-ngl 0`、`cache_prompt=true`、内部タイマー `prompt_ms + predicted_ms`）

### 実行例（`AJIMEE-Bench` 200 問・計 5,820 打鍵の逐次変換）

```bash
python scripts/bench_android_speed.py \
  --ajimee-json /path/to/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json \
  --pack-dir /path/to/jasmine-conversion/5GB \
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

### 計測仕様・オプション補足

- **実 IME との差分**:
  - 本ハーネスは IME UI・入力イベント処理を含まない**変換エンジン直接呼び出し**の処理時間を計測します。
  - 端末の既存ユーザー辞書の影響を排除するため、デフォルトでは `userDictionaryRepository = null`（空のユーザー辞書条件）で計測します。
  - 現行の `JasmineConversionRuntime` には 100 文字の入力長上限がありますが、本ハーネスは `JasmineConversionDraftConverter.convert` を直接呼び出すため、`AJIMEE-Bench` 最長問題（`ajimee-1236`, 117 文字）の末尾 17 打鍵も含めて全 5,820 打鍵を統一計測します。
- **`--zenz-threads 0`**: 対象端末で `threads=[1, 2, 4, 6, 8]` を本計測と同じ条件（逐次打鍵・`cache_prompt=true`・指定 `--zenz-cpu-mask` 適用、先頭 10 問）で事前スイープし、最速スレッド数を自動選定します（Galaxy S25 / Snapdragon 8 Elite では Performance クラスタ 6 コア固定 `-t 6 --cpu-mask 0x3F` が最速）。
- **`--phase-profile`**: `JasmineConversionPhaseProfiler` によるフェーズ別所要時間と候補単位キャッシュ（`L1` / `L2` / `Full`）ヒット率を同時出力します（公式速度計測ではプロファイラ無効で計測します）。
- **`--one-shot`**: 逐次打鍵ではなく全文一括変換モードで計測します。
- **`--adb-serial`**: 複数端末が接続されている場合に対象シリアルを指定します（環境変数 `ANDROID_SERIAL` も可）。
