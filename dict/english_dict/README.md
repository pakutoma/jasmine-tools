# English Dictionary Builder (ESDB + FineWeb)

Jasmine 同梱の英語辞書アセット（`reading.dat.zip`, `word.dat`, `token.dat.zip`）を生成する Go 製ビルダーです。

## データソースとライセンス

- **語彙**: [English Speller Database (ESDB)](https://wordlist.aspell.net/)（`en_US-large.txt`、`rel-2026.02.25`、MIT-like License）
- **タブー語除外**: ESDB Hunspell 配布物（`en_US-large.dic` / `en_US-large.aff`）の `NOSUGGEST`（`!`）フラグ付き見出し語および接辞展開形をビルド時に除外
- **頻度情報**: [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb)（`sample/10BT/000_00000.parquet`、Open Data Commons Attribution License v1.0 / ODC-By）

## 使い方

`jasmine-conversion` リポジトリのルートから実行します（`pyarrow` が入った Python 環境が必要）。

```bash
go run ./dict/english_dict \
  -wordlist .tmp/english_dict/en_US-large.txt \
  -hunspell-dic .tmp/english_dict/hunspell_en_US_large/en_US-large.dic \
  -hunspell-aff .tmp/english_dict/hunspell_en_US_large/en_US-large.aff \
  -parquet .tmp/english_dict/fineweb_000_00000.parquet \
  -out-tsv .tmp/english_dict/english_freq_audit.tsv \
  -out-dir ../jasmine/app/src/main/assets/english
```

## 特徴

- `scripts/stream_parquet.py` 経由で Parquet の `text` 列をバイナリフレーム受信し、全 CPU コア並列・ワーカーローカル配列でロックフリー集計します。
- 文頭以外（non-sentence-initial）の exact 大文字小文字出現数を基準に代表表記（`I` vs `i`, `Google` vs `google`, `apple` vs `Apple` など）を選定します。
- 1〜2 文字語は基本語・短縮形（`I'm`, `I'd`）・定番略語・主要単位のみをホワイトリストで残し、1 文字ノイズ（`a`/`I` 以外）や序数断片（`th`, `rd`, `nd`）、州コード・元素記号・マイナー略語を除外します。
- 対数スケールでコスト（`700..7600`、未出現語は `7800`）を算出し、最小サブツリーコスト順に並べた LOUDS Trie と TokenArray を Java `ObjectOutputStream` 互換形式で直接出力します。
