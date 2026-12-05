# `dict/mozc_dict` — JasmineMozc 拡張辞書テキスト生成ツール

`dict/clean_dict` の出力（SudachiDict / NEologd）を JasmineMozc（`pakutoma/jasmine-mozc`）の `src/data/dictionary_oss/dictionary_jasmine_{sudachi,neologd}.txt` 形式へ変換する Go 製 CLI です。
旧 `jasmine-mozc/tools/jasmine/import_clean_dict.py` を置き換えます。

## 仕様

- 入力:
  - 5 列 TSV（`-sudachi-tsv` と `-neologd-tsv` の両方を指定必須）: `yomi \t surface \t lid \t rid \t cost`
  - または 6 列以上の `clean_selected.tsv`（`-clean-selected`、標準 10 列のうち先頭 6 列を使用）: `src \t yomi \t surface \t lid \t rid \t cost \t ...`（`sudachi*`・`neologd` 以外の `src` 行は警告を出力してスキップ）
- 出力（UTF-8 / LF）:
  - `dictionary_jasmine_sudachi.txt` / `dictionary_jasmine_neologd.txt`（Mozc 5 列形式: `yomi \t lid \t rid \t cost \t surface`）
  - 一時ファイルへ書き出し、全ファイルの変換に成功したあとで差し替えるため、変換失敗時に既存ファイルが削除・破損することはありません
- 検証・重複排除:
  1. `-src-id-def` 指定時は入力側 `id.def` とターゲット Mozc `id.def` の一致確認および品詞文字列ベースの自動リマップを実施（省略時は入力 ID がターゲット Mozc `id.def` 基準である前提で、ファイル間の比較・リマップは行わず ID の存在検証のみ実施）
  2. コスト範囲 `[0, 32767]`・空読み/空表記・行内 CR の検証
  3. 既存 Mozc ベース辞書（`dictionary[0-9][0-9].txt` のみ対象、`dictionary_jasmine_*.txt` は除外）および Sudachi → NEologd 間での `(yomi, lid, rid, surface)` 重複排除

## 使い方

### 5 列 TSV から生成する場合

```bash
go run ./dict/mozc_dict \
  -mozc-dict-dir /path/to/jasmine-mozc/src/data/dictionary_oss \
  -sudachi-tsv /path/to/clean_sudachi.tsv \
  -neologd-tsv /path/to/clean_neologd.tsv
```

入力側の品詞 ID が別バージョンの `id.def` に基づいている場合は `-src-id-def /path/to/src/id.def` を指定してください。

### `clean_selected.tsv` から直接生成する場合

```bash
go run ./dict/mozc_dict \
  -mozc-dict-dir /path/to/jasmine-mozc/src/data/dictionary_oss \
  -clean-selected /path/to/clean_selected.tsv
```

別ディレクトリへ試作出力したい場合は `-out-dir /path/to/out` を指定できます。
