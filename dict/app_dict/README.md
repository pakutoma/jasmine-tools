# `dict/app_dict` — Jasmine Android 辞書アセット生成ツール (Go)

Jasmine Android アプリ（`pakutoma/jasmine`）が読み込む LOUDS 辞書バイナリ（`yomi` / `tango` / `token`）を、JVM / JUnit テストに依存せず Go 単体で生成・往復検証する CLI ツールです。

従来のアプリ側 JUnit ビルドテスト（`SymbolDictionaryBuildTest` / `CleanDictToolTest.buildAppDictionaries`）を置き換えます。

## 使い方

### 1. 格子用記号辞書（`assets/symbol_lattice/{yomi,tango,token}_symbol.dat`）の生成

```bash
go run ./dict/app_dict symbol \
  -tsv ../jasmine/tools/dictionary/symbol.tsv \
  -id-def ../jasmine/app/src/main/assets/id.def \
  -pos-table ../jasmine/app/src/main/assets/pos_table.dat \
  -out-dir ../jasmine/app/src/main/assets/symbol_lattice
```

### 2. 拡張辞書（`assets/{sudachi,neologd}/{yomi,tango,token}_*.dat.zip`）の生成

`dict/clean_dict/phase3_cost.py` が出力した `clean_selected.tsv`（10 列）から `-src-filter` で直接生成できます（5 列の個別 TSV にも対応）。

```bash
# SudachiDict
go run ./dict/app_dict extension \
  -tsv /path/to/clean_selected.tsv \
  -src-filter sudachi \
  -suffix sudachi \
  -pos-table ../jasmine/app/src/main/assets/pos_table.dat \
  -out-dir ../jasmine/app/src/main/assets/sudachi

# NEologd
go run ./dict/app_dict extension \
  -tsv /path/to/clean_selected.tsv \
  -src-filter neologd \
  -suffix neologd \
  -pos-table ../jasmine/app/src/main/assets/pos_table.dat \
  -out-dir ../jasmine/app/src/main/assets/neologd
```

出力直後に生成ファイル（Java Object Serialization ストリーム）をデコードし、全読み・全エントリの完全一致を自動で検証します。
