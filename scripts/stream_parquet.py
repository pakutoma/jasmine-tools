#!/usr/bin/env python3
"""FineWeb-2 Parquet ファイルの `text` 列をバイナリフレーム形式で標準出力へストリーミングする。

Go 実装 (`cmd/jasmine-conversion/fw2_pipeline.go`, `fw2_rev.go`,
`dict/clean_dict/ac_count.go`, `dict/clean_dict/cmd_rev/viterbi_recal.go`) から
子プロセスとして呼び出される。

バイナリプロトコル (リトルエンディアン):
  各バッチ:
    - ヘッダ (13 バイト): struct.pack("<IBQ", cnt, elem_sz, data_len)
        cnt     (uint32): バッチ内の文書数 (0xFFFFFFFF は EOF 終端マーカー)
        elem_sz (uint8) : オフセット配列の要素バイト幅 (4 = int32, 8 = int64)
        data_len(uint64): UTF-8 テキスト連結バッファのバイト長
    - オフセット配列 ((cnt + 1) * elem_sz バイト):
        base = off[0], k 番目の文書は data[off[k] - base : off[k+1] - base]
    - テキスト連結バッファ (data_len バイト)
  終端:
    - struct.pack("<IBQ", 0xFFFFFFFF, 0, 0) (13 バイト)

使い方:
  python scripts/stream_parquet.py <parquet_path> [batch_size]
"""

from __future__ import annotations

import struct
import sys

import pyarrow as pa
import pyarrow.parquet as pq


def stream_parquet(parquet_path: str, batch_size: int = 8192) -> None:
    out = sys.stdout.buffer
    pf = pq.ParquetFile(parquet_path)

    for batch in pf.iter_batches(batch_size=batch_size, columns=["text"]):
        arr = batch.column(0)
        if len(arr) == 0:
            continue

        # null を空文字へ置換し、string / large_string 以外は large_string へ揃える
        if arr.null_count > 0:
            arr = arr.fill_null("")
        if not (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type)):
            arr = arr.cast(pa.large_string())

        elem_sz = 4 if pa.types.is_string(arr.type) else 8
        fmt = "<i" if elem_sz == 4 else "<q"

        bufs = arr.buffers()
        off_buf = bufs[1]
        data_buf = bufs[2]
        n = len(arr)
        arr_off = arr.offset

        off_start = arr_off * elem_sz
        off_end = (arr_off + n + 1) * elem_sz
        off_view = memoryview(off_buf)[off_start:off_end]

        base_off = struct.unpack_from(fmt, off_view, 0)[0]
        last_off = struct.unpack_from(fmt, off_view, n * elem_sz)[0]
        data_len = last_off - base_off

        out.write(struct.pack("<IBQ", n, elem_sz, data_len))
        out.write(off_view)
        if data_len > 0 and data_buf is not None:
            out.write(memoryview(data_buf)[base_off:last_off])

    out.write(struct.pack("<IBQ", 0xFFFFFFFF, 0, 0))
    out.flush()


def main() -> None:
    if len(sys.argv) < 2:
        sys.stderr.write("usage: stream_parquet.py <parquet_path> [batch_size]\n")
        sys.exit(2)
    parquet_path = sys.argv[1]
    batch_size = int(sys.argv[2]) if len(sys.argv) >= 3 else 8192
    stream_parquet(parquet_path, batch_size)


if __name__ == "__main__":
    main()
