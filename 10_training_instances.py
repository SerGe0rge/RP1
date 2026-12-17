#!/usr/bin/env python3
"""Write the 1 Mb chunks as padded training instances, one Parquet file each.

Input: --chunks-dir (09 output: chunks.parquet, chunks.tsv, windows_<W>.tsv, with W = --width).
Output: --out directory with one <chrom>_window<k>.parquet per chunk (--size rows, atac and junction channels as
float32 log1p, plus padding and loss_mask) and index.tsv, written last. Config section: training_instances (size).
"""

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

CHANNELS = ["donor_plus", "acceptor_plus", "donor_minus", "acceptor_minus"]
FILL = {"base": "N", "atac": 0, "blacklist": False} | dict.fromkeys(CHANNELS, 0) # values for padding rows, used when a chunk is shorter than 1 Mb
LOG1P = ["atac", *CHANNELS]
OPTS = {
    "compression": "zstd",
    "use_dictionary": ["chrom", "base"],
    "column_encoding": {"pos": "DELTA_BINARY_PACKED"},
}

def check(ok: bool, text: str, show: bool = True) -> None:
    if not ok:
        sys.exit(f"FAIL {text}")
    if show:
        print(f"PASS {text}", flush = True)

# Pad a short chunk up to the full size. Every chromosome ends in a short chunk, because chunks do not cross chromosomes.
def pad_columns(real: pa.Table, chrom: str, size: int) -> dict[str, pa.Array]:
    pad, cols = size - real.num_rows, {}
    for name in real.column_names:
        col = real.column(name).combine_chunks()
        if name == "pos":
            filler = pa.array(np.arange(1, pad + 1, dtype=np.int32) + col[-1].as_py(), col.type)
        else:
            filler = pa.repeat(pa.scalar((FILL | {"chrom": chrom})[name], col.type), pad)
        cols[name] = pa.concat_arrays([col, filler])
    return cols

def total(table: pa.Table, columns: list[str], log: bool = False) -> int:
    if not log:
        return sum(pc.sum(table[c]).as_py() for c in columns)
    return sum(int(np.rint(np.expm1(table[c].to_numpy().astype(np.float64))).sum()) for c in columns)

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--chunks-dir", type=Path, required=True, help="09 output directory")
    ap.add_argument("--out", type=Path, required=True, help="output directory (created)")
    ap.add_argument("--width", type=int, default=2000, help="chunks.width: reads windows_<W>.tsv from --chunks-dir")
    ap.add_argument("--chrom", action="append")
    ap.add_argument("--size", type=int, default=1_000_000)
    return ap.parse_args()

# Write the training instances one chunk at a time, check each one by reading it back, and write index.tsv last.
def main() -> None:
    t0, args = time.perf_counter(), parse_args()
    print(
        f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, pyarrow {pa.__version__}"
    )
    chunks = pd.read_csv(args.chunks_dir / "chunks.tsv", sep="\t")
    windows = pd.read_csv(args.chunks_dir / f"windows_{args.width}.tsv", sep="\t")
    # Number the windows before --chrom filters, so a chromosome tested alone keeps the same window numbers.
    chunks["k"] = chunks.groupby("chrom").cumcount() + 1

    width = int(windows["end"].iat[0] - windows["start"].iat[0] + 1)
    tiles = {rg: g["offset"].to_numpy() for rg, g in windows.groupby("row_group")}
    todo = chunks if not args.chrom else chunks[chunks["chrom"].isin(args.chrom)]
    pf, index, mask_bases, padded, nbytes = pq.ParquetFile(args.chunks_dir / "chunks.parquet"), [], 0, 0, 0
    args.out.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(todo.itertuples(), 1):
        name, n = f"{c.chrom}_window{c.k}.parquet", c.end - c.start + 1
        real, offsets = pf.read_row_group(c.row_group), tiles.get(c.row_group, np.empty(0, dtype=int))
        assert real.num_rows == n <= args.size, f"{name}: row group {c.row_group} has {real.num_rows} rows, not {n}"
        mask = np.zeros(args.size, dtype=bool)
        for o in offsets:
            mask[o : o + width] = True
        cols = pad_columns(real, c.chrom, args.size) | {"padding": pa.array(np.arange(args.size) >= n)}
        for k in LOG1P:  # padded zeros stay 0 after log1p
            # float32 SIMD log1p can differ by 1 ulp between platforms; float64 rounded once is stable in practice
            cols[k] = pa.array(np.log1p(cols[k].to_numpy().astype(np.float64)).astype(np.float32))
        tmp = args.out / f"{name}.tmp"
        pq.write_table(pa.table(cols | {"loss_mask": pa.array(mask)}), tmp, row_group_size=args.size, **OPTS)

        # Read the file back and check it before moving it into place.
        back = pq.ParquetFile(tmp)
        out = back.read()
        mask, is_n = out["loss_mask"].to_numpy(), pc.equal(out["base"], "N").to_numpy()
        counts = (back.metadata.num_row_groups, out.num_rows, pc.sum(out["padding"]).as_py(), int(mask.sum()))
        check(counts == (1, args.size, args.size - n, width * len(offsets)), f"{name}: rows or counts {counts}", False)
        sums = (total(out, ["atac"], log=True), total(out, CHANNELS, log=True))
        check(sums == (total(real, ["atac"]), total(real, CHANNELS)), f"{name}: atac or target sum {sums}", False)
        on_bad = int((mask & (is_n | out["blacklist"].to_numpy())).sum())
        check(on_bad == 0, f"{name}: {on_bad} loss_mask bases are N or blacklisted (misaligned tile?)", False)
        tmp.replace(args.out / name)
        index.append((name, c.chrom, c.start, c.end, len(offsets), n, len(offsets) > 0))
        mask_bases, padded = mask_bases + int(mask.sum()), padded + args.size - n
        nbytes += (args.out / name).stat().st_size
        if i % 250 == 0:
            print(f"{i} of {len(todo)} files", flush=True)

    print(f"PASS b1 {len(index)} files: 1 row group of {args.size} rows, padding = size - real, mask = {width} x tiles")
    print(f"PASS b2 {len(index)} files: atac and target sums (expm1 of the log1p values) equal the source row group")
    print(f"PASS b3 {len(index)} files: no loss_mask base is N or blacklisted")
    table = pd.DataFrame(index, columns=["file", "chrom", "start", "end", "tiles", "real_bases", "kept"])
    table.to_csv(args.out / "index.tsv.tmp", sep="\t", index=False)
    (args.out / "index.tsv.tmp").replace(args.out / "index.tsv")
    print(
        f"DONE {len(table)} files, kept {int(table['kept'].sum())}, loss_mask bases {mask_bases}, "
        f"padded bases {padded}, elapsed {time.perf_counter() - t0:.0f} s, {nbytes} bytes in {args.out}"
    )


if __name__ == "__main__":
    main()
