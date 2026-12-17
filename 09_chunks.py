#!/usr/bin/env python3
"""Merge the outputs of the earlier steps into 1 Mb chunks, one Parquet row group each, with per-base training columns.

Columns (raw counts, 1-based pos): chrom, pos, base, atac, donor_plus, acceptor_plus, donor_minus, acceptor_minus,
blacklist. It also writes chunks.tsv and windows_<W>.tsv (the step 07 windows that pass the depth cut-offs).

Input: --fasta (+ .fai), --sizes, --atac (06 output, per-base ATAC track, tabix -s1 -b2 -e2), --junctions (05 output
junctions.tsv), --blacklist (BED), --windows (07 output windows_<W>.tsv.gz).
Output: --out directory with chunks.parquet, chunks.tsv and windows_<W>.tsv; read by 10_training_instances.py.
Everything is first written as .tmp files and renamed only if checks b, c and d pass. Config section: chunks.
"""

import argparse
import io
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# The four channels: (offset of the dinucleotide's first base from the site, allowed pairs), all read on the + strand of the genome.
CANONICAL = {"donor_plus": (0, "GT GC AT"), "acceptor_plus": (-1, "AG AC")}
CANONICAL |= {"donor_minus": (-1, "AC GC AT"), "acceptor_minus": (0, "CT GT")}  # reverse complements of the above
# pos only ever steps by 1, so delta encoding makes it very small. This keeps the Parquet files compact.
OPTS = {"compression": "zstd", "use_dictionary": ["chrom", "base"], "column_encoding": {"pos": "DELTA_BINARY_PACKED"}}


def tool(*cmd: str) -> bytes:
    """Run samtools or tabix and return stdout; a non-zero status raises."""
    return subprocess.run(cmd, capture_output=True, check=True).stdout


def check(ok: bool, text: str) -> None:
    """Print a PASS line, or stop the job with a FAIL message and exit status."""
    if not ok:
        sys.exit(f"FAIL {text}")
    print(f"PASS {text}", flush=True)


def load_sites(path: Path, chroms: list[str]):
    """Turn the junction table into {(chrom, channel): (sorted positions, reads)} with shared sites summed, and the total reads."""
    jt = pd.read_csv(path, sep="\t", usecols=["chrom", "intron_start", "intron_end", "strand", "reads"])
    jt = jt[jt["chrom"].isin(chroms)]
    assert jt["strand"].isin(["+", "-"]).all(), "junction strand must be + or -"
    is_plus = (jt["strand"] == "+").to_numpy()
    donor = np.where(is_plus, jt["intron_start"], jt["intron_end"])  # on the minus strand the donor is the intron end
    acceptor = np.where(is_plus, jt["intron_end"], jt["intron_start"])
    frames = []
    for kind, pos in (("donor", donor), ("acceptor", acceptor)):
        channel = f"{kind}_" + np.where(is_plus, "plus", "minus")
        frames.append(pd.DataFrame({"chrom": jt["chrom"], "channel": channel, "pos": pos, "reads": jt["reads"]}))
    summed = pd.concat(frames).groupby(["chrom", "channel", "pos"])["reads"].sum().reset_index()
    sites = {k: (g["pos"].to_numpy(), g["reads"].to_numpy()) for k, g in summed.groupby(["chrom", "channel"])}
    return sites, int(jt["reads"].sum())


def read_atac(track: Path, chrom: str, start: int, end: int) -> np.ndarray:
    """ATAC depth per base from the ATAC track; stops unless tabix returns exactly one contiguous line per base."""
    raw = tool("tabix", str(track), f"{chrom}:{start}-{end}")
    df = pd.read_csv(io.BytesIO(raw), sep="\t", header=None, usecols=[1, 2]) if raw else pd.DataFrame(columns=[1, 2])
    message = f"ATAC track is not one contiguous line per base at {chrom}:{start}-{end} ({len(df)} lines)"
    assert len(df) == end - start + 1 and (df[1].to_numpy() == np.arange(start, end + 1)).all(), message
    return df[2].to_numpy()


def read_targets(sites: dict, chrom: str, seq: np.ndarray, lo: int, start: int, end: int):
    """4 x n splice-site read counts of a chunk, and how many of its sites have a canonical dinucleotide (good, total)."""
    target, good, total = np.zeros((4, end - start + 1), dtype=np.int64), 0, 0
    for i, (channel, (first, pairs)) in enumerate(CANONICAL.items()):
        pos, reads = sites.get((chrom, channel), (np.empty(0, int), np.empty(0, int)))
        a, b = np.searchsorted(pos, [start, end + 1])  # pos is sorted, so this chunk's sites are one slice
        target[i, pos[a:b] - start] = reads[a:b]
        first_base = pos[a:b] - lo + first  # index in seq of the first base of the site's dinucleotide
        j = np.clip(first_base, 0, len(seq) - 2)  # a site on a chromosome's first or last base has no dinucleotide
        codes = [int.from_bytes(pair.encode(), "big") for pair in pairs.split()]  # 'GT' becomes 71 * 256 + 84
        good += int((np.isin(seq[j].astype(int) * 256 + seq[j + 1], codes) & (j == first_base)).sum())
        total += b - a
    return target, good, total


def parse_args() -> argparse.Namespace:
    """Command line. The paths are required; the other defaults match the config section chunks."""
    ap, path = argparse.ArgumentParser(description=__doc__.split("\n\n")[0]), lambda s: Path(s).expanduser()
    ap.add_argument("--fasta", type=path, required=True, help="genome FASTA (samtools faidx)")
    ap.add_argument("--sizes", type=path, required=True, help="chrom <TAB> length")
    ap.add_argument("--atac", type=path, required=True, help="step 06 track (+ .tbi)")
    ap.add_argument("--junctions", type=path, required=True, help="step 05 junctions.tsv")
    ap.add_argument("--blacklist", type=path, required=True, help="BED")
    ap.add_argument("--windows", type=path, required=True, help="step 07 windows_<W>.tsv.gz")
    ap.add_argument("--out", type=path, required=True, help="output directory (created)")
    ap.add_argument("--chroms", default=r"^chr([0-9]+|X)$", help="regex selecting the model chromosomes")
    ap.add_argument("--chunk", type=int, default=1000000, help="bases per chunk; a multiple of --width")
    ap.add_argument("--width", type=int, default=2000, help="window width of the step 07 table")
    ap.add_argument("--rna-per-kb", type=float, default=10, help="a window trains if rna_reads >= this x W / 1000")
    ap.add_argument("--atac-mean", type=float, default=0.5, help="... and atac_sum >= this x W")
    ap.add_argument("--val-chrom", default="chr8")
    ap.add_argument("--test-chrom", default="chr9")
    return ap.parse_args()


def main() -> None:
    """Write the chunks chromosome by chromosome, checking each against RNA windows; rename the outputs if all passed."""
    args = parse_args()
    assert args.chunk % args.width == 0, "--chunk must be a multiple of --width, so no window straddles two chunks"
    args.out.mkdir(parents=True, exist_ok=True)
    sizes = pd.read_csv(args.sizes, sep="\t", header=None, usecols=[0, 1])
    chroms = [(c, int(n)) for c, n in sizes.itertuples(index=False) if re.search(args.chroms, c)]
    sites, junction_reads = load_sites(args.junctions, [c for c, _ in chroms])
    step07 = pd.read_csv(args.windows, sep="\t")
    blacklist = pd.read_csv(args.blacklist, sep="\t", header=None, usecols=[0, 1, 2])
    writer, chunk_rows, passing, target_total, good, total = None, [], [], 0, 0, 0
    for chrom, length in chroms:
        split = "val" if chrom == args.val_chrom else "test" if chrom == args.test_chrom else "train"
        first_rg, starts, atac_w, target_w = len(chunk_rows), [], [], []
        for start in range(1, length + 1, args.chunk):
            end = min(start + args.chunk - 1, length)
            n, lo = end - start + 1, max(1, start - 1)  # one base of margin each side for the dinucleotide check
            fasta = tool("samtools", "faidx", str(args.fasta), f"{chrom}:{lo}-{min(length, end + 1)}").split(b"\n")
            seq = np.frombuffer(b"".join(fasta[1:]).upper(), dtype=np.uint8)
            atac = read_atac(args.atac, chrom, start, end)
            target, n_good, n_total = read_targets(sites, chrom, seq, lo, start, end)
            is_black = np.zeros(n, dtype=bool)
            for s0, e0 in blacklist[blacklist[0] == chrom][[1, 2]].to_numpy():  # BED is 0-based half-open
                is_black[max(s0 - start + 1, 0) : max(e0 - start + 1, 0)] = True
            assert max(atac.max(), target.max()) < 2**31, "a count does not fit int32"
            base = pa.array(seq[start - lo : start - lo + n].view("S1").astype("U1"))
            cols = {"chrom": pa.repeat(chrom, n), "pos": np.arange(start, end + 1, dtype=np.int32), "base": base}
            cols |= {"atac": atac.astype(np.int32)} | dict(zip(CANONICAL, target.astype(np.int32)))
            table = pa.table(cols | {"blacklist": is_black})
            writer = writer or pq.ParquetWriter(args.out / "chunks.parquet.tmp", table.schema, **OPTS)
            writer.write_table(table, row_group_size=n)  # one chunk = one row group
            chunk_rows.append((len(chunk_rows), chrom, start, end, split))
            window = np.arange(0, n, args.width)  # window offsets in the chunk; a chromosome's last window may be short
            starts.append(start + window)
            atac_w.append(np.add.reduceat(atac, window, dtype=np.int64))
            target_w.append(np.add.reduceat(target.sum(axis=0), window))
            target_total, good, total = target_total + int(target.sum()), good + n_good, total + n_total

        # Check b: every window of this chromosome, recomputed from the per-base arrays, equals the step 07 table.
        mine = np.column_stack([np.concatenate(starts), np.concatenate(atac_w), np.concatenate(target_w)])
        tab = step07[step07["chrom"] == chrom].sort_values("start")
        theirs = tab[["start", "atac_sum", "target_sum"]].to_numpy()
        differ = int((mine != theirs).any(axis=1).sum()) if mine.shape == theirs.shape else "all (window counts differ)"
        text = f"{chrom}: {len(chunk_rows) - first_rg} chunks, {len(mine)} windows ({len(theirs)} in step 07)"
        check(differ == 0, f"b {text}, {differ} differ from step 07 in start, atac_sum, target_sum")
        keep = (tab["flag"] == "ok") & (tab["rna_reads"] >= args.rna_per_kb * args.width / 1000)
        keep &= tab["atac_sum"] >= args.atac_mean * args.width
        index = tab.loc[keep, "start"] - 1  # 0-based start of each passing window; chunk and offset follow from it
        row_group, offset = first_rg + index // args.chunk, index % args.chunk
        passing.append(tab[keep].assign(split=split, row_group=row_group, offset=offset))
    writer.close()

    reads2 = 2 * junction_reads  # each junction read marks one donor and one acceptor
    check(target_total == reads2, f"c target total {target_total} = 2 x junction reads {reads2}")
    check(good == total, f"d {good} of {total} splice sites have a canonical dinucleotide in transcript orientation")
    chunks = pd.DataFrame(chunk_rows, columns=["row_group", "chrom", "start", "end", "split"])
    windows = pd.concat(passing)
    chunks.to_csv(args.out / "chunks.tsv.tmp", sep="\t", index=False)
    windows.to_csv(args.out / f"windows_{args.width}.tsv.tmp", sep="\t", index=False)
    for name in ("chunks.parquet", "chunks.tsv", f"windows_{args.width}.tsv"):
        (args.out / f"{name}.tmp").replace(args.out / name)
    rows, counts = (chunks.end - chunks.start + 1).sum(), windows["split"].value_counts().to_dict()
    print(f"DONE e {len(chunks)} row groups, {rows} rows, {len(windows)} passing windows {counts}")


if __name__ == "__main__":
    main()
