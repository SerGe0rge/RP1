'''Extract the ATAC fragments of the target nuclei from the HCA v2 fragments file, using the barcodes from step 02.

Input: --barcodes (step 02 output: library, barcode) and --tar (HCA v2 fragments.tar, whose members are ./<library>_atac_fragments.tsv.gz).
Output: --out, bgzipped fragments sorted by chromosome and then start, with each barcode prefixed by <library>_, plus its .tbi index.
Per library parts are written beside it. Config section: atac_fragments (cb_suffix, sort_mem).
'''
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from shlex import quote

BARCODES_HEADER = "library\tbarcode"

# Run a shell pipeline. With pipefail, a failure anywhere in the pipe makes check=True raise, so the run stops.
def bash(command: str) -> str:
    return subprocess.run(["bash", "-o", "pipefail", "-c", command], check = True, stdout = subprocess.PIPE, text = True).stdout


# Read the barcode list into {library: barcodes}. It is keyed by library because the same barcode can occur in several libraries.
def read_barcodes(path: Path) -> dict[str, list[str]]:
    lines = path.read_text().splitlines()
    assert lines[0] == BARCODES_HEADER, f"{path}: header {lines[0]!r} is not {BARCODES_HEADER!r}"
    by_library: dict[str, list[str]] = {}
    for line in lines[1:]:
        library, barcode = line.split("\t")
        by_library.setdefault(library, []).append(barcode)
    return by_library

# Write <library>.tsv with the fragments of this library's target nuclei.
def filter_library(library: str, tar: Path, barcodes: list[str], outdir: Path, cb_suffix: str) -> Path:
    barcode_file, part = outdir / f"{library}.cb", outdir / f"{library}.tsv"
    barcode_file.write_text("".join(f"{b}{cb_suffix}\n" for b in barcodes))

    member = quote(f"./{library}_atac_fragments.tsv.gz")
    bash(f"tar -xOf {quote(str(tar))} {member} | gzip -dc | awk -v lib={quote(library)} "
         "'BEGIN {FS = OFS = \"\\t\"} NR == FNR {keep[$1]; next} $4 in keep {$4 = lib \"_\" $4; print}' "
         f"{quote(str(barcode_file))} - > {quote(str(part))}")
    found, fragments = map(int, bash(f"awk -F'\\t' '!($4 in seen) {{seen[$4]; n++}} END {{print n + 0, NR}}' {quote(str(part))}").split())
    print(f"{library}\tlisted {len(barcodes)}\tfound {found}\tfragments {fragments}", flush=True)
    if found == 0:
        sys.exit(f"{library}: none of the {len(barcodes)} listed barcodes found in {tar} (wrong library, or not 16 bp + -1?)")
    return part

# Filter every library in name order, then sort and index.
def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--barcodes", type = Path, required = True, help = "02 output: library <TAB> barcode, with header")
    parser.add_argument("--tar", type = Path, required = True)
    parser.add_argument("--out", type = Path, required = True)
    # 10x Cell Ranger ARC writes barcodes in fragments files as <16 bp>-1
    parser.add_argument("--cb-suffix", default = "-1")
    # Main memory buffer for sort -S
    parser.add_argument("--sort-mem", default = "4G")
    args = parser.parse_args()

    # One filtered file per library.
    barcodes = read_barcodes(args.barcodes)
    outdir = args.out.parent
    outdir.mkdir(parents = True, exist_ok = True)
    parts = [filter_library(lib, args.tar, barcodes[lib], outdir, args.cb_suffix) for lib in sorted(barcodes)]

    # Sort by chromosome name (byte order) and then numerically by start.
    bash(f"LC_ALL=C sort -t $'\\t' -k1,1 -k2,2n -S {quote(args.sort_mem)} -T {quote(str(outdir))} "
         + " ".join(quote(str(p)) for p in parts) + f" | bgzip > {quote(str(args.out))}")
    bash(f"tabix -f -p bed {quote(str(args.out))}")
    print(f"merged {len(parts)} libraries into {args.out}", flush=True)

if __name__ ==  "__main__":
    main()
