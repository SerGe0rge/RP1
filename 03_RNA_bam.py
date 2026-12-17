'''Extract the reads of the target nuclei from the HCA snRNA BAM files, using the barcodes from step 01.

Input: --samples (config/RNA_samples.tsv with the columns sample, bam, include, reason; only rows with include = yes are used)
and --barcodes (step 01 output: sample, barcode).
Output: --out, one merged BAM with the read group (RG) and sample (SM) set to the sample name, plus its .bai index.
Per sample parts (<sample>.cb and <sample>.bam) are written beside it. Config section: rna_bam (exclude_flags).
'''
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from shlex import quote

SAMPLES_HEADER = ["sample", "bam", "include", "reason"]
BARCODES_HEADER = "sample\tbarcode"

# Run a shell pipeline. With pipefail, a failure anywhere in the pipe makes check=True raise, so the run stops.
def bash(command: str) -> str:
    return subprocess.run(["bash", "-o", "pipefail", "-c", command], check = True, stdout = subprocess.PIPE, text = True).stdout


# Read the barcode list into {sample: barcodes}. It is keyed by sample because the same barcode can occur in several samples.
def read_barcodes(path: Path) -> dict[str, list[str]]:
    lines = path.read_text().splitlines()
    assert lines[0] == BARCODES_HEADER, f"{path}: header {lines[0]!r} is not {BARCODES_HEADER!r}"
    by_sample: dict[str, list[str]] = {}
    for line in lines[1:]:
        sample, barcode = line.split("\t")
        by_sample.setdefault(sample, []).append(barcode)
    return by_sample

# Read the sample list into [(sample, bam)] for the rows marked include = yes, in file order. Rows that are left out are printed with their reason.
def read_samples(path: Path) -> list[tuple[str, Path]]:
    lines = path.read_text().splitlines()
    assert lines[0].split("\t") == SAMPLES_HEADER, f"{path}: header is not {SAMPLES_HEADER}"
    samples = []
    for line in lines[1:]:
        sample, bam, include, reason = line.split("\t")
        assert include in ("yes", "no"), f"{sample}: include must be yes or no, got {include!r}"
        if include == "yes":
            samples.append((sample, Path(bam)))
        else:
            print(f"{sample}\tskipped\t{reason}", flush=True)
    return samples

# Write <sample>.bam with the reads of this sample's target nuclei.
def filter_sample(sample: str, bam: Path, barcodes: list[str], outdir: Path, threads: int, exclude_flags: int) -> Path:
    barcode_file, part = outdir / f"{sample}.cb", outdir / f"{sample}.bam"
    barcode_file.write_text("".join(f"{b}\n" for b in barcodes))
    extra = threads - 1
    bash(f"samtools view -u -@ {extra} -F {exclude_flags} -D CB:{quote(str(barcode_file))} {quote(str(bam))} | samtools addreplacerg -@ {extra} -r ID:{sample} -r SM:{sample} -o {quote(str(part))} -")
    reads = int(bash(f"samtools view -c {quote(str(part))}"))
    found = int(bash(f"samtools view {quote(str(part))} | awk '{{for (i = 12; i <= NF; i++)"
                     " if ($i ~ /^CB:Z:/ && !($i in seen)) {seen[$i]; n++}} END {print n + 0}'"))
    print(f"{sample}\tlisted {len(barcodes)}\tfound {found}\treads {reads}", flush=True)

    if found == 0:
        sys.exit(f"{sample}: none of the {len(barcodes)} listed barcodes found in {bam}")
    return part


# Filter every sample in list order, then merge and index
def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--samples", type = Path, required = True, help = "sample <TAB> bam <TAB> include <TAB> reason, with header")
    parser.add_argument("--barcodes", type = Path, required = True, help = "01 output: sample <TAB> barcode, with header")
    parser.add_argument("--out", type = Path, required = True)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_NTASKS", "1")))
    # SAM flag 4 = read unmapped (SAM specification); samtools view -F drops reads with any of these bits
    parser.add_argument("--exclude-flags", type = int, default = 4)
    args = parser.parse_args()

    # One filtered BAM per sample, in the order of the sample list.
    barcodes = read_barcodes(args.barcodes)
    outdir = args.out.parent
    outdir.mkdir(parents = True, exist_ok = True)
    parts = []
    for sample, bam in read_samples(args.samples):
        parts.append(filter_sample(sample, bam, barcodes[sample], outdir, args.threads, args.exclude_flags))

    # Merge the parts into one BAM and index it.
    bash(f"samtools merge -f -@ {args.threads - 1} -o {quote(str(args.out))} " + " ".join(quote(str(p)) for p in parts))
    bash(f"samtools index {quote(str(args.out))}")
    print(f"merged {len(parts)} samples into {args.out}", flush=True)


if __name__ ==  "__main__":
    main()
