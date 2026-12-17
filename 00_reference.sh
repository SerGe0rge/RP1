#!/usr/bin/env bash
# Step 00: download the reference files and check them.
#
# Usage: bash 00_reference.sh OUTDIR FASTA_URL GTF_URL MD5SUMS_URL BLACKLIST_URL BLACKLIST_MD5
# The URLs and the blacklist md5 come from the `reference` section of the config (fasta_url, gtf_url,
# md5sums_url, blacklist_url, blacklist_md5).
#
# Files written to OUTDIR:
#   GRCh38.primary_assembly.genome.fa (+ .fai)   GENCODE release 32 genome, unzipped (for samtools faidx and regtools)
#   gencode.v32.primary_assembly.annotation.gtf  GENCODE release 32 annotation, unzipped (regtools annotate, step 05)
#   GRCh38.chrom.sizes                           chromosome name and length, the first two columns of the .fai (steps 06 and 07)
#   hg38-blacklist.v2.bed                        ENCODE blacklist v2, unzipped (step 07)
#   MD5SUMS                                      GENCODE's checksum list for the release
# The downloaded .gz files stay beside them so the checksums can be checked again later.
# Files that already exist are not downloaded again, but the checksum tests always run.
set -euo pipefail

if (( $# != 6 )); then
    echo "usage: $0 OUTDIR FASTA_URL GTF_URL MD5SUMS_URL BLACKLIST_URL BLACKLIST_MD5" >&2
    exit 2
fi
OUT=$1 FASTA_URL=$2 GTF_URL=$3 MD5SUMS_URL=$4 BL_URL=$5 BL_MD5=$6

mkdir -p "$OUT"
cd "$OUT"

# Print the md5 of a file. Linux has md5sum, macOS has md5 -q.
md5_of() { if command -v md5sum >/dev/null; then md5sum "$@" | cut -d' ' -f1; else md5 -q "$@"; fi; }
# Download to a .part file and rename it afterwards, so an interrupted download never looks complete.
fetch() { if [[ ! -s $2 ]]; then curl -fL --retry 3 -o "$2.part" "$1"; mv "$2.part" "$2"; fi; }

# Download whatever is missing.
FA_GZ=$(basename "$FASTA_URL") GTF_GZ=$(basename "$GTF_URL") BL_GZ=$(basename "$BL_URL")
fetch "$MD5SUMS_URL" MD5SUMS
fetch "$FASTA_URL" "$FA_GZ"
fetch "$GTF_URL" "$GTF_GZ"
fetch "$BL_URL" "$BL_GZ"

# Check the GENCODE downloads against the release's own MD5SUMS file.
for f in "$FA_GZ" "$GTF_GZ"; do
    want=$(awk -v f="$f" '$2 == f { print $1 }' MD5SUMS)
    got=$(md5_of "$f")
    [[ -n $want && $got == "$want" ]] || { echo "md5 FAIL $f: got $got, MD5SUMS says ${want:-nothing}" >&2; exit 1; }
    echo "md5 ok $f $got"
done

# Unzip, then index the FASTA and write the chromosome sizes.
FA=${FA_GZ%.gz} GTF=${GTF_GZ%.gz} BL=${BL_GZ%.gz}
for f in "$FA" "$GTF" "$BL"; do
    if [[ ! -s $f ]]; then gzip -dc "$f.gz" > "$f.part"; mv "$f.part" "$f"; fi
done
samtools faidx "$FA"
cut -f1,2 "$FA.fai" > GRCh38.chrom.sizes

# Final checks on the blacklist and the FASTA.
got=$(md5_of "$BL")
[[ $got == "$BL_MD5" ]] || { echo "md5 FAIL $BL: got $got, expected $BL_MD5" >&2; exit 1; }
echo "md5 ok $BL $got"
awk '{ n++; bp += $3 - $2 } END { printf "blacklist regions %d, bp %.0f (expected 636 and 227162400)\n", n, bp }' "$BL"
missing=$(cut -f1 "$BL" | sort -u | awk 'NR == FNR { s[$1]; next } !($1 in s)' GRCh38.chrom.sizes -)
[[ -z $missing ]] || { echo "blacklist sequences missing from GRCh38.chrom.sizes: $missing" >&2; exit 1; }
# awk, not wc -l: macOS wc pads the number with spaces
echo "every blacklist sequence is in GRCh38.chrom.sizes ($(awk 'END { print NR }' GRCh38.chrom.sizes) sequences)"
# regtools matches intron motifs case-sensitively, so a soft-masked (lower case) FASTA would lose junctions
lower=$(grep -v '^>' "$FA" | grep -c '[acgtn]' || true)
[[ $lower == 0 ]] || { echo "FASTA has $lower lines with lower case bases (soft-masked)" >&2; exit 1; }
echo "FASTA is upper case"
