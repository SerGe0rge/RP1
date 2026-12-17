#!/usr/bin/env bash
# Step 06: per-base ATAC fragment coverage over every base of the genome, zeros included.
#
# Usage: bash 06_ATAC_coverage.sh FRAGMENTS GENOME OUT
# Inputs: FRAGMENTS is the step 04 fragments file (bgzipped, sorted, tabix indexed).
#         GENOME is the step 00 GRCh38.chrom.sizes file (chromosome name and length). It must list every chromosome
#         in FRAGMENTS, contigs included.
# Output: OUT, bgzipped, with the columns chromosome, position (1-based) and depth, plus OUT.tbi. No config section.
# Checks: the number of lines written equals the genome length, and the total depth equals the summed fragment lengths
#         (the sum of end minus start).
set -euo pipefail

if (( $# != 3 )); then echo "usage: $0 FRAGMENTS GENOME OUT" >&2; exit 2; fi
FR=$1 GENOME=$2 OUT=$3
mkdir -p "$(dirname "$OUT")"

# bedtools genomecov stops on a fragment chromosome that is missing from the genome file, so name the missing ones first.
missing=$(tabix -l "$FR" | awk 'NR == FNR { g[$1]; next } !($1 in g)' "$GENOME" - | tr '\n' ' ')
if [[ -n $missing ]]; then echo "fragment chromosomes missing from $GENOME: $missing" >&2; exit 1; fi

# Coverage. The awk passes every line through and counts lines and depth on the way (the totals go to fd 3, which
# the command substitution captures), so the 3-billion-line output is read only once.
sums=$( { bedtools genomecov -i "$FR" -g "$GENOME" -d |
    awk '{ s += $3; print } END { printf "%.0f %.0f\n", NR, s > "/dev/fd/3" }' |
    bgzip > "$OUT"; } 3>&1 )
tabix -s 1 -b 2 -e 2 "$OUT"

# Checks. The expected values are worked out from the inputs, not from the output.
read -r lines depth <<< "$sums"
want_lines=$(awk '{ s += $2 } END { printf "%.0f", s }' "$GENOME")
want_depth=$(bgzip -dc "$FR" | awk '!/^#/ { s += $3 - $2 } END { printf "%.0f", s }')
echo "lines $lines (genome length $want_lines); total depth $depth (summed fragment lengths $want_depth)"
[[ $lines == "$want_lines" && $depth == "$want_depth" ]] || { echo "coverage check FAILED" >&2; exit 1; }
