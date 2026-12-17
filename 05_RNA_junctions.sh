#!/usr/bin/env bash
# Step 05: splice junctions from the RNA BAM made in step 03.
# Keeps uniquely mapped primary reads, finds junctions with regtools, annotates them against the GTF and writes
# the junction table that step 07 turns into the splice-site target.
#
# Usage: bash 05_RNA_junctions.sh --bam BAM --fasta FA --gtf GTF --outdir DIR --threads N \
#            --mapq 255 --exclude-flags 260 --strand intron-motif --anchor 8 --min-intron 70 --max-intron 500000 \
#            [--qc-chrom chr21]
# Inputs: --bam the step 03 merged BAM (indexed); --fasta and --gtf from step 00 (unzipped, FASTA with .fai).
# Config section: rna_junctions (mapq, exclude_flags, strand, anchor, min_intron, max_intron, qc_chrom).
# Outputs in --outdir:
#   RNA_unique.bam (+ .bai)  reads with MAPQ >= mapq and none of exclude_flags (step 07 counts these)
#   junctions_raw.bed        regtools junctions extract, BED12 (blocks are the anchors either side of the intron)
#   junctions_annot.tsv      regtools junctions annotate, with header
#   junctions.tsv            chrom, intron_start, intron_end (1-based first and last intron base), strand, reads,
#                            motif, anchor; canonical motifs (GT-AG, GC-AG, AT-AC) on the plus or minus strand only
#   annotate.log             regtools annotate messages
# Summary lines (unique primary reads, all and kept junctions, DA percentages, read-strand QC) go to stdout.
# The awk programs are found beside this script, so run it from the repository (not as a copied sbatch script).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
QC_CHROM=""
while (( $# )); do
    case $1 in
        --bam) BAM=$2 ;; --fasta) FA=$2 ;; --gtf) GTF=$2 ;; --outdir) OUT=$2 ;; --threads) THREADS=$2 ;;
        --mapq) MAPQ=$2 ;; --exclude-flags) EXCLUDE=$2 ;; --strand) STRAND=$2 ;;
        --anchor) ANCHOR=$2 ;; --min-intron) MIN_INTRON=$2 ;; --max-intron) MAX_INTRON=$2 ;;
        --qc-chrom) QC_CHROM=$2 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
    shift 2
done
for v in BAM FA GTF OUT THREADS MAPQ EXCLUDE STRAND ANCHOR MIN_INTRON MAX_INTRON; do
    [[ -n ${!v:-} ]] || { echo "missing argument for $v (see the header of $0)" >&2; exit 2; }
done
EXTRA=$((THREADS - 1))   # samtools -@ counts threads in addition to the main one

mkdir -p "$OUT"
cd "$OUT"

# Keep uniquely mapped primary reads only.
samtools view -@ "$EXTRA" -b -q "$MAPQ" -F "$EXCLUDE" -o RNA_unique.bam "$BAM"
samtools index -@ "$EXTRA" RNA_unique.bam
echo "unique primary $(samtools view -@ "$EXTRA" -c RNA_unique.bam)"

# Find the junctions. With -s intron-motif regtools takes the strand from the intron motif in the FASTA,
# which is why the FASTA is a second positional argument.
regtools junctions extract -s "$STRAND" -a "$ANCHOR" -m "$MIN_INTRON" -M "$MAX_INTRON" -o junctions_raw.bed RNA_unique.bam "$FA"
# regtools annotate prints two "position = ..." lines per junction. They go to annotate.log, not the job log.
regtools junctions annotate -o junctions_annot.tsv junctions_raw.bed "$FA" "$GTF" > annotate.log 2>&1
awk -F'\t' -v OFS='\t' -f "$HERE/05_junctions_tsv.awk" junctions_raw.bed junctions_annot.tsv > junctions.tsv

# Summary lines.
awk -F'\t' 'NR == 1 {for (i = 1; i <= NF; i++) c[$i] = i; next} {n++; r += $(c["score"])} END {print "all junctions", n + 0, "reads", r + 0}' junctions_annot.tsv
# $7 of junctions.tsv is the annotate anchor column (DA, D, A, NDA, N)
awk -F'\t' 'NR > 1 {n++; r += $5; if ($7 == "DA") da += $5; if ($7 != "N") an += $5} END {printf "kept junctions %d, reads %d", n, r; if (r) printf ", on known junctions (DA) %.1f%%, with a known end %.1f%%", 100 * da / r, 100 * an / r; print ""}' junctions.tsv

# QC: compare the mapped read strand with the junction strand on one chromosome.
if [[ -n $QC_CHROM ]]; then
    printf '%s ' "$QC_CHROM"
    samtools view RNA_unique.bam "$QC_CHROM" |
        awk -F'\t' -f "$HERE/05_read_strand.awk" <(awk -F'\t' -v c="$QC_CHROM" '$1 == c' junctions.tsv) -
fi
