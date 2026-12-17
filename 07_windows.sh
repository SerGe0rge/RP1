#!/usr/bin/env bash
# Step 07: depth check and window selection.
# For every window of every width it counts the RNA reads, sums the ATAC fragment coverage and the splice-site target,
# and sets a quality flag.
#
# Usage: BAM=... FR=... JT=... FA=... SIZES=... BL=... OUT=... [WIDTHS=... FLANK=... CHROMS=...] bash 07_windows.sh
# Inputs (environment variables, all required):
#   BAM    step 05 RNA_unique.bam (indexed)        FR     step 04 fragments file (bgzipped, tabix indexed)
#   JT     step 05 junctions.tsv                   FA     step 00 GRCh38.primary_assembly.genome.fa
#   SIZES  step 00 GRCh38.chrom.sizes              BL     step 00 hg38-blacklist.v2.bed
#   OUT    output directory
# Settings (environment variables, from config section `windows`; the defaults below equal the config):
#   WIDTHS window widths (space separated), FLANK bp each side that must stay on the chromosome, CHROMS model chromosome regex.
# Outputs in OUT: windows_<W>.tsv.gz per width (chrom, start, end 1-based inclusive, flag, rna_reads, atac_sum,
#   target_sum, target_pos), model.sizes, bam.genome, frag.genome, n_regions.bed, and intermediates in OUT/tmp.
# Exits non-zero unless the log ends with ALL CHECKS PASSED.

set -euo pipefail                # stop on any error, including a killed command inside a pipe

BAM=${BAM:?set BAM to the step 05 RNA_unique.bam}
FR=${FR:?set FR to the step 04 fragments file}
JT=${JT:?set JT to the step 05 junctions.tsv}
FA=${FA:?set FA to the step 00 GRCh38.primary_assembly.genome.fa}
SIZES=${SIZES:?set SIZES to the step 00 GRCh38.chrom.sizes}
BL=${BL:?set BL to the step 00 hg38-blacklist.v2.bed}
OUT=${OUT:?set OUT to the output directory}
WIDTHS=${WIDTHS:-"1000 2000 5000 10000"}
FLANK=${FLANK:-40}
CHROMS=${CHROMS:-'^chr([0-9]+|X)$'}

export LC_ALL=C                 # byte-wise sort and awk, so the chromosome order is predictable
TAB=$(printf '\t')
T=$OUT/tmp
FAILS=0

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
# check NAME OBSERVED EXPECTED: print PASS or FAIL for an exact expectation.
check() {
    if [[ "$2" == "$3" ]]; then log "PASS $1: observed $2"
    else log "FAIL $1: observed $2, expected $3"; FAILS=$((FAILS + 1)); fi
}
# Sort a tab-separated stream (chrom, start, end, width, ...) into the chromosome order of genome file $1, then by start, then by width. bedtools -sorted needs this order.
sort_by() {
    awk -v OFS='\t' 'NR == FNR { r[$1] = FNR; next }
        !($1 in r) { print "chromosome missing from genome file: " $1 > "/dev/stderr"; exit 1 }
        { print r[$1], $0 }' "$1" - |
        sort -T "$T" -t "$TAB" -k1,1n -k3,3n -k5,5n | cut -f2-
}
# guard NAME FILE: stop if a pass wrote a different number of lines from $T/windows.bed, so a truncated output cannot go on silently to the join.
guard() {
    local n
    n=$(awk 'END { print NR }' "$2")   # awk, not wc -l: BSD wc pads with spaces
    if (( n != NWIN )); then
        log "ERROR: $1 pass wrote $n lines to $2 but there are $NWIN windows; output truncated or incomplete" >&2
        exit 1
    fi
    log "$1 pass: $n lines, one per window"
}

mkdir -p "$T"
log "start: $(bedtools --version), $(samtools --version | head -n 1), $(tabix --version | head -n 1)"
log "WIDTHS='$WIDTHS' FLANK=$FLANK CHROMS='$CHROMS' OUT=$OUT"

# Genome files. Model chromosomes only; the windows and the final order follow this file.
awk -v re="$CHROMS" '$1 ~ re' "$SIZES" > "$OUT/model.sizes"
[[ -s "$OUT/model.sizes" ]] || { log "ERROR: no chromosome in $SIZES matches CHROMS" >&2; exit 1; }
samtools idxstats "$BAM" | awk -v OFS='\t' '$1 != "*" { print $1, $2 }' > "$OUT/bam.genome"
tabix -l "$FR" | awk -v OFS='\t' 'NR == FNR { len[$1] = $2; order[FNR] = $1; n = FNR; next }
    !($1 in len) { print "fragment chromosome missing from SIZES: " $1 > "/dev/stderr"; bad = 1; exit }
    { print $1, len[$1]; seen[$1] = 1 }
    END { if (bad) exit 1; for (i = 1; i <= n; i++) if (!(order[i] in seen)) print order[i], len[order[i]] }' \
    "$SIZES" - > "$OUT/frag.genome"

# N regions. Runs of N or n as 0-based half-open BED, model chromosomes only. A run can continue over FASTA lines, so it is closed only by a base that is not N or by the end of the chromosome.
awk -v re="$CHROMS" -v OFS='\t' '
    BEGIN { rs = -1 }
    /^>/ { if (rs >= 0) print chrom, rs, off; rs = -1; split(substr($0, 2), h, /[ \t]/); chrom = h[1]; keep = (chrom ~ re); off = 0; next }
    !keep { next }
    {
        if (rs >= 0 || $0 ~ /[Nn]/)
            for (i = 1; i <= length($0); i++) {
                c = substr($0, i, 1)
                if (c == "N" || c == "n") { if (rs < 0) rs = off + i - 1 }
                else if (rs >= 0) { print chrom, rs, off + i - 1; rs = -1 }
            }
        off += length($0)
    }
    END { if (rs >= 0) print chrom, rs, off }' "$FA" > "$OUT/n_regions.bed"

# Windows and flags. makewindows tiles each chromosome from 0 (last window shorter). Columns: chrom, ext_start, ext_end, start, end, width, runs_off_chromosome.
for W in $WIDTHS; do
    bedtools makewindows -g "$OUT/model.sizes" -w "$W" |
        awk -v OFS='\t' -v w="$W" -v f="$FLANK" 'NR == FNR { len[$1] = $2; next } {
            xs = $2 - f; if (xs < 0) xs = 0
            xe = $3 + f; if (xe > len[$1]) xe = len[$1]
            print $1, xs, xe, $2, $3, w, ($2 - f < 0 || $3 + f > len[$1]) }' "$OUT/model.sizes" -
done > "$T/ext.bed"
# Flag: first that applies of short, edge, N, blacklist, else ok.
bedtools intersect -a "$T/ext.bed" -b "$OUT/n_regions.bed" -c |
    bedtools intersect -a - -b "$BL" -c |
    awk -v OFS='\t' '{ flag = ($5 - $4 < $6) ? "short" : $7 ? "edge" : $8 > 0 ? "N" : $9 > 0 ? "blacklist" : "ok"
        print $1, $4, $5, $6, flag }' > "$T/windows.bed"
sort_by "$OUT/bam.genome" < "$T/windows.bed" > "$T/win.bam_order.bed"
sort_by "$OUT/frag.genome" < "$T/windows.bed" > "$T/win.frag_order.bed"
NWIN=$(awk 'END { print NR }' "$T/windows.bed")
log "windows (all widths): $NWIN"

# RNA. Unique reads with at least one aligned base in the window; -split lets a spliced read skip the windows its intron covers, and each read counts once per window. (bedtools coverage -counts -split would count a read once per block, so some reads would count twice.)
# Memory: the BAM is streamed and only the windows are held in memory, so memory does not grow with read depth. An earlier form (windows as A, -sorted, -c) held every read overlapping the current window and ran out of memory at 33 GB on chr11, at NEAT1 and MALAT1.
# -wa -wb prints one line per (read, window) hit: the read as BED12 ($1-$12), then the window ($13-$16). All lines of one read are consecutive. The window name column holds its line number in windows.bed (a cheap awk key). A new read is recognised by name, start and end; the awk counts each window once per read and writes windows with no read as 0.
awk -v OFS='\t' '{ print $1, $2, $3, NR }' "$T/windows.bed" > "$T/win.idx.bed"
bedtools intersect -a "$BAM" -b "$T/win.idx.bed" -split -wa -wb -bed |
    awk -F'\t' -v OFS='\t' -v wfile="$T/windows.bed" -v nfile="$T/rna.nreads" '
        $4 != name || $2 != rstart || $3 != rend {          # first line of a new read
            nreads++; name = $4; rstart = $2; rend = $3; delete seen }
        !($16 in seen) { seen[$16] = 1; cnt[$16]++ }
        END {
            print nreads + 0 > nfile
            while ((getline w < wfile) > 0) { n++; print w, (n in cnt) ? cnt[n] : 0 }
            close(wfile) }' |
    sort_by "$OUT/model.sizes" > "$T/rna.tsv"
read -r rna_stream_reads < "$T/rna.nreads"
guard RNA "$T/rna.tsv"

# ATAC. Sum over fragments of their overlap in bp with the window (last column of -wao). The rows of one window are consecutive; %.0f keeps sums above 2^31 exact.
bedtools intersect -a "$T/win.frag_order.bed" -b "$FR" -wao -sorted -g "$OUT/frag.genome" |
    awk -F'\t' -v OFS='\t' '{
        k = $1 OFS $2 OFS $3 OFS $4
        if (k != prev) { if (NR > 1) printf "%s\t%s\t%.0f\n", prev, flag, s; prev = k; flag = $5; s = 0 }
        s += $NF }
        END { if (NR > 0) printf "%s\t%s\t%.0f\n", prev, flag, s }' |
    sort_by "$OUT/model.sizes" > "$T/atac.tsv"
guard ATAC "$T/atac.tsv"

# Target. Splice sites, one BED row per distinct (chrom, position, channel): the donor is the intron start on + and the intron end on -, the acceptor the other end; junctions sharing a site are summed. Positions are 0-based start, 1-based end.
awk -F'\t' -v OFS='\t' -v re="$CHROMS" '
    FNR == 1 {
        if ($1 != "chrom" || $2 != "intron_start" || $3 != "intron_end" || $4 != "strand" || $5 != "reads") {
            print "unexpected junction header: " $0 > "/dev/stderr"; bad = 1; exit }
        next }
    $1 !~ re { next }
    {
        if ($4 == "+") { d = $2; a = $3; dc = "donor_plus"; ac = "acceptor_plus" }
        else if ($4 == "-") { d = $3; a = $2; dc = "donor_minus"; ac = "acceptor_minus" }
        else { print "bad strand at " $1 ":" $2 "-" $3 > "/dev/stderr"; bad = 1; exit }
        sum[$1 OFS d - 1 OFS dc] += $5
        sum[$1 OFS a - 1 OFS ac] += $5
    }
    END {
        if (bad) exit 1
        for (k in sum) { split(k, f, OFS); printf "%s\t%s\t%d\t%s\t%.0f\n", f[1], f[2], f[2] + 1, f[3], sum[k] }
    }' "$JT" | sort_by "$OUT/bam.genome" > "$T/sites.bed"
# target_sum = reads at splice-site bases in the window, target_pos = number of non-zero (position, channel) entries. Same -wao pattern as ATAC.
bedtools intersect -a "$T/win.bam_order.bed" -b "$T/sites.bed" -wao -sorted -g "$OUT/bam.genome" |
    awk -F'\t' -v OFS='\t' '{
        k = $1 OFS $2 OFS $3 OFS $4
        if (k != prev) { if (NR > 1) printf "%s\t%s\t%.0f\t%d\n", prev, flag, s, n; prev = k; flag = $5; s = 0; n = 0 }
        if ($NF > 0) { s += $10; n++ } }
        END { if (NR > 0) printf "%s\t%s\t%.0f\t%d\n", prev, flag, s, n }' |
    sort_by "$OUT/model.sizes" > "$T/target.tsv"
guard target "$T/target.tsv"

# Join. The three tables are in the same order, so paste joins them; the awk verifies that the keys agree on every line. Output is 1-based inclusive (first and last base), one file per width.
paste "$T/rna.tsv" "$T/atac.tsv" "$T/target.tsv" |
    awk -F'\t' -v OFS='\t' '{
        for (i = 1; i <= 5; i++)
            if ($i != $(i + 6) || $i != $(i + 12)) { print "window keys differ at line " NR ": " $1 ":" $2 > "/dev/stderr"; exit 1 }
        print $4, $1, $2 + 1, $3, $5, $6, $12, $18, $19 }' > "$T/joined.tsv"
for W in $WIDTHS; do
    { printf 'chrom\tstart\tend\tflag\trna_reads\tatac_sum\ttarget_sum\ttarget_pos\n'
      awk -F'\t' -v w="$W" '$1 == w' "$T/joined.tsv" | cut -f2-; } | gzip -c > "$OUT/windows_$W.tsv.gz"
done

# Checks. Expected totals come straight from the inputs, not from the tables being checked.
atac_exp=$(gzip -dc "$FR" | awk -F'\t' -v re="$CHROMS" '/^#/ { next } $1 ~ re { s += $3 - $2 } END { printf "%.0f", s }')
rna_exp=$(samtools idxstats "$BAM" | awk -F'\t' -v re="$CHROMS" '$1 ~ re { s += $3 } END { printf "%.0f", s }')
tgt_exp=$(awk -F'\t' -v re="$CHROMS" 'NR > 1 && $1 ~ re { s += $5 } END { printf "%.0f", 2 * s }' "$JT")
pos_exp=$(awk 'END { print NR }' "$T/sites.bed")   # not wc -l: BSD wc (macOS) pads the number with spaces, which broke the string check
log "expected totals on model chromosomes: atac_sum $atac_exp, target_sum $tgt_exp, target_pos $pos_exp, rna reads (idxstats) $rna_exp"
# Every mapped read on a model chromosome lies in a window of each width, so the RNA stream must have delivered exactly the idxstats reads (this also catches a stream cut short).
check "RNA reads seen in the bedtools stream" "$rna_stream_reads" "$rna_exp"
for W in $WIDTHS; do
    exp_win=$(awk -v w="$W" '{ s += int(($2 + w - 1) / w) } END { printf "%.0f", s }' "$OUT/model.sizes")
    read -r n r a t p fok fshort fedge fn fbl < <(gzip -dc "$OUT/windows_$W.tsv.gz" | awk -F'\t' '
        NR > 1 { n++; f[$4]++; r += $5; a += $6; t += $7; p += $8 }
        END { printf "%.0f %.0f %.0f %.0f %.0f %d %d %d %d %d\n", n, r, a, t, p, f["ok"], f["short"], f["edge"], f["N"], f["blacklist"] }')
    log "W=$W windows $n; flags ok $fok, short $fshort, edge $fedge, N $fn, blacklist $fbl"
    log "W=$W totals: rna_reads $r, atac_sum $a, target_sum $t, target_pos $p"
    check "W=$W number of windows" "$n" "$exp_win"
    check "W=$W atac_sum total" "$a" "$atac_exp"
    check "W=$W target_sum total" "$t" "$tgt_exp"
    check "W=$W target_pos total" "$p" "$pos_exp"
    check "W=$W rna_reads total $r at least idxstats reads $rna_exp" "$(awk -v r="$r" -v e="$rna_exp" 'BEGIN { print (r >= e) ? "yes" : "no" }')" yes
done

if (( FAILS == 0 )); then
    log "ALL CHECKS PASSED; temporary files in $T can be deleted"
else
    log "$FAILS CHECK(S) FAILED; temporary files kept in $T"
    exit 1
fi
log "finished after $SECONDS s"
