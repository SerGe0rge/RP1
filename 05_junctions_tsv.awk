# Step 05: join the regtools BED12 (file 1) and the annotate table (file 2) into junctions.tsv.
# Only canonical motifs on the + or - strand are kept.
# Run as: awk -F'\t' -v OFS='\t' -f 05_junctions_tsv.awk junctions_raw.bed junctions_annot.tsv > junctions.tsv
# File 1 is recognised by name rather than by FNR == NR, because that test is also true for file 2 when file 1 is empty
# (no junctions).
FILENAME == ARGV[1] { split($11, b, ","); s[$4] = $2 + b[1] + 1; e[$4] = $3 - b[2]; next }   # 1-based first and last intron base
FNR == 1  { for (i = 1; i <= NF; i++) c[$i] = i; print "chrom", "intron_start", "intron_end", "strand", "reads", "motif", "anchor"; next }
($(c["strand"]) == "+" || $(c["strand"]) == "-") && $(c["splice_site"]) ~ /^(GT-AG|GC-AG|AT-AC)$/ {
    n = $(c["name"]); print $(c["chrom"]), s[n], e[n], $(c["strand"]), $(c["score"]), $(c["splice_site"]), $(c["anchor"]) }
