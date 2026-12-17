# Step 05 check: reads junctions.tsv (file 1) and SAM lines (stdin), and counts the spliced reads whose mapped strand
# equals the junction strand.
# Run as: samtools view RNA_unique.bam chr21 | awk -F'\t' -f 05_read_strand.awk junctions.tsv -
FILENAME == ARGV[1] { j[$1 ":" $2 ":" $3] = $4; next }
$6 ~ /N/ {
    pos = $4; cig = $6; rs = (int($2 / 16) % 2) ? "-" : "+"   # flag 16 = reverse strand
    while (match(cig, /^[0-9]+[MIDNSHP=X]/)) {
        len = substr(cig, 1, RLENGTH - 1) + 0; op = substr(cig, RLENGTH, 1); cig = substr(cig, RLENGTH + 1)
        if (op == "N") { k = $3 ":" pos ":" (pos + len - 1); if (k in j) { n++; if (j[k] == rs) a++ } }
        if (op ~ /[MDN=X]/) pos += len   # only these operations move along the reference
    }
}
END { printf "read-junction pairs %d, read strand = junction strand %d (%.1f%%)\n", n, a, (n ? 100 * a / n : 0) }
