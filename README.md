# scCNN preprocessing pipeline

A [Snakemake](https://snakemake.readthedocs.io) workflow that turns single-nucleus RNA and ATAC data from the adult
human heart into per-base training instances for scCNN, a convolutional neural network that predicts splice sites from
DNA sequence and chromatin accessibility. It belongs to RP1, a project that aims to identify and prioritise causal
splice variants relevant to cardiovascular disease.

The pipeline takes endothelial cell (EC) nuclei from two public Heart Cell Atlas datasets and writes one Parquet file per
1 Mb chunk of the genome, each holding the reference base, ATAC fragment depth, four splice-site channels, a blacklist
flag and a loss mask. RNA and ATAC come from different nuclei, so they are paired by cell type, not by cell.

## Contents

1. [Workflow](#workflow)
2. [Installation](#installation)
3. [Input data](#input-data)
4. [Configuration](#configuration)
5. [Running the pipeline](#running-the-pipeline)
6. [Outputs](#outputs)
7. [Choosing the window width and cut-offs](#choosing-the-window-width-and-cut-offs)
8. [Training](#training)
9. [Limitations](#limitations)
10. [Repository structure](#repository-structure)
11. [References](#references)


## Workflow

![Pre-processing pipeline and final model architecture](Figure1A_Methods_Report.png)

The RNA lane (purple) selects EC reads and extracts splice junctions. The ATAC lane (orange) selects EC fragments and
computes per-base coverage. The shared steps (green) bring both together: step 07 counts reads, depth and splice sites
in windows, step 09 builds the per-base table, and step 10 pads it into fixed-size training instances. Step 08 only
reports and does not feed a later step.

| No. | Script | What it does | Main inputs | Outputs (under `results/`) |
|---|---|---|---|---|
| 00 | `00_reference.sh` | Downloads and checks the GENCODE r32 FASTA and GTF and the ENCODE blacklist v2 | URLs and md5 sums in the config | `reference/`: FASTA (and .fai), GTF, `GRCh38.chrom.sizes`, blacklist BED |
| 01 | `01_RNA_barcodes.py` | Lists EC nuclei barcodes from the v1 H5AD obs table | RNA H5AD | `01_RNA_barcodes/EC.txt` |
| 02 | `02_ATAC_barcodes.py` | Lists EC nuclei barcodes from the v2 ATAC H5AD obs table | ATAC H5AD | `02_ATAC_barcodes/EC.txt` |
| 03 | `03_RNA_bam.py` | Keeps the EC reads of each sample BAM, sets the read group and merges | `RNA_samples.tsv`, BAMs, step 01 | `03_RNA_bam/EC_RNA.bam` (and .bai, per-sample parts) |
| 04 | `04_ATAC_fragments.py` | Keeps the EC fragments of each library, then sorts, compresses and indexes them | `fragments.tar`, step 02 | `04_ATAC_fragments/EC_ATAC_FRAGS.tsv.gz` (and .tbi) |
| 05 | `05_RNA_junctions.sh` | Keeps unique primary reads and extracts splice junctions with regtools | steps 03 and 00 | `05_RNA_junctions/RNA_unique.bam`, `junctions.tsv` |
| 06 | `06_ATAC_coverage.sh` | Computes per-base fragment coverage over the whole genome | steps 04 and 00 | `06_ATAC_coverage/ATAC_coverage.tsv.gz` (and .tbi) |
| 07 | `07_windows.sh` | Counts RNA reads, ATAC depth and splice sites per window at four widths | steps 05, 04 and 00 | `07_windows/windows_<W>.tsv.gz` |
| 08 | `08_windows_report.py` | Draws tables and figures for choosing the window width and depth cut-offs | step 07 | `08_windows_report/` (grid.tsv, figures) |
| 09 | `09_chunks.py` | Builds the per-base table in 1 Mb chunks | steps 00, 05, 06 and 07 | `09_chunks/chunks.parquet`, `chunks.tsv`, `windows_2000.tsv` |
| 10 | `10_training_instances.py` | Pads each chunk to 1 Mb and adds the loss mask | step 09 | `10_training_instances/*.parquet`, `index.tsv` |

Step 07 does not read the step 06 track: it sums ATAC overlap straight from the fragments. Each script's header
describes its arguments, and `python scripts/<script> --help` prints them.

## Installation

The pipeline needs Linux or macOS and [mamba](https://mamba.readthedocs.io) (for example from Miniforge). One
environment holds every tool: Python 3.12, pandas, numpy, h5py, pyarrow, matplotlib, samtools, htslib, bedtools,
regtools and Snakemake. The versions are pinned in `environment.yml`.

1. Clone the repository and change into it.
2. Create the environment: `mamba env create -f environment.yml`
3. Activate it: `conda activate scCNN_pipeline`

Run Snakemake inside this environment. Do not use `--use-conda`.

## Input data

Paths are set in the `paths` section of `config/config.yaml`. The defaults expect the files under `data/`.

| Input | Source | Notes |
|---|---|---|
| RNA H5AD (`LitSeq.h5ad`) | CELLxGENE copy of the Heart Cell Atlas v1 global object (collection b52eb423-5d0d-4645-b217-e1c6d38b2e72) | md5 in the config. Only the `obs` table is read. |
| ATAC H5AD (`Adult_Peaks.h5ad`) | <https://cellgeni.cog.sanger.ac.uk/heartcellatlas/v2/Adult_Peaks.h5ad> | md5 in the config. |
| ATAC fragments (`fragments.tar`) | <https://cellgeni.cog.sanger.ac.uk/heartcellatlas/v2/fragments.tar> | Cell Ranger ARC fragments, one member per library. Record its md5 after download. |
| RNA BAMs | HCA Data Portal project `hca-cells-of-adult-human-heart-sn-rna-seq` | One BAM per sample (HCA Optimus reprocessing). Each BAM is named by a bundle UUID, so the BAM to sample map comes from the portal file manifest. |
| `config/RNA_samples.tsv` | Written by you from the manifest | Columns: sample, BAM path, include, reason. Edit the paths for your machine. |
| Reference | Downloaded by step 00 | GENCODE release 32 primary assembly (GRCh38) and ENCODE hg38 blacklist v2. |

The ATAC fragments were produced with a reference matching GENCODE release 32, which is why that release is used here.

## Configuration

Every value the scripts use is in `config/config.yaml`, with its source in a comment. Snakemake passes each section to
its step as command-line arguments. The values that most often need attention:

| Key | Default | Meaning |
|---|---|---|
| `rna_barcodes.exclude_states`, `atac_barcodes.exclude_states` | contamination states plus EC7 | Cell states dropped so that only vascular endothelial cells remain (3,935 RNA and 1,239 ATAC nuclei removed with EC7). |
| `windows.widths` | 1000, 2000, 5000, 10000 | Window widths counted in step 07. |
| `windows.flank` | 40 | Bases on each side of a window that must stay on the chromosome. |
| `chunks.width` | 2000 | Window width used to select training tiles. |
| `chunks.rna_per_kb`, `chunks.atac_mean` | 10, 0.5 | A window trains if it has at least this many RNA reads per kb and this mean ATAC depth per base. |
| `chunks.val_chrom`, `chunks.test_chrom` | chr8, chr9 | Validation and test chromosomes, recorded for each chunk in `chunks.tsv`. All other chromosomes are for training. |
| `training_instances.size` | 1000000 | Rows per training instance. |

To override values for one run without editing the file, pass a second config: `--configfile my_paths.yaml`. It is merged
over `config.yaml`.

## Running the pipeline

Snakemake reads the `Snakefile`, where each rule names a step's input files, output files and command. Given a target
(by default `rule all`: the step 10 folder and the step 08 report), it works backwards to find which steps are needed.
It reruns only the steps whose outputs are missing or older than their inputs, or whose rule, parameters or config
values changed. Each step's script is an input of its rule, so editing a script reruns that step and everything
downstream, and nothing else.

Two config values change no output and so rerun nothing: `atac_fragments.sort_mem` (the sort buffer) and
`rna_junctions.qc_chrom` (a quality-control line in the log). The description keys `reference.fasta`, `.gtf` and
`.blacklist` also rerun nothing.

1. Check the plan with a dry run: `snakemake -n`
2. Run one job at a time: `snakemake --profile profiles/local`
3. Stop after a step with `--until <rule>` (for example `--until windows`), or name a rule to run just that rule and what
   it needs (for example `snakemake atac_barcodes`).

A profile stores the command-line options for one machine. `profiles/local` runs one job at a time on one core, so
memory-hungry steps never overlap. Logs are written to `logs/<NN>_<step>.log`.

You can also run any step by hand. Copy its command from `snakemake -n -p` or from the script header.

## Outputs

Everything is written under `results/<NN>_<step>/` and kept, with no intermediate deleted. Steps 01 and 02 also write
`config_used.yaml`, the config section they ran with. The final products are `results/10_training_instances/` (3,044
Parquet files of 1,000,000 rows each, genome-wide, plus `index.tsv`) and the step 08 report. Before step 10 reruns,
Snakemake empties its output folder, so files from an earlier run cannot remain beside the new ones.


Each chunk never crosses a chromosome boundary, so the last chunk of every chromosome is shorter than 1 Mb and is padded.
One training instance is one Parquet file named `<chrom>_window<k>.parquet`, with a single row group of 1,000,000 rows
and these columns:

| Column | Type | Meaning |
|---|---|---|
| `chrom` | string | Chromosome name. |
| `pos` | int32 | 1-based position. |
| `base` | string | Reference base (A, C, G, T or N). Padding rows are N. |
| `atac` | float32 | log(1 + ATAC fragment depth) at the base. |
| `donor_plus`, `acceptor_plus`, `donor_minus`, `acceptor_minus` | float32 | log(1 + junction reads) whose donor or acceptor site falls on the base, for each strand. |
| `blacklist` | bool | True inside an ENCODE blacklist v2 region. |
| `padding` | bool | True for rows added to reach 1,000,000. |
| `loss_mask` | bool | True inside the 2 kb tiles that pass the depth cut-offs. The loss is computed only there. |

`index.tsv` lists every file with its chromosome, start, end, number of tiles, real bases and whether it was kept (it has
at least one tile). The padded values are zero for depth and counts, N for the base and false for the blacklist.

## Choosing the window width and cut-offs

Step 08 counts how many windows survive each pair of cut-offs at four widths, and how many splice-junction reads those
windows keep. The defaults in the config come from this report: 2 kb windows with at least 10 RNA reads per kb and a mean
ATAC depth of at least 0.5. At that setting 430,000 windows pass and they keep 97% of the junction reads.

## Training

`training/train_probe_final.py` trains the network on the instances written by step 10. It is separate from the Snakemake
workflow, which ends at step 10, and it has its own environment, which pins TensorFlow, Keras and the data packages it
uses (`mamba env create -f training/environment.yml`). Full 1 Mb instances are memory heavy, so training needs a
GPU with a large memory.

**Model.** The network is a dilated residual CNN with two branches. A DNA branch of 12 convolutional layers (256 filters,
kernel size 21 in the first layer and 3 after it, dilation doubling from 1 to 2,048) reads the one-hot sequence. An ATAC
branch of 12 dilated layers (64 filters) reads the accessibility track, and its features scale and shift the normalised
DNA features in every residual block. The scale and shift layers start at zero, so the untrained model uses sequence only.
A final 1x1 convolution with a softplus gives four non-negative outputs per base, one for each splice-site channel. Each
output base sees 8,209 bp of sequence (+/-4,104 bp) and 8,197 bp of ATAC (+/-4,098 bp). A variant can therefore change a
prediction only within about 4.1 kb, and only through the sequence branch, because accessibility is a measured input.

**Inputs and targets.** ATAC depth is read as stored (log(1 + fragments)), with bases at or below one fragment set to zero.
Junction counts are recovered with `expm1` and transformed as (reads / 2)^0.75, with a soft clip above 10, and the network
predicts on that scale.

**Loss.** The loss is a Poisson loss on the total of each channel in each of 8 segments per instance, plus 10 times a
multinomial loss on where within the segment the reads fall. Blacklisted bases, padding, N bases and the first and last
4,104 bp of every instance are left out of the loss. The script builds this mask itself and does not read the `loss_mask`
column.

**Training set-up.** Chromosome 8 is the validation set, chromosome 9 the test set and every other chromosome trains the
model. The script trains and validates only, so chromosome 9 stays untouched.

| Setting | Value |
|---|---|
| Batch | One 1 Mb instance per step |
| Augmentation | Reverse complement with probability 0.5, swapping the strands |
| Optimiser | AdamW, weight decay 0.05, peak learning rate 0.001 |
| Schedule | 1,000 warm-up steps, then cosine decay to zero at epoch 30 |
| Averaging | Exponential moving average of the weights (momentum 0.999), used for validation and saved |
| Regularisation | Spatial dropout 0.1 in each residual branch |
| Stopping | Validation loss, patience 10 epochs |
| Seed | 9 |

**Running it.** The defaults for `--instances` and `--out` are placeholder paths, so pass both:

```bash
python training/train_probe_final.py --instances results/10_training_instances --out results/training_run
```

| Option | Meaning |
|---|---|
| `--instances` | Folder holding the step 10 Parquet files and `index.tsv` |
| `--out` | Output folder |
| `--dropout` | Spatial dropout rate in each residual branch (default 0.1) |
| `--clipnorm` | Global gradient clipping norm (default off) |
| `--no-atac` | Set the ATAC input to zero everywhere, giving a DNA-only model with the same network, seed and schedule |
| `--site-mask` | Header-less tab-separated file with the columns `chrom`, `pos` (1-based), `channel` and `reads`. Bases listed there leave the loss for that channel. The pipeline does not produce this file |
| `--probe N` | Run N training steps, print time, loss and gradient norm, then stop |
| `--crop N` | With `--probe`, use only N bases around the busiest base, so the test fits on a CPU |

The output folder receives `history.csv` (loss and metrics for every epoch), `norms.csv` (the size of the kernels in each
part of the network after every epoch) and `best.keras` (the weights with the lowest validation loss).

## Limitations

RNA and ATAC come from different nuclei and are paired by cell type only, not by cell or donor.
The data come from healthy donor hearts. Conclusions about coronary artery disease from a model trained on them should say so.

## References

1. Litviňuková M, Talavera-López C, Maatz H, et al. Cells of the adult human heart. Nature. 2020;588(7838):466-472.
  (https://doi.org/10.1038/s41586-020-2797-4). 
2. Kanemaru K, Cranley J, Muraro D, et al. Spatially resolved multiomics of human cardiac niches. Nature.
   2023;619(7971):801-810. (https://doi.org/10.1038/s41586-025-08886-3)).
3. Amemiya HM, Kundaje A, Boyle AP. The ENCODE blacklist: identification of problematic regions of the genome. Sci Rep.
   2019;9(1):9354. (https://doi.org/10.1038/s41598-019-45839-z).
