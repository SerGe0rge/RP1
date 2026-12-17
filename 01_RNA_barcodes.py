'''Extract the barcodes of the target nuclei from the snRNA H5AD file.

Input: --h5ad, the Heart Cell Atlas v1 snRNA H5AD (only obs is read), and --config (section rna_barcodes: targets, exclude_states).
Output: <outdir>/<cell type>.txt (for example EC.txt), tab separated with a header line (sample, barcode); read by 03_RNA_bam.py.
There is one row per nucleus, sorted by sample and then barcode, and the barcode is the bare 16 bp sequence.
'''

from __future__ import annotations

import argparse
from pathlib import Path
import h5py
import numpy as np
import yaml
import pandas as pd

# Obs names look like <16 bp barcode>-1-<sample>.
OBS_NAME_PATTERN = r"^[ACGT]{16}-1-"

# Read one obs column. Categorical columns are stored as integer codes plus a list of categories.
def read_column(obs: h5py.Group, name:str) -> np.ndarray:
    item = obs[name]
    if isinstance(item, h5py.Group):
        codes = item["codes"][:]
        assert (codes >= 0).all(), f"obs column {name} has {int((codes < 0).sum())} missing values"
        categories = np.array([c.decode() for c in item["categories"][:]], dtype = object)
        return categories[codes]
    values = item[:]
    return np.array([v.decode() for v in values], dtype = object) if values.dtype.kind in "OS" else values

# Load the obs columns that are needed to pick the barcodes.
def load_obs(h5ad: Path) -> pd.DataFrame:
    with h5py.File(h5ad, "r") as f:
        obs = f["obs"]
        return pd.DataFrame({
            "obs_name": read_column(obs, obs.attrs.get("_index", "_index")),
            "sample": read_column(obs,"sample"),
            "label": read_column(obs,"cell_type_original"),
            "cell_state": read_column(obs,"cell_states"),
            "used": read_column(obs,"Used"),
            "suspension": read_column(obs,"suspension_type"),
        })


# Keep the target nuclei and write one row per nucleus.
def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--h5ad", type = Path, required = True)
    parser.add_argument("--config", type = Path, required = True, help = "repo config; this step reads its rna_barcodes section")
    parser.add_argument("--outdir", type = Path, required = True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())["rna_barcodes"]

    obs = load_obs(args.h5ad)
    counts = {"rows_in_h5ad": len(obs)}

    assert len(cfg["targets"]) == 1, f"config must name one target cell type, got {list(cfg['targets'])}"
    unknown = (set(cfg["targets"].values()) - set(obs["label"])) | (set(cfg["exclude_states"]) - set(obs["cell_state"]))
    assert not unknown, f"Config labels or states not in H5AD file: {sorted(unknown)}"
    assert obs["obs_name"].str.match(OBS_NAME_PATTERN).all(), "an obs name is not < 16 bp barcode>-1-<sample>"
    obs["barcode"] = obs["obs_name"].str.split("-").str[0]
    assert (obs["obs_name"].str.split("-", n = 2).str[2] == obs["sample"]).all(), "obs name suffix != sample"

    # Selection filters, applied in turn. The counts printed at the end follow the same order.
    obs = obs[(obs["suspension"] == "nucleus") & (obs["used"] == "Yes")]
    counts["qc_passed_nuclei"] = len(obs)
    label_to_type = {label: cell_type for cell_type, label in cfg["targets"].items()}
    obs = obs.assign(cell_type = obs["label"].map(label_to_type)).dropna(subset = ["cell_type"])
    counts["target_nuclei"] = len(obs)
    obs = obs[~obs["cell_state"].isin(cfg["exclude_states"])]
    counts["after_contamination_removed"] = len(obs)

    assert not obs.duplicated(["sample", "barcode"]).any(), "duplicate barcode within a sample"

    # One row per nucleus. The same barcode in two samples is two different nuclei.
    nuclei = obs[["sample", "barcode"]].sort_values(["sample", "barcode"])
    counts["samples"] = nuclei["sample"].nunique()

    args.outdir.mkdir(parents = True, exist_ok = True)
    cell_type = next(iter(cfg["targets"]))
    nuclei.to_csv(args.outdir / f"{cell_type}.txt", sep = "\t", index = False, lineterminator = "\n")


    # Print how many nuclei are left after each filter, so the numbers can be checked by eye.
    for name, n in counts.items():
        print(f"{name}\t{n}")

if __name__ == "__main__":
    main()
