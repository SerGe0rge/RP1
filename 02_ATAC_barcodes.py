'''Extract the barcodes of the target nuclei from the snATAC H5AD file.

Input: --h5ad, the Heart Cell Atlas v2 snATAC H5AD (only obs is read), and --config (section atac_barcodes: targets, exclude_states, regions).
Output: <outdir>/<cell type>.txt (for example EC.txt), tab separated with a header line (library, barcode); read by 04_ATAC_fragments.py.
There is one row per nucleus, sorted by library and then barcode, and the barcode is the bare 16 bp sequence.
'''

from __future__ import annotations

import argparse
from pathlib import Path
import h5py
import numpy as np
import yaml
import pandas as pd

# Obs names look like <library>_<16 bp barcode>-1.
OBS_NAME_PATTERN = r"_[ACGT]{16}-1$"

# Read one obs column. This H5AD uses the old layout: categorical columns are integer codes, with the
# category list in a separate dataset that the column's "categories" attribute points to.
def read_column(obs: h5py.Group, name:str) -> np.ndarray:
   item = obs[name]
   values = item[:]
   if "categories" in item.attrs:
       categories = np.array([c.decode() for c in obs.file[item.attrs["categories"]][:]], dtype = object)
       assert ((values >= 0) & (values < len(categories))).all(), f"obs column {name} has codes outside its categories"
       return categories[values]
   return np.array([v.decode() for v in values], dtype = object) if values.dtype.kind in "OS" else values

# Load the obs columns that are needed to pick the barcodes.
def load_obs(h5ad: Path) -> pd.DataFrame:
   with h5py.File(h5ad, "r") as f:
       obs = f["obs"]
       return pd.DataFrame({
           "obs_name": read_column(obs, obs.attrs.get("_index", "_index")),
           "library": read_column(obs,"combinedID"),
           "label": read_column(obs,"cell_type"),
           "cell_state": read_column(obs,"cell_state"),
           "region": read_column(obs,"region"),
       })


# Keep the target nuclei and write one row per nucleus (library, barcode).
def main() -> None:
   parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
   parser.add_argument("--h5ad", type = Path, required = True)
   parser.add_argument("--config", type = Path, required = True, help = "repo config; this step reads its atac_barcodes section")
   parser.add_argument("--outdir", type = Path, required = True)
   args = parser.parse_args()
   cfg = yaml.safe_load(args.config.read_text())["atac_barcodes"]

   obs = load_obs(args.h5ad)
   counts = {"rows_in_h5ad": len(obs)}

   # One cell type per run, because the output file is named after it (EC gives EC.txt).
   assert len(cfg["targets"]) == 1, f"config must name one target cell type, got {list(cfg['targets'])}"
   unknown = ((set(cfg["targets"].values()) - set(obs["label"])) | (set(cfg["exclude_states"]) - set(obs["cell_state"]))
              | (set(cfg["regions"]) - set(obs["region"])))
   assert not unknown, f"Config labels, states or regions not in H5AD file: {sorted(unknown)}"
   assert obs["obs_name"].str.contains(OBS_NAME_PATTERN).all(), "an obs name is not <library>_<16 bp barcode>-1"
   assert (obs["obs_name"].str.rsplit("_", n = 1).str[0] == obs["library"]).all(), "obs name prefix != library"
   obs["barcode"] = obs["obs_name"].str.rsplit("_", n = 1).str[1].str.split("-").str[0]

   # Selection filters, applied in turn. The counts printed at the end follow the same order.
   label_to_type = {label: cell_type for cell_type, label in cfg["targets"].items()}
   obs = obs.assign(cell_type = obs["label"].map(label_to_type)).dropna(subset = ["cell_type"])
   counts["target_nuclei"] = len(obs)
   obs = obs[~obs["cell_state"].isin(cfg["exclude_states"])]
   counts["after_contamination_removed"] = len(obs)
   obs = obs[obs["region"].isin(cfg["regions"])]
   counts["after_region_filter"] = len(obs)

   assert not obs.duplicated(["library", "barcode"]).any(), "duplicate barcode within a library"

   # One row per nucleus. The same barcode in two libraries is two different nuclei, so it is never merged.
   nuclei = obs[["library", "barcode"]].sort_values(["library", "barcode"])
   counts["libraries"] = nuclei["library"].nunique()

   args.outdir.mkdir(parents = True, exist_ok = True)
   cell_type = next(iter(cfg["targets"]))
   nuclei.to_csv(args.outdir / f"{cell_type}.txt", sep = "\t", index = False, lineterminator = "\n")


   # Print how many nuclei are left after each filter, so the numbers can be checked by eye.
   for name, n in counts.items():
       print(f"{name}\t{n}")

if __name__ == "__main__":
   main()
