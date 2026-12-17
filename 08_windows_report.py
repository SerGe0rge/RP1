#!/usr/bin/env python3
"""Windows report: help choose two coverage cut-offs and a window width.

Reads windows_<W>.tsv.gz (W = 1000, 2000, 5000, 10000) from --tables. Only windows with
flag == ok count. A window passes if rna_reads >= rna_cut * W / 1000 (reads per kb) and
atac_sum >= atac_cut * W (mean depth per base). Writes to --out: hist_<W>.png, grid.tsv and,
with --choose W,RNA,ATAC, per_chromosome_<W>.tsv.

Input: --tables directory with the 07 outputs windows_<W>.tsv.gz, for every W in --widths.
Output: the files above, plus publication figures, each as vector PDF and 300 dpi PNG:
histograms_<W>.pdf/.png (one width), histograms_all.pdf/.png (all widths) and grid_heatmap.pdf/.png.
Config section: windows_report (rna_per_kb, atac_mean, choose); widths from windows.widths.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

plt.switch_backend("Agg")

WIDTHS = (1000, 2000, 5000, 10000)

# Figure colours. Purple and light green come from the ColorBrewer PRGn scheme, which is designed to stay distinct
# under red-green colour blindness. The palette was checked for deuteranopia and protanopia separation and for contrast
# against white. The lighter PRGn green (#A6DBA0) failed the lightness and 3:1 contrast checks, so the fill uses the
# next darker step and is outlined in dark green.
RNA_COLOUR = "#762A83"          # PRGn purple: RNA panels and the windows passing heatmap (Purples ramp)
ATAC_FILL = "#7FBF7B"           # PRGn light green: ATAC histogram fill
ATAC_EDGE = "#1B7837"           # PRGn dark green: ATAC outline, 5.5:1 contrast on white
INK, MUTED = "#222222", "#666666"
DPI = 300                       # PNG resolution; the PDF is vector
MM = 1 / 25.4                   # inches per mm
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
    "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white", "savefig.facecolor": "white",
}


def passing(df: pd.DataFrame, width: int, rna_cut: float, atac_cut: float) -> pd.Series:
    """Boolean mask of the windows that are ok and meet both coverage cut-offs."""
    return (
        (df["flag"] == "ok")
        & (df["rna_reads"] >= rna_cut * width / 1000)
        & (df["atac_sum"] >= atac_cut * width)
    )


def share(count: int, total: float) -> float:
    """count / total, or NaN when there is nothing to divide by."""
    return count / total if total else float("nan")


def plot_hist(df: pd.DataFrame, width: int, path: Path) -> None:
    """Histograms of RNA reads per kb and ATAC mean depth per base for the ok windows."""
    ok = df[df["flag"] == "ok"]
    values = {
        "RNA Reads per kb": ok["rna_reads"] / (width / 1000),
        "ATAC Mean Depth per Base": ok["atac_sum"] / width,
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    fig.suptitle(f"Window width {width} bp, {len(ok):,} ok windows")
    for ax, (label, x) in zip(axes, values.items(), strict=True):
        ax.hist(np.log10(1 + x.to_numpy(dtype=float)), bins=60)
        ax.set_xlabel(f"log10(1 + {label})")
        ax.set_ylabel("windows")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_grid(
    tables: dict[int, pd.DataFrame], rna_cuts: list[float], atac_cuts: list[float]
) -> pd.DataFrame:
    """One row per width x RNA cut-off x ATAC cut-off."""
    rows = []
    for width, df in tables.items():
        ok_target = df.loc[df["flag"] == "ok", "target_sum"].sum()
        for rna_cut in rna_cuts:
            for atac_cut in atac_cuts:
                keep = passing(df, width, rna_cut, atac_cut)
                n = int(keep.sum())
                chrom = df.loc[keep, "chrom"]
                rows.append(
                    {
                        "width": width,
                        "rna_per_kb": rna_cut,
                        "atac_mean": atac_cut,
                        "windows_pass": n,
                        "junction_reads_kept": share(df.loc[keep, "target_sum"].sum(), ok_target),
                        "chr8_share": share(int((chrom == "chr8").sum()), n),
                        "chr9_share": share(int((chrom == "chr9").sum()), n),
                    }
                )
    return pd.DataFrame(rows)


# Publication figures. The functions above are kept as they were, so grid.tsv and hist_<W>.png do not change.
PANELS = {  # kind: (label with units, fill, edge, value per window from the table)
    "rna": ("RNA reads per kb", RNA_COLOUR, RNA_COLOUR, lambda ok, w: ok["rna_reads"] / (w / 1000)),
    "atac": ("ATAC mean depth per base", ATAC_FILL, ATAC_EDGE, lambda ok, w: ok["atac_sum"] / w),
}


def kb(width: int) -> str:
    """Format a width in bp as kb, for example 2000 gives '2 kb'."""
    return f"{width / 1000:g} kb"


def save_figure(fig: plt.Figure, stem: Path) -> None:
    """Write stem.pdf (vector) and stem.png (300 dpi) without time stamps, so reruns give the same files."""
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=DPI, metadata={"Software": None})
    plt.close(fig)


def draw_hist(ax: plt.Axes, x: np.ndarray, kind: str, cut: float | None, xlabel: bool = True) -> None:
    """Histogram of one measure for the ok windows on a log x axis, with zero windows counted in a note
    (log10 of 0 is undefined) and the chosen cut-off as a labelled dashed line."""
    label, fill, edge, _ = PANELS[kind]
    positive = x[x > 0]
    lo, hi = np.log10([positive.min(), positive.max()]) if len(positive) else (-1.0, 1.0)
    bins = np.logspace(lo, max(hi, lo + 1), 61)  # 60 bins, as plot_hist; one decade if all values are equal
    ax.hist(positive, bins=bins, histtype="stepfilled", facecolor=fill, edgecolor=edge, linewidth=0.6)
    ax.set_xscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylabel("Windows")
    if xlabel:
        ax.set_xlabel(f"{label} (log scale)")
    zeros = f"{len(x) - len(positive):,} windows at 0, not shown"
    if cut is None:
        ax.text(0.98, 0.97, zeros, transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=MUTED)
    else:
        above = float((x >= cut).mean())
        ax.axvline(cut, color=INK, linestyle="--", linewidth=0.8)
        right = above < 0.5  # text on the side of the line with fewer windows, so it stays clear of the bars
        ax.annotate(f"cut-off {cut:g}\n{above:.1%} of ok windows \u2265 cut-off\n{zeros}", (cut, 0.97),
                    xycoords=ax.get_xaxis_transform(), xytext=(4 if right else -4, 0), textcoords="offset points",
                    ha="left" if right else "right", va="top", fontsize=6.5, color=INK)


def plot_hist_pub(df: pd.DataFrame, width: int, cuts: dict, stem: Path) -> None:
    """RNA and ATAC histograms of the ok windows of one width, side by side."""
    ok = df[df["flag"] == "ok"]
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 65 * MM), layout="constrained")
        for ax, kind in zip(axes, PANELS, strict=True):
            draw_hist(ax, PANELS[kind][3](ok, width).to_numpy(dtype=float), kind, cuts.get(kind))
        fig.suptitle(f"{kb(width)} windows, n = {len(ok):,} ok windows", fontsize=9)
        save_figure(fig, stem)


def plot_hist_all(tables: dict[int, pd.DataFrame], cuts: dict, stem: Path) -> None:
    """All widths in one figure: a row per width, RNA left and ATAC right, x axes shared down each column."""
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(len(tables), 2, figsize=(180 * MM, 50 * MM * len(tables)), layout="constrained",
                                 sharex="col")
        for row, (width, df) in zip(np.atleast_2d(axes), tables.items(), strict=True):
            ok = df[df["flag"] == "ok"]
            for ax, kind in zip(row, PANELS, strict=True):
                draw_hist(ax, PANELS[kind][3](ok, width).to_numpy(dtype=float), kind, cuts.get(kind),
                          xlabel=width == list(tables)[-1])
            row[0].set_title(f"{kb(width)} windows, n = {len(ok):,} ok", loc="left", fontweight="bold")
        save_figure(fig, stem)


def short_count(n: float) -> str:
    """Shorten a count for the heatmap cells: 1234567 gives '1.23M', 456789 gives '457k', 45678 gives '45.7k', 512 gives '512'."""
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1e5 else f"{n / 1e3:.1f}k" if n >= 1e3 else f"{n:.0f}"


def plot_grid_heatmap(grid: pd.DataFrame, choose: tuple[int, float, float] | None, stem: Path) -> None:
    """Cut-off grid as annotated heatmaps: windows passing (top row) and share of junction reads kept (bottom row),
    one column per width; the chosen width and cut-offs are outlined."""
    widths = sorted(grid["width"].unique())
    rows = {
        "windows_pass": ("Windows passing\n(log colour scale)", "Purples", LogNorm(max(1, grid["windows_pass"][grid["windows_pass"] > 0].min()),
                                                               grid["windows_pass"].max()), short_count),
        "junction_reads_kept": ("Share of junction reads kept", "Greens", Normalize(0, 1), lambda v: f"{v:.2f}"),
    }
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(2, len(widths), figsize=(180 * MM, 95 * MM), layout="constrained", squeeze=False)
        for r, (column, (title, cmap, norm, fmt)) in enumerate(rows.items()):
            for c, width in enumerate(widths):
                ax, sub = axes[r, c], grid[grid["width"] == width]
                table = sub.pivot(index="rna_per_kb", columns="atac_mean", values=column)
                image = ax.imshow(table.to_numpy(dtype=float), cmap=cmap, norm=norm, origin="lower", aspect="auto")
                for (i, j), v in np.ndenumerate(table.to_numpy(dtype=float)):
                    rgb = mpl.colormaps[cmap](norm(v))[:3] if v > 0 or column != "windows_pass" else (1, 1, 1)
                    dark = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < 0.45
                    ax.text(j, i, "NaN" if np.isnan(v) else fmt(v), ha="center", va="center", fontsize=6,
                            color="white" if dark else INK)
                ax.set_xticks(range(table.shape[1]), [f"{v:g}" for v in table.columns])
                ax.set_yticks(range(table.shape[0]), [f"{v:g}" for v in table.index])
                ax.tick_params(length=0)
                for side in ax.spines.values():
                    side.set_visible(False)
                chosen = choose is not None and choose[0] == width
                if r == 0:
                    ax.set_title(kb(width) + (" (chosen)" if chosen else ""), fontweight="bold" if chosen else "normal")
                if r == 1:
                    ax.set_xlabel("ATAC mean depth per base")
                if c == 0:
                    ax.set_ylabel("RNA reads per kb")
                if chosen and choose[1] in table.index and choose[2] in table.columns:
                    i, j = list(table.index).index(choose[1]), list(table.columns).index(choose[2])
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=1.6, clip_on=False))
            fig.colorbar(image, ax=axes[r, :], label=title, shrink=0.9, pad=0.01)
        save_figure(fig, stem)


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", required=True, type=Path, help="directory with windows_<W>.tsv.gz")
    ap.add_argument("--out", required=True, type=Path, help="output directory (created)")
    ap.add_argument("--rna-per-kb", default="0,2,5,10", help="RNA cut-offs, reads per kb")
    ap.add_argument("--atac-mean", default="0,1,2,5", help="ATAC cut-offs, mean depth per base")
    ap.add_argument("--choose", help="W,RNA,ATAC: also write per_chromosome_<W>.tsv")
    ap.add_argument("--widths", default=",".join(map(str, WIDTHS)), help="window widths (config windows.widths)")
    args = ap.parse_args()

    rna_cuts = [float(c) for c in args.rna_per_kb.split(",")]
    atac_cuts = [float(c) for c in args.atac_mean.split(",")]
    tables = {
        w: pd.read_csv(args.tables / f"windows_{w}.tsv.gz", sep="\t", dtype={"chrom": str})
        for w in (int(c) for c in args.widths.split(","))
    }
    args.out.mkdir(parents=True, exist_ok=True)

    for width, df in tables.items():
        plot_hist(df, width, args.out / f"hist_{width}.png")
    grid = make_grid(tables, rna_cuts, atac_cuts)
    grid.to_csv(args.out / "grid.tsv", sep="\t", index=False, float_format="%.6g", na_rep="NaN")

    # Publication figures; the chosen cut-offs are drawn as lines and, if not already in the lists, added to the
    # heatmap only (grid.tsv keeps the requested lists)
    choose = None
    if args.choose:
        w, rna_cut, atac_cut = args.choose.split(",")
        choose = (int(w), float(rna_cut), float(atac_cut))
    cuts = {"rna": choose[1], "atac": choose[2]} if choose else {}
    for width, df in tables.items():
        plot_hist_pub(df, width, cuts, args.out / f"histograms_{width}")
    plot_hist_all(tables, cuts, args.out / "histograms_all")
    heat = grid if not choose else make_grid(tables, sorted({*rna_cuts, choose[1]}), sorted({*atac_cuts, choose[2]}))
    plot_grid_heatmap(heat, choose, args.out / "grid_heatmap")

    if args.choose:
        w, rna_cut, atac_cut = args.choose.split(",")
        df = tables[int(w)]
        keep = passing(df, int(w), float(rna_cut), float(atac_cut))
        counts = df.assign(windows_pass=keep).groupby("chrom", sort=False)["windows_pass"].sum()
        counts.reset_index().to_csv(args.out / f"per_chromosome_{w}.tsv", sep="\t", index=False)

    print(f"wrote outputs to {args.out}")


if __name__ == "__main__":
    main()
