"""
Random vs DMRG initialization: comparison figures from the saved JSON results
(no computation). Reads two result folders written by qcmps_sweeps.py, one
run with --init random (default) and one with --init dmrg.

  python compare_inits.py
  python compare_inits.py --layers 2 --random-dir results --dmrg-dir results_dmrg

Figures (in --plots-dir):
  compare_init_overview.png     error vs D, rows AU / LU, columns OVERVIEW_MODELS
  compare_init_<model>.png      error vs D for one model, AU and LU side by side
  compare_init_optimizers.png   final error of every optimizer, random vs DMRG
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from qcmps_sweeps import FLOOR, GRID, INK, INK_MUTED, SERIES, _style

RANDOM_DIR = "results ucloud"
DMRG_DIR = "plots results drmg init/results init"
PLOTS_DIR = "plots results drmg init/plots compare"
LAYERS = 3                                   # number of layers shown in the error-vs-D plots
OVERVIEW_MODELS = ["tfim", "heisenberg_xxz", "fermi_hubbard", "h4"]
OPTIMIZER_MODELS = [("tfim", "LU"), ("heisenberg_xxz", "AU"), ("fermi_hubbard", "AU"),
                    ("h2", "LU")]
MODELS = ["tfim", "mixed_field_ising", "heisenberg_xxz", "j1j2_heisenberg",
          "fermi_hubbard", "h2", "h2_stretched", "h4"]
NAMES = {"tfim": "TFIM", "mixed_field_ising": "Mixed-field Ising",
         "heisenberg_xxz": "Heisenberg XXZ", "j1j2_heisenberg": "J1-J2 Heisenberg",
         "fermi_hubbard": "Fermi-Hubbard", "h2": "H2", "h2_stretched": "H2 (stretched)",
         "h4": "H4 chain"}

C_DMRG, C_RANDOM = SERIES[0], SERIES[1]     # categorical slots 1 and 2


def _load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _sweep(folder, model, entangler, init):
    end = "_init-dmrg" if init == "dmrg" else ""
    return _load(os.path.join(folder, f"sweep_{model}_{entangler}_L_BFGS_B_exact{end}.json"))


def _optimizers(folder, model, entangler, init):
    end = "_init-dmrg" if init == "dmrg" else ""
    return _load(os.path.join(folder, f"optimizers_{model}_{entangler}_exact{end}.json"))


def _curve(data, layers):
    """(D values, best error) at the given number of layers."""
    if data is None:
        return [], []
    rs = sorted((r for r in data["grid"] if r["n_layers"] == layers),
                key=lambda r: r["bond_dim"])
    return ([r["bond_dim"] for r in rs], [max(r["error"], FLOOR) for r in rs])


def _panel(ax, model, entangler, args, title=None):
    rnd = _sweep(args.random_dir, model, entangler, "random")
    dmrg = _sweep(args.dmrg_dir, model, entangler, "dmrg")
    ref_src = dmrg or rnd
    if ref_src is None:
        ax.set_visible(False)
        return
    ref = {int(D): e for D, e in ref_src["best_mps_error"].items()}
    dims = sorted(ref)
    ax.plot(dims, [max(ref[D], FLOOR) for D in dims], color=INK_MUTED, linewidth=1.5,
            linestyle="--", marker="_", markersize=10, zorder=1)
    x, y = _curve(rnd, args.layers)
    ax.plot(x, y, color=C_RANDOM, linewidth=1.8, linestyle=":", marker="o", markersize=7,
            markerfacecolor="#fcfcfb", markeredgewidth=1.5, zorder=2)
    x, y = _curve(dmrg, args.layers)
    ax.plot(x, y, color=C_DMRG, linewidth=2, marker="o", markersize=7, zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_xticks(dims, [str(D) for D in dims])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    _style(ax, "bond dimension D", "energy error (VQE − exact)",
           title or f"{NAMES.get(model, model)}, {entangler}")


def _legend_handles():
    return [
        Line2D([], [], color=C_DMRG, linewidth=2, marker="o", markersize=7,
               label="VQE, DMRG start"),
        Line2D([], [], color=C_RANDOM, linewidth=1.8, linestyle=":", marker="o",
               markersize=7, markerfacecolor="#fcfcfb", markeredgewidth=1.5,
               label="VQE, random start (best of 3 seeds)"),
        Line2D([], [], color=INK_MUTED, linewidth=1.5, linestyle="--",
               label="best possible MPS with that D (DMRG; exact = drawn at 1e-12)"),
    ]


def _finish(fig, title, path, legend_y=0.0):
    fig.suptitle(title, fontsize=13, fontweight="bold", color=INK)
    fig.legend(handles=_legend_handles(), loc="lower center", ncol=3, frameon=False,
               labelcolor=INK, fontsize=10, bbox_to_anchor=(0.5, legend_y))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"plot saved to {path}")


def plot_overview(args):
    n = len(OVERVIEW_MODELS)
    fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 8.4), facecolor="#fcfcfb",
                             sharex=False)
    for row, entangler in enumerate(["AU", "LU"]):
        for col, model in enumerate(OVERVIEW_MODELS):
            ax = axes[row, col]
            ax.set_facecolor("#fcfcfb")
            _panel(ax, model, entangler, args)
            if col:
                ax.set_ylabel("")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    _finish(fig, f"Random vs DMRG start: error vs bond dimension ({args.layers} layers, N_orb = 8)",
            os.path.join(args.plots_dir, "compare_init_overview.png"))


def plot_model(model, args):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), facecolor="#fcfcfb")
    for ax, entangler in zip(axes, ["AU", "LU"]):
        ax.set_facecolor("#fcfcfb")
        _panel(ax, model, entangler, args, title=entangler)
    axes[1].set_ylabel("")
    fig.tight_layout(rect=(0, 0.1, 1, 0.92))
    _finish(fig, f"{NAMES.get(model, model)}: random vs DMRG start ({args.layers} layers)",
            os.path.join(args.plots_dir, f"compare_init_{model}.png"))


def plot_optimizers(args):
    """Final error of every optimizer, random start (hollow) -> DMRG start (filled)."""
    n = len(OPTIMIZER_MODELS)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 5.2), facecolor="#fcfcfb")
    for ax, (model, entangler) in zip(np.atleast_1d(axes), OPTIMIZER_MODELS):
        ax.set_facecolor("#fcfcfb")
        rnd = _optimizers(args.random_dir, model, entangler, "random")
        dmrg = _optimizers(args.dmrg_dir, model, entangler, "dmrg")
        if rnd is None or dmrg is None:
            ax.set_visible(False)
            continue
        e_rnd = {r["optimizer"]: r["error"] for r in rnd["results"]}
        e_dmrg = {r["optimizer"]: r["error"] for r in dmrg["results"]}
        opts = [o for o in e_dmrg if o in e_rnd]
        for i, o in enumerate(opts):
            a, b = max(e_rnd[o], FLOOR), max(e_dmrg[o], FLOOR)
            ax.plot([i, i], [a, b], color=GRID, linewidth=2, zorder=1)
            ax.scatter([i], [a], s=55, color="#fcfcfb", edgecolor=C_RANDOM,
                       linewidth=1.5, zorder=2)
            ax.scatter([i], [b], s=55, color=C_DMRG, zorder=3)
        ref = dmrg["best_mps_error"]
        if ref is not None and ref > FLOOR:
            ax.axhline(ref, color=INK_MUTED, linewidth=1.5, linestyle="--", zorder=0)
        ax.set_xticks(range(len(opts)))
        ax.set_xticklabels([o.replace("_", "-") for o in opts], rotation=35, ha="right")
        r0 = dmrg["results"][0]
        _style(ax, "", "energy error (VQE − exact)",
               f"{NAMES.get(model, model)}, {entangler} (D = {r0['bond_dim']}, "
               f"{r0['n_layers']} layers)")
    for ax in np.atleast_1d(axes)[1:]:
        ax.set_ylabel("")
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    fig.suptitle("Optimizers: random start vs DMRG start", fontsize=13,
                 fontweight="bold", color=INK)
    handles = [
        Line2D([], [], color="none", marker="o", markersize=8, markeredgecolor=C_RANDOM,
               markeredgewidth=1.5, label="random start (best of 3 seeds)"),
        Line2D([], [], color="none", marker="o", markersize=8, markerfacecolor=C_DMRG,
               markeredgecolor=C_DMRG, label="DMRG start"),
        Line2D([], [], color=INK_MUTED, linewidth=1.5, linestyle="--",
               label="best possible MPS with that D (DMRG)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               labelcolor=INK, fontsize=10)
    path = os.path.join(args.plots_dir, "compare_init_optimizers.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"plot saved to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--random-dir", default=RANDOM_DIR)
    parser.add_argument("--dmrg-dir", default=DMRG_DIR)
    parser.add_argument("--plots-dir", default=PLOTS_DIR)
    parser.add_argument("--layers", type=int, default=LAYERS)
    args = parser.parse_args()
    os.makedirs(args.plots_dir, exist_ok=True)
    plot_overview(args)
    for model in MODELS:
        plot_model(model, args)
    plot_optimizers(args)


if __name__ == "__main__":
    main()
