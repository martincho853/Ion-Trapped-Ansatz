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
  compare_init_d_needed.png     error vs D of several molecules (--d-needed-models)

Errors below EXACT (1e-10) are drawn as triangles on an 'exact' row at the
bottom of the axis.
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from qcmps_sweeps import GRID, INK, INK_MUTED, SERIES, _chem_acc, _chem_acc_handle, _style

RANDOM_DIR = "simulation_results/1_random_start_8_models/results"
DMRG_DIR = "simulation_results/2_dmrg_start_8_models/results"
PLOTS_DIR = "simulation_results/comparisons"
LAYERS = 3                                   # number of layers shown in the error-vs-D plots
OVERVIEW_MODELS = ["tfim", "heisenberg_xxz", "fermi_hubbard", "h4"]
OPTIMIZER_MODELS = [("tfim", "LU"), ("heisenberg_xxz", "AU"), ("fermi_hubbard", "AU"),
                    ("h2", "LU")]
MODELS = ["tfim", "mixed_field_ising", "heisenberg_xxz", "j1j2_heisenberg",
          "fermi_hubbard", "h2", "h2_stretched", "h4"]
NAMES = {"tfim": "TFIM", "mixed_field_ising": "Mixed-field Ising",
         "heisenberg_xxz": "Heisenberg XXZ", "j1j2_heisenberg": "J1-J2 Heisenberg",
         "fermi_hubbard": "Fermi-Hubbard", "h2": "H2", "h2_stretched": "H2 (stretched)",
         "h4": "H4 chain", "h6": "H6 chain", "h2_631g": "H2 / 6-31G",
         "h2o_631g": "H2O / 6-31G CAS(4,4)"}

C_DMRG, C_RANDOM = SERIES[0], SERIES[1]     # categorical slots 1 and 2
EXACT = 1e-10      # errors below this are exact up to numerical noise (can even be slightly < 0)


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
    return [r["bond_dim"] for r in rs], [r["error"] for r in rs]


def _series(ax, xs, ys, mark_exact=True, **style):
    """
    Plot an error curve on a log axis. Exact points (error < EXACT) are not drawn
    at an arbitrary floor: the line stops before them and, if mark_exact, they
    get a triangle on the 'exact' row that _exact_row adds below the data.
    True if some point is exact.
    """
    ys = np.asarray(ys, dtype=float)
    exact = ys < EXACT
    ax.plot(xs, np.where(exact, np.nan, ys), **style)
    if mark_exact and exact.any():
        _mark_exact(ax, np.asarray(xs)[exact], style.get("color", INK_MUTED),
                    filled=style.get("markerfacecolor") is None)
    return bool(exact.any())


def _mark_exact(ax, xs, color, filled=True):
    if not hasattr(ax, "exact_marks"):
        ax.exact_marks = []
    ax.exact_marks.append((np.asarray(xs, dtype=float), color, filled))


def _exact_row(ax):
    """
    Add an 'exact' row a decade below the lowest data of a log axis and draw the
    triangles registered by _series / _mark_exact on it (side by side when
    several curves are exact at the same x). Returns the row's y, or None.
    """
    marks = getattr(ax, "exact_marks", [])
    if not marks:
        return None
    bottom, top = ax.get_ylim()
    row = 10.0 ** (np.floor(np.log10(bottom)) - 1)
    ax.set_ylim(row / 3, top)
    ax.axhspan(row / 2, row * 2, color=GRID, alpha=0.6, linewidth=0, zorder=0)
    ticks = [t for t in ax.get_yticks() if row * 5 < t <= top]
    ax.set_yticks(ticks + [row],
                  [f"$10^{{{round(np.log10(t))}}}$" for t in ticks] + ["exact"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for k, (xs, color, filled) in enumerate(marks):
        shift = (k - (len(marks) - 1) / 2) * 0.12
        xs = xs * 2 ** shift if ax.get_xscale() == "log" else xs + shift
        ax.plot(xs, [row] * len(xs), linestyle="none", marker="v", markersize=8,
                color=color, markerfacecolor=color if filled else "#fcfcfb",
                markeredgewidth=1.5, zorder=4)
    return row


def _narrow_ticks(ax):
    """Plain tick labels (0.05, 0.06, ...) when the log axis spans less than a decade."""
    bottom, top = ax.get_ylim()
    if np.log10(top / bottom) < 1:
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=np.arange(1, 10)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def _not_run(ax, notes):
    """
    Write 'not run' notes, as (x, text, colour), in a strip added above the data,
    stacked when several fall on the same x. x=None: a note for the whole panel.
    """
    if not notes:
        return
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top * (top / bottom) ** 0.12)
    left, right = ax.get_xlim()
    stack = {}
    for x, text, color in notes:
        k = stack[x] = stack.get(x, -1) + 1
        if x is None:
            kw = dict(xy=(0.98, 0.99), xycoords="axes fraction", ha="right")
        else:
            ha = "right" if x * 1.3 > right else "left" if x / 1.3 < left else "center"
            kw = dict(xy=(x, 0.99), xycoords=("data", "axes fraction"), ha=ha)
        ax.annotate(text, **kw, va="top", xytext=(0, -11 * k), textcoords="offset points",
                    color=color, fontsize=8, fontstyle="italic")


def _exact_handle(label=f"exact (error < {EXACT:.0e})"):
    return Line2D([], [], color=INK_MUTED, linestyle="none", marker="v", markersize=8,
                  label=label)


def _panel(ax, model, entangler, args, title=None):
    rnd = _sweep(args.random_dir, model, entangler, "random")
    dmrg = _sweep(args.dmrg_dir, model, entangler, "dmrg")
    ref_src = dmrg or rnd
    if ref_src is None:
        ax.set_visible(False)
        return
    ref = {int(D): e for D, e in ref_src["best_mps_error"].items()}
    dims = sorted(ref)
    _series(ax, dims, [ref[D] for D in dims], color=INK_MUTED, linewidth=1.5,
            linestyle="--", zorder=1)
    notes = []
    for data, name, color, style in (
            (rnd, "random start", C_RANDOM, dict(linewidth=1.8, linestyle=":",
                                                 markerfacecolor="#fcfcfb",
                                                 markeredgewidth=1.5, zorder=2)),
            (dmrg, "DMRG start", C_DMRG, dict(linewidth=2, zorder=3))):
        x, y = _curve(data, args.layers)
        _series(ax, x, y, color=color, marker="o", markersize=7, **style)
        if not x:
            notes.append((None, f"{name}: not run", color))
        else:
            notes += [(D, f"{name}: not run", color) for D in dims if D not in x]
    ax.set_xscale("log", base=2)
    ax.set_xticks(dims, [str(D) for D in dims])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    if _chem_acc(ax, {"hamiltonian": model}):
        args.chem_drawn = True
    _style(ax, "bond dimension D", "energy error (VQE − exact)",
           title or f"{NAMES.get(model, model)}, {entangler}")
    if _exact_row(ax) is not None:
        args.exact_drawn = True
    _not_run(ax, notes)
    _narrow_ticks(ax)


def _legend_handles():
    return [
        Line2D([], [], color=C_DMRG, linewidth=2, marker="o", markersize=7,
               label="VQE, DMRG start"),
        Line2D([], [], color=C_RANDOM, linewidth=1.8, linestyle=":", marker="o",
               markersize=7, markerfacecolor="#fcfcfb", markeredgewidth=1.5,
               label="VQE, random start (best of 3 seeds)"),
        Line2D([], [], color=INK_MUTED, linewidth=1.5, linestyle="--",
               label="best possible MPS with that D (DMRG)"),
    ]


def _save(fig, path):
    # bbox_inches="tight" grows the canvas to fit the legends below the axes
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(f"plot saved to {path}")


def _finish(fig, title, path, args, ncol):
    fig.suptitle(title, fontsize=13, fontweight="bold", color=INK)
    handles = (_legend_handles() + ([_chem_acc_handle()] if args.chem_drawn else [])
               + ([_exact_handle()] if args.exact_drawn else []))
    fig.legend(handles=handles, loc="upper center", ncol=ncol, frameon=False,
               labelcolor=INK, fontsize=10, bbox_to_anchor=(0.5, 0.0))
    _save(fig, path)


def plot_overview(args):
    args.chem_drawn = args.exact_drawn = False
    n = len(args.overview_models)
    fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 8.4), facecolor="#fcfcfb",
                             sharex=False)
    for row, entangler in enumerate(["AU", "LU"]):
        for col, model in enumerate(args.overview_models):
            ax = axes[row, col]
            ax.set_facecolor("#fcfcfb")
            _panel(ax, model, entangler, args)
            if col:
                ax.set_ylabel("")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _finish(fig, f"Random vs DMRG start: error vs bond dimension ({args.layers} layers)",
            os.path.join(args.plots_dir, f"{args.prefix}_overview.png"), args, ncol=3)


def plot_model(model, args):
    args.chem_drawn = args.exact_drawn = False
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), facecolor="#fcfcfb")
    for ax, entangler in zip(axes, ["AU", "LU"]):
        ax.set_facecolor("#fcfcfb")
        _panel(ax, model, entangler, args, title=entangler)
    axes[1].set_ylabel("")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _finish(fig, f"{NAMES.get(model, model)}: random vs DMRG start ({args.layers} layers)",
            os.path.join(args.plots_dir, f"{args.prefix}_{model}.png"), args, ncol=2)


def plot_optimizers(args):
    """Final error of every optimizer, random start (hollow) -> DMRG start (filled)."""
    n = len(args.optimizer_models)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 5.2), facecolor="#fcfcfb")
    chem = exact = False
    for ax, (model, entangler) in zip(np.atleast_1d(axes), args.optimizer_models):
        ax.set_facecolor("#fcfcfb")
        rnd = _optimizers(args.random_dir, model, entangler, "random")
        dmrg = _optimizers(args.dmrg_dir, model, entangler, "dmrg")
        if rnd is None or dmrg is None:
            ax.set_visible(False)
            continue
        e_rnd = {r["optimizer"]: r["error"] for r in rnd["results"]}
        e_dmrg = {r["optimizer"]: r["error"] for r in dmrg["results"]}
        opts = [o for o in e_dmrg if o in e_rnd]
        idx = np.arange(len(opts))
        a = np.array([e_rnd[o] for o in opts])
        b = np.array([e_dmrg[o] for o in opts])
        _series(ax, idx, a, linestyle="none", marker="o", markersize=7.5, color=C_RANDOM,
                markerfacecolor="#fcfcfb", markeredgewidth=1.5, zorder=2)
        _series(ax, idx, b, linestyle="none", marker="o", markersize=7.5, color=C_DMRG,
                zorder=3)
        ref = dmrg["best_mps_error"]
        if ref is not None and ref >= EXACT:
            ax.axhline(ref, color=INK_MUTED, linewidth=1.5, linestyle="--", zorder=0)
        chem = _chem_acc(ax, {"hamiltonian": model}) or chem
        ax.set_xticks(idx)
        ax.set_xticklabels([o.replace("_", "-") for o in opts], rotation=35, ha="right")
        r0 = dmrg["results"][0]
        _style(ax, "", "energy error (VQE − exact)",
               f"{NAMES.get(model, model)}, {entangler} (D = {r0['bond_dim']}, "
               f"{r0['n_layers']} layers)")
        row = _exact_row(ax)
        exact = exact or row is not None
        _narrow_ticks(ax)
        for i in idx:                        # connector random -> DMRG start
            ax.plot([i, i], [a[i] if a[i] >= EXACT else row, b[i] if b[i] >= EXACT else row],
                    color=GRID, linewidth=2, zorder=1)
    for ax in np.atleast_1d(axes)[1:]:
        ax.set_ylabel("")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.suptitle("Optimizers: random start vs DMRG start", fontsize=13,
                 fontweight="bold", color=INK)
    handles = [
        Line2D([], [], color="none", marker="o", markersize=8, markeredgecolor=C_RANDOM,
               markeredgewidth=1.5, label="random start (best of 3 seeds)"),
        Line2D([], [], color="none", marker="o", markersize=8, markerfacecolor=C_DMRG,
               markeredgecolor=C_DMRG, label="DMRG start"),
        Line2D([], [], color=INK_MUTED, linewidth=1.5, linestyle="--",
               label="best possible MPS with that D (DMRG)"),
    ] + ([_chem_acc_handle()] if chem else []) + ([_exact_handle()] if exact else [])
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               labelcolor=INK, fontsize=10, bbox_to_anchor=(0.5, 0.0))
    _save(fig, os.path.join(args.plots_dir, f"{args.prefix}_optimizers.png"))


def plot_d_needed(args):
    """
    Error vs D for several molecules in one figure, one colour per molecule:
    best MPS from DMRG (dashed) and the best VQE with the DMRG start over all
    layers and both entanglers (solid). Exact points go on the 'exact' row.
    """
    fig, ax = plt.subplots(figsize=(9, 5.6), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    all_d, vqe_d = set(), {}
    for color, model in zip(SERIES, args.d_needed_models):
        ref, vqe = {}, {}
        for folder in args.search_dirs:
            for ent in ("LU", "AU"):
                d = _sweep(folder, model, ent, "dmrg")
                if d is None:
                    continue
                ref.update({int(D): e for D, e in d["best_mps_error"].items()})
                for r in d["grid"]:
                    vqe[r["bond_dim"]] = min(vqe.get(r["bond_dim"], np.inf), r["error"])
        all_d |= set(ref) | set(vqe)
        vqe_d[model] = (color, set(vqe))
        if ref:
            ds = sorted(ref)
            _series(ax, ds, [ref[D] for D in ds], color=color, linewidth=1.5,
                    linestyle="--", zorder=2)
        if vqe:
            ds = sorted(vqe)
            _series(ax, ds, [vqe[D] for D in ds], color=color, linewidth=2.2, marker="o",
                    markersize=7, zorder=3)
    ax.set_xscale("log", base=2)
    all_d = sorted(all_d)
    ax.set_xticks(all_d, [str(D) for D in all_d])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(all_d[0] / 1.3, all_d[-1] * 1.3)
    _style(ax, "bond dimension D", "energy error (Ha)",
           "Molecules: error vs bond dimension (DMRG start)")
    exact = _exact_row(ax) is not None
    _not_run(ax, [(D, f"{NAMES.get(m, m)}: not run", c) for m, (c, ds) in vqe_d.items()
                  for D in all_d if D not in ds])
    molecules = [Line2D([], [], color=c, linewidth=2.5, label=NAMES.get(m, m))
                 for c, m in zip(SERIES, args.d_needed_models)]
    curves = [
        Line2D([], [], color=INK_MUTED, linewidth=2.2, marker="o", markersize=7,
               label="best VQE (best of LU / AU and 1–3 layers)"),
        Line2D([], [], color=INK_MUTED, linewidth=1.5, linestyle="--",
               label="best possible MPS with that D (DMRG)"),
    ] + ([_exact_handle()] if exact else [])
    leg = ax.legend(handles=molecules, loc="upper left", bbox_to_anchor=(0.0, -0.13),
                    frameon=False, labelcolor=INK, fontsize=10, title="molecule",
                    title_fontproperties={"size": 10, "weight": "bold"}, alignment="left")
    ax.add_artist(leg)
    ax.legend(handles=curves, loc="upper left", bbox_to_anchor=(0.45, -0.13),
              frameon=False, labelcolor=INK, fontsize=10, title="curve",
              title_fontproperties={"size": 10, "weight": "bold"}, alignment="left")
    fig.tight_layout()
    _save(fig, os.path.join(args.plots_dir, f"{args.prefix}_d_needed.png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--random-dir", default=RANDOM_DIR)
    parser.add_argument("--dmrg-dir", default=DMRG_DIR)
    parser.add_argument("--plots-dir", default=PLOTS_DIR)
    parser.add_argument("--layers", type=int, default=LAYERS)
    parser.add_argument("--models", nargs="+", default=MODELS,
                        help="one figure per model")
    parser.add_argument("--overview-models", nargs="+", default=OVERVIEW_MODELS,
                        help="columns of the overview figure")
    parser.add_argument("--optimizer-models", nargs="+",
                        default=[f"{m}:{e}" for m, e in OPTIMIZER_MODELS],
                        help="panels of the optimizer figure, as model:entangler")
    parser.add_argument("--prefix", default="compare_init",
                        help="file name prefix of the figures")
    parser.add_argument("--d-needed-models", nargs="+",
                        help="also draw one figure with the error vs D of these molecules "
                             "(DMRG-start results)")
    parser.add_argument("--search-dirs", nargs="+", default=[],
                        help="extra result folders searched for the d-needed figure")
    args = parser.parse_args()
    args.optimizer_models = [tuple(x.split(":")) for x in args.optimizer_models]
    os.makedirs(args.plots_dir, exist_ok=True)
    plot_overview(args)
    for model in args.models:
        plot_model(model, args)
    plot_optimizers(args)
    if args.d_needed_models:
        args.search_dirs = [args.dmrg_dir, *args.search_dirs]
        plot_d_needed(args)


if __name__ == "__main__":
    main()
