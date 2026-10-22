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

from qcmps_sweeps import FLOOR, GRID, INK, INK_MUTED, SERIES, _chem_acc, _chem_acc_handle, _style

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
    if _chem_acc(ax, {"hamiltonian": model}):
        args.chem_drawn = True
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


def _finish(fig, title, path, legend_y=0.0, chem=False):
    fig.suptitle(title, fontsize=13, fontweight="bold", color=INK)
    handles = _legend_handles() + ([_chem_acc_handle()] if chem else [])
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               labelcolor=INK, fontsize=10, bbox_to_anchor=(0.5, legend_y))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"plot saved to {path}")


def plot_overview(args):
    args.chem_drawn = False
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
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    _finish(fig, f"Random vs DMRG start: error vs bond dimension ({args.layers} layers)",
            os.path.join(args.plots_dir, f"{args.prefix}_overview.png"), chem=args.chem_drawn)


def plot_model(model, args):
    args.chem_drawn = False
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), facecolor="#fcfcfb")
    for ax, entangler in zip(axes, ["AU", "LU"]):
        ax.set_facecolor("#fcfcfb")
        _panel(ax, model, entangler, args, title=entangler)
    axes[1].set_ylabel("")
    fig.tight_layout(rect=(0, 0.1, 1, 0.92))
    _finish(fig, f"{NAMES.get(model, model)}: random vs DMRG start ({args.layers} layers)",
            os.path.join(args.plots_dir, f"{args.prefix}_{model}.png"), chem=args.chem_drawn)


def plot_optimizers(args):
    """Final error of every optimizer, random start (hollow) -> DMRG start (filled)."""
    n = len(args.optimizer_models)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 5.2), facecolor="#fcfcfb")
    chem = False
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
        for i, o in enumerate(opts):
            a, b = max(e_rnd[o], FLOOR), max(e_dmrg[o], FLOOR)
            ax.plot([i, i], [a, b], color=GRID, linewidth=2, zorder=1)
            ax.scatter([i], [a], s=55, color="#fcfcfb", edgecolor=C_RANDOM,
                       linewidth=1.5, zorder=2)
            ax.scatter([i], [b], s=55, color=C_DMRG, zorder=3)
        ref = dmrg["best_mps_error"]
        if ref is not None and ref > FLOOR:
            ax.axhline(ref, color=INK_MUTED, linewidth=1.5, linestyle="--", zorder=0)
        chem = _chem_acc(ax, {"hamiltonian": model}) or chem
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
    ] + ([_chem_acc_handle()] if chem else [])
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               labelcolor=INK, fontsize=10)
    path = os.path.join(args.plots_dir, f"{args.prefix}_optimizers.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"plot saved to {path}")


def _truncation_bounds(model, n_orb):
    """
    Upper bound on the best-MPS energy error for every D: the exact ground
    state (right electron sector) truncated to bond dimension D by sequential
    SVDs. Cheap (exact diagonalization up to ~14 qubits).
    """
    from scipy.sparse.linalg import eigsh
    from qcmps_core import get_model
    from qcmps_init import right_canonical_tensors

    m = get_model(model, n_orb, 0)
    H = m["H_small"].to_matrix(sparse=True).tocsr()
    keep = np.arange(2 ** n_orb)
    if m["n_electrons"] is not None:
        ones = np.array([bin(i).count("1") for i in range(2 ** n_orb)])
        keep = np.flatnonzero(ones == m["n_electrons"])
    e, v = eigsh(H[keep][:, keep], k=1, which="SA")
    psi = np.zeros(2 ** n_orb, dtype=complex)
    psi[keep] = v[:, 0]
    out = {}
    D = 2
    while D <= 2 ** (n_orb // 2):
        Bs = right_canonical_tensors(psi, n_orb, D)
        M = Bs[0]
        for B in Bs[1:]:
            M = np.einsum("lia,ajr->lijr", M, B).reshape(1, -1, B.shape[2])
        p = M.reshape([2] * n_orb).transpose(range(n_orb - 1, -1, -1)).reshape(-1)
        p /= np.linalg.norm(p)
        out[D] = float(np.real(np.vdot(p, H @ p)) - e[0])
        D *= 2
    return out


def plot_d_needed(args):
    """
    How large D must be for chemical accuracy, one colour per molecule:
    truncated exact state (upper bound on the best MPS, dotted), best MPS from
    DMRG where it was computed (dashed), and the best VQE with the DMRG start
    over all layers and both entanglers (filled markers).
    """
    from qcmps_core import FIXED_N_ORB
    from qcmps_sweeps import CHEM_ACC

    fig, ax = plt.subplots(figsize=(10, 6.4), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for color, model in zip(SERIES, args.d_needed_models):
        n = FIXED_N_ORB[model]
        bound = _truncation_bounds(model, n)
        dims = sorted(bound)
        ax.plot(dims, [max(bound[D], FLOOR) for D in dims], color=color, linewidth=1.5,
                linestyle=":", zorder=1)
        ref, vqe = {}, {}
        for folder in args.search_dirs:
            for ent in ("LU", "AU"):
                d = _sweep(folder, model, ent, "dmrg")
                if d is None:
                    continue
                ref.update({int(D): e for D, e in d["best_mps_error"].items()})
                for r in d["grid"]:
                    vqe[r["bond_dim"]] = min(vqe.get(r["bond_dim"], np.inf), r["error"])
        if ref:
            ds = sorted(ref)
            ax.plot(ds, [max(ref[D], FLOOR) for D in ds], color=color, linewidth=1.5,
                    linestyle="--", zorder=2)
        if vqe:
            ds = sorted(vqe)
            ax.plot(ds, [max(vqe[D], FLOOR) for D in ds], color=color, linewidth=0,
                    marker="o", markersize=8, zorder=3)
    ax.axhline(CHEM_ACC, color=INK, linewidth=1, linestyle="-.", zorder=0)
    ax.set_xscale("log", base=2)
    all_d = [2 ** k for k in range(1, 7)]
    ax.set_xticks(all_d, [str(D) for D in all_d])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(1.6, 64 * 1.3)
    _style(ax, "bond dimension D", "energy error (hartree)",
           "Bond dimension needed for chemical accuracy")
    handles = [Line2D([], [], color=c, linewidth=2.5, label=NAMES.get(m, m))
               for c, m in zip(SERIES, args.d_needed_models)]
    handles += [
        Line2D([], [], color=INK_MUTED, linewidth=1.5, linestyle=":",
               label="truncated exact state (upper bound)"),
        Line2D([], [], color=INK_MUTED, linewidth=1.5, linestyle="--",
               label="best MPS (DMRG)"),
        Line2D([], [], color=INK_MUTED, linewidth=0, marker="o", markersize=8,
               label="best VQE, DMRG start"),
        _chem_acc_handle(),
    ]
    ax.legend(handles=handles, frameon=False, labelcolor=INK, fontsize=9,
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.tight_layout()
    path = os.path.join(args.plots_dir, f"{args.prefix}_d_needed.png")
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
                        help="also draw the 'D needed for chemical accuracy' figure for "
                             "these molecules (exact diagonalization: up to ~14 qubits)")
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
