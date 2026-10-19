"""
Sweeps and plots for the QCMPS-VQE experiments.

All the physics (circuit, gradient, run_experiment, reference energies) lives in
qcmps_core.py; this script only loops over parameters and draws the figures.
Edit the CONFIG block and run:   python qcmps_sweeps.py

Outputs (written to the current directory):
  ansatz_circuit_<entangler>.png            the hardware circuit (if DRAW_CIRCUIT)
  vqe_results_<entangler>_<hamiltonian>.png error vs D, error vs size, convergence
  vqe_layers_<entangler>_<hamiltonian>.png  error vs number of layers, one line per D
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from qcmps_core import FIXED_N_ORB, best_mps_energy, draw_circuit, run_experiment

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
HAMILTONIAN = "heisenberg_xxz"   # "tfim", "heisenberg_xxz", "h2" or "h4"
ENTANGLER = "LU"                 # "LU" (nearest neighbours, superconducting) or "AU"
N_SEEDS = 4                      # random restarts per run
MAXITER = 2000                   # L-BFGS-B iterations per restart

N_ORB = 8                        # sites for tfim / heisenberg_xxz (h2 -> 4, h4 -> 8 are fixed)
AUX_SWEEP = [1, 2, 3, 4, 5]            # n_aux values, D = 2**n_aux = 2, 4, 8 (at most 3: one colour each)
N_LAYERS = 3                     # layers used in the bond-dimension and size sweeps
LAYER_SWEEP = [3]                # layers for the layer sweep (N_LAYERS is always included)

SIZE_SWEEP = [1, 2, 4, 6, 8]     # extra sizes for the size panel (N_ORB is always included)
SIZE_SWEEP_AUX = 1               # fixed n_aux for the size sweep (not run for h2 / h4)

DRAW_CIRCUIT = False             # save the paper's Fig. 4(a)-style circuit


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a","#e59525","#cf1e9d"]   # categorical slots 1-3


def _style(ax, xlabel, ylabel, title):
    ax.set_yscale("log")
    ax.set_xlabel(xlabel, color=INK_MUTED)
    ax.set_ylabel(ylabel, color=INK_MUTED)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, length=0)


def _error_panel(ax, results, x_key, xlabel, title):
    xs = [r[x_key] for r in results]
    for x, r in zip(xs, results):             # every seed, to show local minima
        ax.scatter([x] * len(r["seed_errors"]), r["seed_errors"], s=28,
                   color="none", edgecolor=INK_MUTED, linewidth=1, zorder=2)
    ax.plot(xs, [r["error"] for r in results], color=SERIES[0],
            linewidth=2, marker="o", markersize=7, zorder=3)
    ax.set_xticks(xs)
    _style(ax, xlabel, "energy error (VQE - exact)", title)


def plot_results(bond_sweep, size_sweep, hamiltonian, path="vqe_results.png"):
    """
    One figure with up to three panels:
      1. error vs bond dimension D (fixed n_orb)
      2. error vs number of orbitals (fixed D); left out if size_sweep is empty/None
      3. convergence (error per iteration) of the best seed in the D sweep
    Grey circles are the individual seeds.
    """
    ncols = 3 if size_sweep else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4.6), facecolor="#fcfcfb")
    for ax in axes:
        ax.set_facecolor("#fcfcfb")

    n_orb = bond_sweep[0]["n_orb"]
    _error_panel(axes[0], bond_sweep, "bond_dim", "bond dimension D",
                 f"Error vs D  (N_orb = {n_orb})")
    if size_sweep:
        D = size_sweep[0]["bond_dim"]
        _error_panel(axes[1], size_sweep, "n_orb", "number of orbitals N_orb",
                     f"Error vs size  (D = {D})")

    ax = axes[-1]
    for color, r in zip(SERIES, bond_sweep):
        err = np.array(r["history"]) - r["exact_energy"]
        ax.plot(np.arange(len(err)), err, color=color, linewidth=2,
                label=f"D = {r['bond_dim']}")
        ax.annotate(f"D = {r['bond_dim']}", (len(err) - 1, err[-1]),
                    xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    _style(ax, "iteration", "energy error (VQE − exact)",
           f"Convergence of the best seed  (N_orb = {n_orb})")
    ax.legend(frameon=False, labelcolor=INK)

    what = "bond dimension and system size" if size_sweep else "bond dimension"
    fig.suptitle(f"QCMPS-VQE: error vs {what} ({hamiltonian})",
                 fontsize=13, fontweight="bold", color=INK, y=0.995)

    fig.legend(handles=[
        Line2D([], [], color=SERIES[0], linewidth=2, marker="o", markersize=7,
               label="best seed"),
        Line2D([], [], color="none", marker="o", markersize=6,
               markeredgecolor=INK_MUTED, label="each seed"),
    ], loc="upper center", ncol=2, frameon=False, labelcolor=INK,
        bbox_to_anchor=(0.5, 0.94))            # sits under the title

    fig.tight_layout(rect=(0, 0, 1, 0.86))     # leaves room for title + legend
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_layer_sweep(results, best_mps_error=None, path="vqe_layers.png"):
    """
    Error vs number of layers, one line per bond dimension D (all `results`
    for the same n_orb). Hollow circles are the individual seeds.
    best_mps_error = {D: best possible MPS error} (e.g. from best_mps_energy)
    is drawn as a dashed line in the colour of that D: the floor the circuit
    could reach with enough layers. A best MPS that is exact (error ~ 0) has
    no line, since 0 does not fit on a log axis. Pass {} or None to omit it.
    """
    floor = 1e-12   # keep values that are numerically ~0 on the log axis
    dims = sorted({r["bond_dim"] for r in results})
    best_mps_error = best_mps_error or {}

    # end labels in one column right of the last layer, stacked top to bottom
    # at least `gap` decades apart so close values don't overlap
    gap = 0.3
    ends = {D: max(max((r for r in results if r["bond_dim"] == D),
                       key=lambda r: r["n_layers"])["error"], floor)
            for D in dims}
    label_y, prev = {}, np.inf
    for D in sorted(dims, key=lambda D: -ends[D]):
        prev = min(np.log10(ends[D]), prev - gap)
        label_y[D] = 10 ** prev

    fig, ax = plt.subplots(figsize=(8, 5.4), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    handles = []
    for i, (color, D) in enumerate(zip(SERIES, dims)):
        rs = sorted((r for r in results if r["bond_dim"] == D),
                    key=lambda r: r["n_layers"])
        xs = np.array([r["n_layers"] for r in rs]) + 0.08 * (i - 1)  # small offset per D
        for x, r in zip(xs, rs):
            ax.scatter([x] * len(r["seed_errors"]),
                       np.maximum(r["seed_errors"], floor), s=28,
                       color="none", edgecolor=color, linewidth=1, zorder=2)
        best = np.maximum([r["error"] for r in rs], floor)
        ax.plot(xs, best, color=color, linewidth=2, marker="o", markersize=7,
                zorder=3)
        ax.text(max(r["n_layers"] for r in results) + 0.2, label_y[D],
                f"D = {D}", va="center", fontsize=9, color=INK)
        label = f"D = {D}"
        ref = best_mps_error.get(D)
        if ref is not None and ref > floor:
            ax.hlines(ref, min(r["n_layers"] for r in results) - 0.4,
                      max(r["n_layers"] for r in results) + 0.15,
                      color=color, linewidth=1.5, linestyle="--", zorder=1)
        elif ref is not None:
            label += "  (best MPS is exact)"
        handles.append(Line2D([], [], color=color, linewidth=2, marker="o",
                              markersize=7, label=label))

    lo, hi = ax.get_ylim()      # make room for the stacked end labels
    ax.set_ylim(min(lo, min(label_y.values()) / 1.3),
                max(hi, max(label_y.values()) * 1.3))

    handles.append(Line2D([], [], color="none", marker="o", markersize=6,
                          markeredgecolor=INK_MUTED, label="each seed"))
    if best_mps_error:
        handles.append(Line2D([], [], color=INK_MUTED, linewidth=1.5, linestyle="--",
                              label="best possible MPS with that D (DMRG)"))
    layers = sorted({r["n_layers"] for r in results})
    ax.set_xticks(layers)
    ax.set_xlim(layers[0] - 0.4, layers[-1] + 0.6)
    entangler = results[0].get("entangler")
    _style(ax, "number of layers N_layers", "energy error (VQE − exact)",
           f"Error vs number of layers  (N_orb = {results[0]['n_orb']}"
           + (f", {entangler})" if entangler else ")"))
    ax.legend(handles=handles, frameon=False, labelcolor=INK, fontsize=9,
              loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------
# Sweeps
# ----------------------------------------------------------------------------
def main():
    if len(AUX_SWEEP) > len(SERIES):
        raise ValueError(f"AUX_SWEEP has {len(AUX_SWEEP)} values but the plots have "
                         f"{len(SERIES)} colours; use at most {len(SERIES)}")
    molecule = HAMILTONIAN in FIXED_N_ORB
    n_orb = FIXED_N_ORB.get(HAMILTONIAN, N_ORB)
    layer_values = sorted(set(LAYER_SWEEP) | {N_LAYERS})

    cache = {}          # every (n_orb, n_aux, n_layers) is optimized only once

    def run(n, n_aux, n_layers):
        key = (n, n_aux, n_layers)
        if key not in cache:
            cache[key] = run_experiment(
                n_orb=n, n_aux=n_aux, n_layers=n_layers, entangler=ENTANGLER,
                n_seeds=N_SEEDS, maxiter=MAXITER, hamiltonian=HAMILTONIAN)
            print()
        return cache[key]

    if DRAW_CIRCUIT:
        print(f"--- {ENTANGLER} hardware circuit (N_orb=2, N_aux=3, N_layers={N_LAYERS}) ---")
        draw_circuit(n_orb=2, n_aux=3, n_layers=N_LAYERS, entangler=ENTANGLER,
                     sequential=True, filename=f"ansatz_circuit_{ENTANGLER}.png")
        print()

    print(f"--- {HAMILTONIAN}: sweep over bond dimension and number of layers "
          f"(N_orb={n_orb}) ---")
    grid = {(n_aux, n_layers): run(n_orb, n_aux, n_layers)
            for n_aux in AUX_SWEEP for n_layers in layer_values}
    bond_sweep = [grid[n_aux, N_LAYERS] for n_aux in AUX_SWEEP]

    size_sweep = []
    if molecule:
        print(f"({HAMILTONIAN} has a fixed size of {n_orb} orbitals: no size sweep)\n")
    else:
        print(f"--- {HAMILTONIAN}: sweep over problem size at D={2 ** SIZE_SWEEP_AUX} ---")
        size_sweep = [run(n, SIZE_SWEEP_AUX, N_LAYERS)
                      for n in sorted(set(SIZE_SWEEP) | {n_orb})]

    # Reference: best energy any MPS with the same D can reach (DMRG).
    # Only implemented for the TFIM; for the other models it is left out.
    best_mps_error = {}
    if HAMILTONIAN == "tfim":
        exact = bond_sweep[0]["exact_energy"]
        best_mps_error = {2 ** n_aux: best_mps_energy(n_orb, 2 ** n_aux) - exact
                          for n_aux in AUX_SWEEP}
        print("best possible MPS error: "
              + "  ".join(f"D={D}: {e:.2e}" for D, e in best_mps_error.items()))
    else:
        print(f"(no DMRG reference for {HAMILTONIAN}: only implemented for the tfim)")

    path = plot_results(bond_sweep, size_sweep, hamiltonian=HAMILTONIAN,
                        path=f"vqe_results_{ENTANGLER}_{HAMILTONIAN}.png")
    print(f"plots saved to {path}")
    path = plot_layer_sweep(list(grid.values()), best_mps_error,
                            path=f"vqe_layers_{ENTANGLER}_{HAMILTONIAN}.png")
    print(f"plots saved to {path}")


if __name__ == "__main__":
    main()
