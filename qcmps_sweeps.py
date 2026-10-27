"""
Sweeps and plots for the QCMPS-VQE experiments.

All the physics (circuit, gradient, run_experiment, reference energies) lives in
qcmps_core.py; this script only loops over parameters and draws the figures.

For every hamiltonian in HAMILTONIANS_TO_RUN and every entangler in ENTANGLERS:
  * grid over bond dimension (AUX_SWEEP) x number of layers (LAYER_SWEEP),
  * size sweep (SIZE_SWEEP, spin chains and Hubbard only),
  * best possible MPS for every D (DMRG), if DMRG_REFERENCE,
  * comparison of the optimizers in OPTIMIZER_SWEEP at one configuration.

Usage
-----
  python qcmps_sweeps.py                      everything in CONFIG
  python qcmps_sweeps.py --smoke              tiny version (~minutes) to check that it runs
  python qcmps_sweeps.py --hamiltonian h4 --entangler AU
                                              one job of the full run (e.g. one per
                                              node / SLURM array task)
  python qcmps_sweeps.py --init dmrg          same sweeps, optimizations started from the
                                              circuit fitted to the best MPS (or --init grow:
                                              each layer from the previous one)
  python qcmps_sweeps.py --replot             redraw every figure from the saved results
  python qcmps_sweeps.py --refresh-dmrg       recompute only the DMRG reference lines in the
                                              saved results (no VQE), then redraw
  (--results-dir / --plots-dir choose other folders, e.g. "results ucloud")
  python qcmps_sweeps.py --help               all options

Outputs
-------
  RESULTS_DIR/sweep_<ham>_<entangler>_<optimizer>_<mode>.json      raw results
  RESULTS_DIR/optimizers_<ham>_<entangler>_<mode>.json
  PLOTS_DIR/vqe_results_<...>.png      error vs D, error vs size, convergence
  PLOTS_DIR/vqe_layers_<...>.png       error vs number of layers, one line per D
  PLOTS_DIR/vqe_optimizers_<...>.png   final error and convergence per optimizer
  PLOTS_DIR/ansatz_circuit_<entangler>.png (if DRAW_CIRCUIT)

Cost (exact mode): one gradient of the largest grid point (8 orbitals,
3 layers) takes ~20 ms (LU, D = 8), ~50 ms (LU, D = 16), ~40 ms (AU, D = 8)
on a laptop, and an optimization can need a few thousand of them. Expect
several hours for the whole run (8 models x 2 entanglers + optimizer
comparisons); split it into jobs with --hamiltonian / --entangler. Every
extra aux qubit roughly doubles the cost; "sampled" mode is much slower
(one circuit per group of Pauli terms).
"""

import argparse
import json
import os
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from qcmps_core import (
    FIXED_N_ORB,
    HAMILTONIANS,
    best_mps_energy_for,
    draw_circuit,
    get_model,
    run_experiment,
)
from qcmps_init import grow_params

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
HAMILTONIANS_TO_RUN = ["h2_631g", "h2o_631g", "h6"]   # larger molecules; earlier runs:
# "tfim", "mixed_field_ising", "heisenberg_xxz", "j1j2_heisenberg", "fermi_hubbard",
# "h2", "h2_stretched", "h4"
MODEL_PARAMS = {}                # e.g. {"fermi_hubbard": {"U": 8.0}}; defaults in qcmps_core.MODEL_DEFAULTS
ENTANGLERS = ["LU", "AU"]        # LU: nearest neighbours (superconducting), AU: all pairs
N_SEEDS = 1                      # restarts per run (1 is enough with INIT = "dmrg")

# Optimizer of the D / layer / size sweeps, and options of every optimizer.
# "L_BFGS_B" is scipy with the exact gradient; the rest are qiskit_algorithms.
# Tight L_BFGS_B tolerances: with the defaults it stops ~100x above the true
# minimum on these circuits (long flat valleys). maxiter must be large: the
# optimization often sits on a plateau for ~1000 iterations before dropping
# (1000 was too few for 8 orbitals; Hubbard needed ~1800).
OPTIMIZER = "L_BFGS_B"
OPTIMIZER_OPTIONS = {
    "L_BFGS_B":    {"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-10},
    "COBYLA":      {"maxiter": 5000},
    "SPSA":        {"maxiter": 1000},
    "NELDER_MEAD": {"maxfev": 5000, "adaptive": True},
    "POWELL":      {"maxfev": 5000},
    "ADAM":        {"maxiter": 1000, "lr": 0.02},
    "SLSQP":       {"maxiter": 1000},
}

# "exact": statevector, exact energy and gradient (fresh qubit per orbital).
# "sampled": the paper's measure + reset circuit on qiskit-aer with SHOTS
#            shots, like hardware; gradient-free optimizers only (the
#            gradient ones are skipped in the optimizer comparison).
ENERGY_MODE = "exact"
SHOTS = 8192

# Starting point of every optimization (optional; "random" = as before):
#   "random": random angles
#   "dmrg"  : the circuit fitted to the best MPS with the same D (classical
#             DMRG), see qcmps_init.py
#   "grow"  : every number of layers starts from the solution with one layer
#             less, the new layer as the identity (1 layer: random angles)
# Results of other inits get "_init-<init>" in their file names, so they do
# not overwrite the random ones.
INIT = "dmrg"

N_ORB = 8                        # sites / spin orbitals for the spin chains and Hubbard
# n_aux values, D = 2**n_aux (at most 8 values: one colour each). For 8
# orbitals the best MPS is exact only from D = 16, so LU goes up to there;
# AU is much more expensive per point (all pairs, both directions).
AUX_SWEEP = {"LU": [1, 2, 3, 4], "AU": [1, 2, 3, 4]}   # D = 2..16 for both
# per-model override of AUX_SWEEP: h6 (12 orbitals) with D = 16 would take hours per point
AUX_SWEEP_BY_MODEL = {"h6": [1, 2, 3]}
N_LAYERS = 2                     # layers used in the bond-dimension and size sweeps
LAYER_SWEEP = [1, 2, 3]         # layers for the layer sweep (N_LAYERS is always included)

SIZE_SWEEP = [2, 4, 6, 8, 10]   # sizes for the size panel (N_ORB is always included;
                                # fermi_hubbard only uses even sizes >= 4)
SIZE_SWEEP_AUX = 2               # fixed n_aux for the size sweep (not run for molecules)

OPTIMIZER_SWEEP = ["L_BFGS_B", "COBYLA", "SPSA", "NELDER_MEAD", "POWELL", "ADAM", "SLSQP"]
OPTIMIZER_SWEEP_AUX = 2          # configuration of the optimizer comparison
OPTIMIZER_SWEEP_LAYERS = 2

DMRG_REFERENCE = True            # best possible MPS for every D (dashed lines)
DRAW_CIRCUIT = True              # save the paper's Fig. 4-style circuit per entangler
RESULTS_DIR = "results"
PLOTS_DIR = "plots"

# --smoke: a tiny run of every code path, to check the setup before the real jobs
SMOKE = dict(HAMILTONIANS_TO_RUN=["tfim", "fermi_hubbard", "h2"], N_SEEDS=1, N_ORB=4,
             AUX_SWEEP=[1, 2], N_LAYERS=2, LAYER_SWEEP=[1, 2], SIZE_SWEEP=[2, 4],
             SIZE_SWEEP_AUX=1, OPTIMIZER_SWEEP=["L_BFGS_B", "COBYLA", "SPSA", "ADAM"],
             OPTIMIZER_OPTIONS={"L_BFGS_B": {"maxiter": 50}, "COBYLA": {"maxiter": 200},
                                "SPSA": {"maxiter": 30}, "ADAM": {"maxiter": 50, "lr": 0.05}},
             SHOTS=1024, RESULTS_DIR="results_smoke", PLOTS_DIR="plots_smoke")


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",       # categorical slots 1-8,
          "#e87ba4", "#008300", "#4a3aa7", "#e34948"]       # always in this order
FLOOR = 1e-12        # errors that are numerically ~0 (or < 0) are drawn at this value


CHEM_ACC = 1.6e-3    # chemical accuracy, in hartree: drawn for the molecules only
SHOW_CHEM_ACC = False  # True: draw the chemical-accuracy line in the molecule plots


def _chem_acc(ax, r):
    """Dash-dot line at chemical accuracy if r is a molecule. True if drawn."""
    if not SHOW_CHEM_ACC or r["hamiltonian"] not in FIXED_N_ORB:
        return False
    ax.axhline(CHEM_ACC, color=INK, linewidth=1, linestyle="-.", zorder=0)
    return True


def _chem_acc_handle():
    return Line2D([], [], color=INK, linewidth=1, linestyle="-.",
                  label="chemical accuracy (1.6 mHa)")


def _style(ax, xlabel, ylabel, title, logy=True):
    if logy:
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


def _label(r):
    return (f"{r['hamiltonian']}, {r['entangler']}, {r['optimizer']}"
            + (f", {r['shots']} shots" if r.get("energy_mode") == "sampled" else "")
            + (f", init {r['init']}" if r.get("init", "random") != "random" else ""))


def _convergence(r):
    """Error per energy evaluation: best so far (exact mode) or raw estimates (sampled)."""
    h = np.array(r["history"], dtype=float)
    if r.get("energy_mode") != "sampled":
        h = np.minimum.accumulate(h)
    return np.maximum(np.abs(h - r["exact_energy"]), FLOOR)


def _error_panel(ax, results, x_key, xlabel, title):
    xs = [r[x_key] for r in results]
    for x, r in zip(xs, results):             # every seed, to show local minima
        ax.scatter([x] * len(r["seed_errors"]), np.maximum(r["seed_errors"], FLOOR),
                   s=28, color="none", edgecolor=INK_MUTED, linewidth=1, zorder=2)
    ax.plot(xs, np.maximum([r["error"] for r in results], FLOOR), color=SERIES[0],
            linewidth=2, marker="o", markersize=7, zorder=3)
    ax.set_xticks(xs)
    _style(ax, xlabel, "energy error (VQE − exact)", title)


def plot_results(bond_sweep, size_sweep, path="vqe_results.png"):
    """
    One figure with up to three panels:
      1. error vs bond dimension D (fixed n_orb)
      2. error vs number of orbitals (fixed D); left out if size_sweep is empty/None
      3. convergence (error per energy evaluation) of the best seed in the D sweep
    Grey circles are the individual seeds.
    """
    ncols = 3 if size_sweep else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.8), facecolor="#fcfcfb")
    for ax in axes:
        ax.set_facecolor("#fcfcfb")

    r0 = bond_sweep[0]
    n_orb, n_layers = r0["n_orb"], r0["n_layers"]
    _error_panel(axes[0], bond_sweep, "bond_dim", "bond dimension D",
                 f"Error vs D  (N_orb = {n_orb}, N_layers = {n_layers})")
    axes[0].set_xscale("log", base=2)
    dims = [r["bond_dim"] for r in bond_sweep]
    axes[0].set_xticks(dims, [str(D) for D in dims])
    axes[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    if size_sweep:
        D = size_sweep[0]["bond_dim"]
        _error_panel(axes[1], size_sweep, "n_orb", "number of orbitals N_orb",
                     f"Error vs size  (D = {D}, N_layers = {n_layers})")

    ax = axes[-1]
    for color, r in zip(SERIES, bond_sweep):
        err = _convergence(r)
        ax.plot(np.arange(1, len(err) + 1), err, color=color, linewidth=1.5,
                label=f"D = {r['bond_dim']}")
    ax.set_xscale("log")
    _style(ax, "energy evaluations", "energy error (VQE − exact)",
           f"Convergence of the best seed  (N_orb = {n_orb})")
    ax.legend(frameon=False, labelcolor=INK, fontsize=9)

    fig.suptitle(f"QCMPS-VQE: {_label(r0)}", fontsize=13, fontweight="bold",
                 color=INK, y=0.995)
    handles = [
        Line2D([], [], color=SERIES[0], linewidth=2, marker="o", markersize=7,
               label="best seed"),
        Line2D([], [], color="none", marker="o", markersize=6,
               markeredgecolor=INK_MUTED, label="each seed"),
    ]
    if any([_chem_acc(ax, r0) for ax in axes]):
        handles.append(_chem_acc_handle())
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               labelcolor=INK, bbox_to_anchor=(0.5, 0.94))   # sits under the title
    fig.tight_layout(rect=(0, 0, 1, 0.86))     # leaves room for title + legend
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_layer_sweep(results, best_mps_error=None, path="vqe_layers.png"):
    """
    Error vs number of layers, one line per bond dimension D (all `results`
    for the same n_orb). Hollow circles are the individual seeds.
    best_mps_error = {D: best possible MPS error} (from best_mps_energy_for)
    is drawn as a dashed line in the colour of that D: the floor the circuit
    could reach with enough layers. A best MPS that is exact (error ~ 0) has
    no line, since 0 does not fit on a log axis. Pass {} or None to omit it.
    """
    dims = sorted({r["bond_dim"] for r in results})
    if len(dims) > len(SERIES):
        raise ValueError(f"{len(dims)} bond dimensions but only {len(SERIES)} colours")
    best_mps_error = best_mps_error or {}
    layers = sorted({r["n_layers"] for r in results})
    step = min(0.08, 0.6 / len(dims))         # horizontal offset between the D's

    # end labels in one column right of the last layer, stacked top to bottom
    # at least `gap` apart (7% of the plotted range, in decades) so close
    # values don't overlap
    ends = {D: max(max((r for r in results if r["bond_dim"] == D),
                       key=lambda r: r["n_layers"])["error"], FLOOR)
            for D in dims}
    shown = np.log10([max(e, FLOOR) for r in results for e in [r["error"], *r["seed_errors"]]]
                     + [e for e in best_mps_error.values() if e > FLOOR])
    gap = max(0.07 * (shown.max() - shown.min()), 0.02)
    label_y, prev = {}, np.inf
    for D in sorted(dims, key=lambda D: -ends[D]):
        prev = min(np.log10(ends[D]), prev - gap)
        label_y[D] = 10 ** prev

    fig, ax = plt.subplots(figsize=(9, 5.8), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.set_yscale("log")        # before any limits are read: a linear axis can go below 0
    handles = []
    for i, (color, D) in enumerate(zip(SERIES, dims)):
        rs = sorted((r for r in results if r["bond_dim"] == D),
                    key=lambda r: r["n_layers"])
        xs = np.array([r["n_layers"] for r in rs]) + step * (i - (len(dims) - 1) / 2)
        for x, r in zip(xs, rs):
            ax.scatter([x] * len(r["seed_errors"]),
                       np.maximum(r["seed_errors"], FLOOR), s=24,
                       color="none", edgecolor=color, linewidth=1, zorder=2)
        best = np.maximum([r["error"] for r in rs], FLOOR)
        ax.plot(xs, best, color=color, linewidth=2, marker="o", markersize=7, zorder=3)
        ax.text(layers[-1] + 0.35, label_y[D], f"D = {D}", va="center",
                fontsize=9, color=INK)
        label = f"D = {D}"
        ref = best_mps_error.get(D)
        if ref is not None and ref > FLOOR:
            ax.hlines(ref, layers[0] - 0.4, layers[-1] + 0.25,
                      color=color, linewidth=1.5, linestyle="--", zorder=1)
        elif ref is not None:
            label += "  (best MPS is exact)"
        handles.append(Line2D([], [], color=color, linewidth=2, marker="o",
                              markersize=7, label=label))

    chem = _chem_acc(ax, results[0])
    lo, hi = ax.get_ylim()      # make room for the stacked end labels
    ax.set_ylim(min(lo, min(label_y.values()) / 1.3),
                max(hi, max(label_y.values()) * 1.3))

    handles.append(Line2D([], [], color="none", marker="o", markersize=6,
                          markeredgecolor=INK_MUTED, label="each seed"))
    if any(e > FLOOR for e in best_mps_error.values()):
        handles.append(Line2D([], [], color=INK_MUTED, linewidth=1.5, linestyle="--",
                              label="best possible MPS with that D (DMRG)"))
    if chem:
        handles.append(_chem_acc_handle())
    ax.set_xticks(layers)
    ax.set_xlim(layers[0] - 0.5, layers[-1] + 0.9)
    _style(ax, "number of layers N_layers", "energy error (VQE − exact)",
           f"Error vs number of layers  (N_orb = {results[0]['n_orb']}; {_label(results[0])})")
    ax.legend(handles=handles, frameon=False, labelcolor=INK, fontsize=9,
              loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_optimizer_comparison(results, best_mps_error=None, path="vqe_optimizers.png"):
    """
    Same configuration, one result per optimizer.
    Left: final error of every seed (hollow) and of the best seed (filled).
    Right: convergence of the best seed vs number of energy evaluations (an
    evaluation with gradient costs ~3 energy-only evaluations).
    best_mps_error: floor for this D (dashed), if given.
    """
    if len(results) > len(SERIES):
        raise ValueError(f"{len(results)} optimizers but only {len(SERIES)} colours")
    fig, (ax_e, ax_c) = plt.subplots(1, 2, figsize=(14, 5.4), facecolor="#fcfcfb",
                                     gridspec_kw={"width_ratios": [1, 1.4]})
    for ax in (ax_e, ax_c):
        ax.set_facecolor("#fcfcfb")

    for i, (color, r) in enumerate(zip(SERIES, results)):
        ax_e.scatter([i] * len(r["seed_errors"]), np.maximum(r["seed_errors"], FLOOR),
                     s=30, color="none", edgecolor=color, linewidth=1.2, zorder=2)
        ax_e.scatter([i], [max(r["error"], FLOOR)], s=60, color=color, zorder=3)
        err = _convergence(r)
        ax_c.plot(np.arange(1, len(err) + 1), err, color=color, linewidth=1.5,
                  label=r["optimizer"])
    if best_mps_error is not None and best_mps_error > FLOOR:
        for ax in (ax_e, ax_c):
            ax.axhline(best_mps_error, color=INK_MUTED, linewidth=1.5, linestyle="--",
                       zorder=1)

    r0 = results[0]
    ax_e.set_xticks(range(len(results)))
    ax_e.set_xticklabels([r["optimizer"] for r in results], rotation=30, ha="right")
    _style(ax_e, "", "energy error (VQE − exact)", "Final error per optimizer")
    ax_c.set_xscale("log")
    _style(ax_c, "energy evaluations", "energy error (best so far)",
           "Convergence of the best seed")
    handles = [Line2D([], [], color=c, linewidth=2, label=r["optimizer"])
               for c, r in zip(SERIES, results)]
    handles.append(Line2D([], [], color="none", marker="o", markersize=6,
                          markeredgecolor=INK_MUTED, label="each seed"))
    if best_mps_error is not None and best_mps_error > FLOOR:
        handles.append(Line2D([], [], color=INK_MUTED, linewidth=1.5, linestyle="--",
                              label="best possible MPS with that D (DMRG)"))
    if any([_chem_acc(ax, results[0]) for ax in (ax_e, ax_c)]):
        handles.append(_chem_acc_handle())
    ax_c.legend(handles=handles, frameon=False, labelcolor=INK, fontsize=9)
    fig.suptitle(f"Optimizers: {r0['hamiltonian']}, {r0['entangler']}, N_orb = {r0['n_orb']}, "
                 f"D = {r0['bond_dim']}, N_layers = {r0['n_layers']} ({r0['energy_mode']}"
                 + (f", init {r0['init']}" if r0.get("init", "random") != "random" else "")
                 + ")",
                 fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------
# Saving / loading
# ----------------------------------------------------------------------------
def _to_json(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"cannot save {type(obj)}")


def save(data, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, default=_to_json)
    print(f"results saved to {path}")


def load(path):
    with open(path) as f:
        data = json.load(f)
    if isinstance(data.get("best_mps_error"), dict):   # JSON keys are strings
        data["best_mps_error"] = {int(D): e for D, e in data["best_mps_error"].items()}
    return data


# ----------------------------------------------------------------------------
# Sweeps
# ----------------------------------------------------------------------------
def _run(cfg, hamiltonian, entangler, optimizer, n, n_aux, n_layers,
         init="random", init_params=None):
    return run_experiment(
        n_orb=n, n_aux=n_aux, n_layers=n_layers, entangler=entangler,
        n_seeds=cfg.N_SEEDS, hamiltonian=hamiltonian,
        model_params=cfg.MODEL_PARAMS.get(hamiltonian),
        optimizer=optimizer, optimizer_options=cfg.OPTIMIZER_OPTIONS.get(optimizer),
        energy_mode=cfg.ENERGY_MODE, shots=cfg.SHOTS,
        init=init, init_params=init_params)


def _run_init(cfg, hamiltonian, entangler, optimizer, n, n_aux, n_layers, cache):
    """
    _run with the starting point of cfg.INIT. For "grow" it first gets the
    solution with one layer less (from `cache`, optimized with cfg.OPTIMIZER)
    and starts from it with the new layer as the identity.
    """
    if cfg.INIT != "grow":
        return _run(cfg, hamiltonian, entangler, optimizer, n, n_aux, n_layers, init=cfg.INIT)
    if n_layers == 1:
        return _run(cfg, hamiltonian, entangler, optimizer, n, n_aux, n_layers)
    prev = _cached(cfg, hamiltonian, entangler, cfg.OPTIMIZER, n, n_aux, n_layers - 1, cache)
    start = grow_params(prev["params"], n, n_aux, n_layers - 1, entangler)
    return _run(cfg, hamiltonian, entangler, optimizer, n, n_aux, n_layers,
                init="grow", init_params=start)


def _cached(cfg, hamiltonian, entangler, optimizer, n, n_aux, n_layers, cache):
    """Every (optimizer, n_orb, n_aux, n_layers) is optimized only once."""
    key = (optimizer, n, n_aux, n_layers)
    if key not in cache:
        cache[key] = _run_init(cfg, hamiltonian, entangler, optimizer, n, n_aux,
                               n_layers, cache)
        print()
    return cache[key]


def _best_mps_errors(cfg, hamiltonian, n_orb, exact, aux_values):
    """{D: best possible MPS error} for the DMRG reference lines."""
    H_ref = get_model(hamiltonian, n_orb, 0, cfg.MODEL_PARAMS.get(hamiltonian))["H_small"]
    out = {}
    for n_aux in aux_values:
        D = 2 ** n_aux
        out[D] = best_mps_energy_for(H_ref, D) - exact
        print(f"  best possible MPS, D={D}: error {out[D]:.2e}")
    return out


def _aux_values(cfg, entangler, hamiltonian=None):
    """
    AUX_SWEEP may be one list for all entanglers or {entangler: list};
    AUX_SWEEP_BY_MODEL[hamiltonian], if present, replaces it for that model.
    """
    by_model = getattr(cfg, "AUX_SWEEP_BY_MODEL", {})
    if hamiltonian in by_model:
        return by_model[hamiltonian]
    return cfg.AUX_SWEEP[entangler] if isinstance(cfg.AUX_SWEEP, dict) else cfg.AUX_SWEEP


def run_sweep(cfg, hamiltonian, entangler):
    """D x layers grid, size sweep and DMRG references for one model and entangler."""
    n_orb = FIXED_N_ORB.get(hamiltonian, cfg.N_ORB)
    aux_values = _aux_values(cfg, entangler, hamiltonian)
    layer_values = sorted(set(cfg.LAYER_SWEEP) | {cfg.N_LAYERS})
    cache = {}

    def run(n, n_aux, n_layers):
        return _cached(cfg, hamiltonian, entangler, cfg.OPTIMIZER, n, n_aux, n_layers, cache)

    print(f"=== {hamiltonian}, {entangler}, {cfg.OPTIMIZER} ({cfg.ENERGY_MODE}, init {cfg.INIT}): "
          f"bond dimension x layers (N_orb={n_orb}) ===")
    grid = [run(n_orb, n_aux, n_layers)
            for n_aux in aux_values for n_layers in layer_values]

    size_sweep = []
    if hamiltonian in FIXED_N_ORB:
        print(f"({hamiltonian} has a fixed size of {n_orb} orbitals: no size sweep)\n")
    else:
        sizes = sorted(set(cfg.SIZE_SWEEP) | {n_orb})
        if hamiltonian == "fermi_hubbard":         # >= 2 sites, 2 spin orbitals each
            sizes = [n for n in sizes if n % 2 == 0 and n >= 4]
        print(f"=== {hamiltonian}, {entangler}: problem size at D={2 ** cfg.SIZE_SWEEP_AUX} ===")
        size_sweep = [run(n, cfg.SIZE_SWEEP_AUX, cfg.N_LAYERS) for n in sizes]

    best_mps_error = {}
    if cfg.DMRG_REFERENCE:
        print(f"=== {hamiltonian}: best possible MPS (DMRG) ===")
        best_mps_error = _best_mps_errors(cfg, hamiltonian, n_orb,
                                          grid[0]["exact_energy"], aux_values)
    return {"grid": grid, "size_sweep": size_sweep, "n_layers": cfg.N_LAYERS,
            "best_mps_error": best_mps_error}


def run_optimizer_comparison(cfg, hamiltonian, entangler):
    """Every optimizer of OPTIMIZER_SWEEP at one (n_orb, D, layers) configuration."""
    n_orb = FIXED_N_ORB.get(hamiltonian, cfg.N_ORB)
    print(f"=== {hamiltonian}, {entangler}: optimizers ({cfg.ENERGY_MODE}, init {cfg.INIT}) ===")
    results = []
    cache = {}          # for "grow": the shared solution with one layer less
    for optimizer in cfg.OPTIMIZER_SWEEP:
        try:
            results.append(_run_init(cfg, hamiltonian, entangler, optimizer, n_orb,
                                     cfg.OPTIMIZER_SWEEP_AUX, cfg.OPTIMIZER_SWEEP_LAYERS,
                                     cache))
        except ValueError as err:          # gradient optimizer with sampled energies
            print(f"  skipping {optimizer}: {err}")
        print()
    best = None
    if cfg.DMRG_REFERENCE and results:
        best = _best_mps_errors(cfg, hamiltonian, n_orb, results[0]["exact_energy"],
                                [cfg.OPTIMIZER_SWEEP_AUX])[2 ** cfg.OPTIMIZER_SWEEP_AUX]
    return {"results": results, "best_mps_error": best}


def _init_suffix(cfg):
    return "" if cfg.INIT == "random" else f"_init-{cfg.INIT}"


def _names(cfg, hamiltonian, entangler):
    tag = f"{hamiltonian}_{entangler}"
    end = f"{cfg.ENERGY_MODE}{_init_suffix(cfg)}.json"
    return (os.path.join(cfg.RESULTS_DIR, f"sweep_{tag}_{cfg.OPTIMIZER}_{end}"),
            os.path.join(cfg.RESULTS_DIR, f"optimizers_{tag}_{end}"))


def plot_sweep(cfg, data, tag):
    grid, n_layers = data["grid"], data["n_layers"]
    bond_sweep = sorted((r for r in grid if r["n_layers"] == n_layers),
                        key=lambda r: r["n_aux"])
    for path in (plot_results(bond_sweep, data["size_sweep"],
                              path=os.path.join(cfg.PLOTS_DIR, f"vqe_results_{tag}.png")),
                 plot_layer_sweep(grid, data["best_mps_error"],
                                  path=os.path.join(cfg.PLOTS_DIR, f"vqe_layers_{tag}.png"))):
        print(f"plot saved to {path}")


def plot_comparison(cfg, data, tag):
    if data["results"]:
        path = plot_optimizer_comparison(
            data["results"], data["best_mps_error"],
            path=os.path.join(cfg.PLOTS_DIR, f"vqe_optimizers_{tag}.png"))
        print(f"plot saved to {path}")


def replot(cfg):
    """Redraw every figure from the JSON files in RESULTS_DIR (no computation)."""
    os.makedirs(cfg.PLOTS_DIR, exist_ok=True)
    for name in sorted(os.listdir(cfg.RESULTS_DIR)):
        tag = name[:-len(".json")]
        path = os.path.join(cfg.RESULTS_DIR, name)
        if name.startswith("sweep_"):
            plot_sweep(cfg, load(path), tag[len("sweep_"):])
        elif name.startswith("optimizers_"):
            plot_comparison(cfg, load(path), tag[len("optimizers_"):])


def refresh_dmrg(cfg):
    """
    Recompute the DMRG reference ("best possible MPS") stored in every JSON of
    RESULTS_DIR, without redoing any VQE, and save the files back. The
    references depend only on (model, size, model parameters, D), so each is
    computed once and shared by LU / AU and by the sweep / optimizer files.
    """
    cache = {}

    def best_error(r, D):
        key = (r["hamiltonian"], r["n_orb"], json.dumps(r["model_params"], sort_keys=True), D)
        if key not in cache:
            H = get_model(r["hamiltonian"], r["n_orb"], 0, r["model_params"])["H_small"]
            cache[key] = best_mps_energy_for(H, D) - r["exact_energy"]
            print(f"  {r['hamiltonian']} N_orb={r['n_orb']} D={D}: best possible MPS error "
                  f"{cache[key]:.3e}")
        return cache[key]

    for name in sorted(os.listdir(cfg.RESULTS_DIR)):
        path = os.path.join(cfg.RESULTS_DIR, name)
        data = load(path)
        if name.startswith("sweep_") and data["best_mps_error"]:
            r = data["grid"][0]
            data["best_mps_error"] = {D: best_error(r, D) for D in data["best_mps_error"]}
        elif name.startswith("optimizers_") and data["best_mps_error"] is not None:
            r = data["results"][0]
            data["best_mps_error"] = best_error(r, r["bond_dim"])
        else:
            continue
        save(data, path)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def _uses_gradient(optimizer):
    if optimizer == "L_BFGS_B":
        return True
    from qiskit_algorithms import optimizers as qopt
    level = getattr(qopt, optimizer)().get_support_level()["gradient"]
    return level != qopt.OptimizerSupportLevel.ignored


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hamiltonian", nargs="+", choices=HAMILTONIANS,
                        help="models to run (default: HAMILTONIANS_TO_RUN)")
    parser.add_argument("--entangler", nargs="+", choices=["LU", "AU"],
                        help="entanglers to run (default: ENTANGLERS)")
    parser.add_argument("--optimizer", help="optimizer of the D / layer / size sweeps")
    parser.add_argument("--energy-mode", choices=["exact", "sampled"])
    parser.add_argument("--shots", type=int)
    parser.add_argument("--init", choices=["random", "dmrg", "grow"],
                        help="starting point of the optimizations (default: INIT)")
    parser.add_argument("--seeds", type=int,
                        help="restarts per point (default: N_SEEDS); with --init dmrg "
                             "all seeds start from the same fit, so 1 is enough")
    parser.add_argument("--skip-sweeps", action="store_true",
                        help="only the optimizer comparison")
    parser.add_argument("--skip-optimizers", action="store_true",
                        help="only the D / layer / size sweeps")
    parser.add_argument("--replot", action="store_true",
                        help="redraw the figures from RESULTS_DIR, no computation")
    parser.add_argument("--refresh-dmrg", action="store_true",
                        help="recompute the DMRG reference lines in the saved results "
                             "(no VQE) and redraw the figures")
    parser.add_argument("--results-dir", help="folder of the JSON results (default: RESULTS_DIR)")
    parser.add_argument("--plots-dir", help="folder of the figures (default: PLOTS_DIR)")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny run of every code path, to check the setup")
    args = parser.parse_args()

    cfg = SimpleNamespace(**{k: v for k, v in globals().items() if k.isupper()})
    if args.smoke:
        vars(cfg).update(SMOKE)
    for key, value in (("HAMILTONIANS_TO_RUN", args.hamiltonian),
                       ("ENTANGLERS", args.entangler), ("OPTIMIZER", args.optimizer),
                       ("ENERGY_MODE", args.energy_mode), ("SHOTS", args.shots),
                       ("RESULTS_DIR", args.results_dir), ("PLOTS_DIR", args.plots_dir),
                       ("INIT", args.init), ("N_SEEDS", args.seeds)):
        if value is not None:
            setattr(cfg, key, value)

    if args.refresh_dmrg:
        refresh_dmrg(cfg)
        replot(cfg)
        return
    if args.replot:
        replot(cfg)
        return
    if cfg.ENERGY_MODE == "sampled" and _uses_gradient(cfg.OPTIMIZER):
        print(f"{cfg.OPTIMIZER} needs gradients, not available with sampled energies: "
              "the sweeps use COBYLA instead")
        cfg.OPTIMIZER = "COBYLA"
    if (max(len(_aux_values(cfg, e)) for e in cfg.ENTANGLERS) > len(SERIES)
            or len(cfg.OPTIMIZER_SWEEP) > len(SERIES)):
        raise ValueError(f"at most {len(SERIES)} values in AUX_SWEEP and OPTIMIZER_SWEEP "
                         "(one colour each)")
    os.makedirs(cfg.PLOTS_DIR, exist_ok=True)

    for entangler in cfg.ENTANGLERS:
        if cfg.DRAW_CIRCUIT:
            print(f"--- {entangler} hardware circuit (N_orb=2, N_aux=3, N_layers={cfg.N_LAYERS}) ---")
            draw_circuit(n_orb=2, n_aux=3, n_layers=cfg.N_LAYERS, entangler=entangler,
                         sequential=True,
                         filename=os.path.join(cfg.PLOTS_DIR, f"ansatz_circuit_{entangler}.png"))
            print()

    for hamiltonian in cfg.HAMILTONIANS_TO_RUN:
        for entangler in cfg.ENTANGLERS:
            sweep_path, opt_path = _names(cfg, hamiltonian, entangler)
            tag = f"{hamiltonian}_{entangler}"
            if not args.skip_sweeps:
                data = run_sweep(cfg, hamiltonian, entangler)
                save({"config": {k: v for k, v in vars(cfg).items() if k != "SMOKE"},
                      **data}, sweep_path)
                plot_sweep(cfg, data, f"{tag}_{cfg.OPTIMIZER}_{cfg.ENERGY_MODE}{_init_suffix(cfg)}")
            if not args.skip_optimizers:
                data = run_optimizer_comparison(cfg, hamiltonian, entangler)
                save({"config": {k: v for k, v in vars(cfg).items() if k != "SMOKE"},
                      **data}, opt_path)
                plot_comparison(cfg, data, f"{tag}_{cfg.ENERGY_MODE}{_init_suffix(cfg)}")


if __name__ == "__main__":
    main()
