"""
Summary of the TN-VQE runs on MQS's Cebule (simulation_results/5_cebule_tnvqe).

  python tnvqe_summary.py

writes
  simulation_results/5_cebule_tnvqe/summary_runs.csv     one row per run folder
  simulation_results/5_cebule_tnvqe/plots/*.png          the figures below

Errors are E - E_exact in hartree (the Hamiltonians include the particle-number
penalty, so random starts can sit far above the exact energy). Only data the
runs recorded is shown; "exact error of the returned parameters" is the noiseless
energy of the phi and H' that Cebule returned, recomputed here with a statevector.
"""
import csv
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from qiskit import qasm3
from qiskit.quantum_info import SparsePauliOp, Statevector

from qcmps_cebule import OUT_DIR, load_result
from qcmps_sweeps import GRID, INK, INK_MUTED, SERIES, _style

PLOT_DIR = OUT_DIR / "plots"
SURFACE = "#fcfcfb"
NAMES = {"h2o_631g": "H2O / 6-31G CAS(4,4)", "h2_631g": "H2 / 6-31G", "h4": "H4 chain",
         "h2": "H2 / STO-3G", "tfim": "TFIM", "fermi_hubbard": "Fermi-Hubbard",
         "heisenberg_xxz": "Heisenberg"}
# fixed colours by role, the same in every figure
C_START, C_NETWORK, C_BOTH, C_CIRCUIT = SERIES[0], SERIES[1], SERIES[2], SERIES[6]
C_NOISY, C_PAULI, C_GROUPED = SERIES[3], SERIES[0], SERIES[3]
C_FLOOR = SERIES[4]                 # TN-VQE with no quantum circuit (reference state + network)
LS_LU, LS_AU = "-", "--"            # entangler = line style; the colour stays the method's


# ----------------------------------------------------------------------------
# Collect
# ----------------------------------------------------------------------------
def _pauli_op(ops, coeffs, n):
    return SparsePauliOp.from_sparse_list(
        [("".join(t[0] for t in o.split()), [int(t[1:]) for t in o.split()], c)
         for o, c in zip(ops, coeffs)], num_qubits=n)


def _energy(run_dir, phi, ops, coeffs):
    """Noiseless <psi(phi)| H |psi(phi)> for the run's ansatz, H given as Pauli terms."""
    qc = qasm3.loads((run_dir / "ansatz.qasm").read_text())
    params = sorted(qc.parameters, key=lambda p: p.name)
    psi = Statevector(qc.assign_parameters(dict(zip(params, phi))))
    return float(np.real(psi.expectation_value(_pauli_op(ops, coeffs, qc.num_qubits))))


def _exact_energy_of_result(run_dir, res):
    return _energy(run_dir, res["phi"], *res["H_TN_opt_qubit"])


def _pauli_weight(op):
    return sum(1 for t in op.split() if t[0] != "I")


def _hamiltonian_stats(h_ops, h_coeffs, hp_ops, hp_coeffs):
    """1-norms of H and H' (identity left out) and the share of the 1-norm of H' on Pauli
    strings longer than any term of H."""
    hw = np.array([_pauli_weight(o) for o in h_ops])
    hc = np.abs(np.asarray(h_coeffs, dtype=float))
    pw = np.array([_pauli_weight(o) for o in hp_ops])
    pc = np.abs(np.asarray(hp_coeffs, dtype=float))
    hp_norm = pc[pw > 0].sum()
    return dict(h_norm=hc[hw > 0].sum(), hprime_norm=hp_norm,
                heavy_share=pc[pw > hw.max()].sum() / hp_norm)


def _best_path(cost):
    """Index of the best evaluation so far, at every evaluation."""
    idx, best = np.zeros(len(cost), dtype=int), 0
    for i, c in enumerate(cost):
        if c < cost[best]:
            best = i
        idx[i] = best
    return idx


def _circuits(res):
    m = res.get("metadata")
    if isinstance(m, dict) and m.get("n_circuits"):
        return np.array(m["n_circuits"])
    if isinstance(m, list) and m and "n_circuits" in m[0]:
        return np.array([x["n_circuits"] for x in m])
    return None


def collect():
    runs = []
    for d in sorted(p for p in OUT_DIR.iterdir() if (p / "reference.json").exists()):
        ref = json.loads((d / "reference.json").read_text())
        inp = json.loads((d / "input.json").read_text())
        task = json.loads((d / "task.json").read_text()) if (d / "task.json").exists() else {}
        has_result = (d / "result.json").exists() or (d / "result.json.gz").exists()
        status = ("done" if has_result else "error" if (d / "error.json").exists()
                  else "submitted" if task else "not submitted")
        off, ex = ref["energy_offset"], ref["exact_energy"]
        r = dict(run=d.name, hamiltonian=ref["hamiltonian"], n_orb=ref["n_orb"],
                 entangler=ref["entangler"], bond_dim=ref["bond_dim"], n_layers=ref["n_layers"],
                 init=ref["init"], seed=ref["seed"] if ref["init"] != "dmrg" else "",
                 mode=inp["optimization_mode"], tn_ansatz=ref["tn_ansatz"],
                 n_layers_tn=ref["n_layers_tn"], opt_method=inp.get("opt_method", "COBYLA"),
                 opt_options=json.dumps(inp.get("opt_options") or {}),
                 backend=inp.get("backend", "default.qubit"), n_shots=inp.get("n_shots") or "",
                 measurement_method=inp.get("measurement_method", "pauli"),
                 max_iterations=inp["n_iterations"], h_terms=len(inp["H_operators"]),
                 status=status, task_id=task.get("task_id", ""), submitted=task.get("submitted", ""),
                 start_error_expected=ref["energy_at_phi_init"] - ex)
        if status == "done":
            res = load_result(d)
            cost = np.array(res["cost_history"], dtype=float) + off - ex
            nc = _circuits(res)
            r.update(n_evaluations=res.get("function_calls", len(cost)),
                     first_cost_matches=bool(abs(res["cost_history"][0] - ref["expected_first_cost"]) < 1e-6),
                     start_error=cost[0], min_error=cost.min(), argmin=int(cost.argmin()),
                     returned_error_exact=_exact_energy_of_result(d, res) + off - ex,
                     hprime_terms=len(res["H_TN_opt_qubit"][0]),
                     circuits_first=nc[0] if nc is not None else "",
                     circuits_last=nc[-1] if nc is not None else "",
                     circuits_total=int(nc.sum()) if nc is not None else "",
                     _cost=cost, _circuits=nc, _dir=d, _offset=off, _exact=ex,
                     _phi=res["phi"], _phi_init=inp["phi_init"], _theta=np.array(res["theta"]),
                     _h=(inp["H_operators"], inp["H_coeff_values"]), _hprime=res["H_TN_opt_qubit"],
                     **_hamiltonian_stats(inp["H_operators"], inp["H_coeff_values"],
                                          *res["H_TN_opt_qubit"]))
            # network angles at the best point so far (the network's are the last parameters)
            hist, n_theta = res.get("param_history"), len(res["theta"])
            if r["mode"] != "circuit" and hist and len(hist) == len(cost) and n_theta:
                r["_theta_path"] = np.array([hist[i][-n_theta:] for i in _best_path(cost)])
        runs.append(r)
    return runs


COLUMNS = ["run", "status", "hamiltonian", "n_orb", "entangler", "bond_dim", "n_layers", "init",
           "seed", "mode", "tn_ansatz", "n_layers_tn", "opt_method", "opt_options", "backend",
           "n_shots", "measurement_method", "max_iterations", "n_evaluations", "first_cost_matches",
           "start_error_expected", "start_error", "min_error", "argmin", "returned_error_exact",
           "h_terms", "hprime_terms", "circuits_first", "circuits_last", "circuits_total",
           "task_id", "submitted"]


def write_csv(runs, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in runs:
            w.writerow({k: r.get(k, "") for k in COLUMNS})
    print(f"table saved to {path}")


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def _find(runs, **kw):
    out = [r for r in runs if r["status"] == "done" and all(r.get(k) == v for k, v in kw.items())]
    return out


def _noiseless(runs):
    return [r for r in runs if r["backend"] == "default.qubit"]


def _save(fig, name):
    PLOT_DIR.mkdir(exist_ok=True)
    path = PLOT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.2, facecolor=SURFACE)
    plt.close(fig)
    print(f"plot saved to {path}")


def plot_by_system(runs):
    """DMRG start, LU, D = 2: QCMPS alone, after the network alone, after both (noiseless)."""
    systems = [("h2o_631g", 2), ("h2_631g", 2), ("h2", 1), ("h4", 2), ("tfim", 2),
               ("heisenberg_xxz", 2), ("fermi_hubbard", 2)]
    clean = _noiseless(runs)
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    labels = []
    for i, (h, L) in enumerate(systems):
        base = dict(hamiltonian=h, init="dmrg", entangler="LU", bond_dim=2, n_layers=L,
                    measurement_method="pauli")
        net = _find(clean, mode="network", **base)
        both = [r for r in _find(clean, mode="both", **base) if r["max_iterations"] == 2040]
        if h == "tfim":                                  # the noise-phase size, 8 sites
            net = [r for r in net if r["n_orb"] == 8]
        if not net:
            continue
        start = net[0]["start_error"]
        ax.plot(i - 0.18, start, "o", ms=8, mfc=SURFACE, mec=C_START, mew=2, zorder=3)
        ax.plot(i, min(r["min_error"] for r in net), "s", ms=8, color=C_NETWORK,
                mec=SURFACE, mew=1.5, zorder=3)
        if both:
            ax.plot(i + 0.18, min(r["min_error"] for r in both), "D", ms=8, color=C_BOTH,
                    mec=SURFACE, mew=1.5, zorder=3)
        else:
            ax.text(i + 0.18, start, "both:\nnot run", ha="center", va="bottom",
                    fontsize=7, color=INK_MUTED)
        labels.append(NAMES[h] + (f"\n({L} layer)" if L == 1 else "")
                      + ("\n(8 sites)" if h == "tfim" else ""))
    _style(ax, "", "energy error (Ha)",
           "TN-VQE on Cebule, QCMPS LU, D = 2, DMRG start, noiseless")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8, color=INK_MUTED)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=8, mfc=SURFACE, mec=C_START, mew=2,
               label="QCMPS alone (start)"),
        Line2D([], [], marker="s", ls="", ms=8, color=C_NETWORK,
               label="network only (best over networks / optimizers)"),
        Line2D([], [], marker="D", ls="", ms=8, color=C_BOTH,
               label="both: circuit + network (COBYLA, 2040 evaluations)")],
        frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    _save(fig, "tnvqe_by_system.png")


def _best_so_far(r):
    return np.minimum.accumulate(r["_cost"])


def plot_convergence(runs):
    """Best error so far vs evaluation: VQE vs TN-VQE (random start), LU vs AU (DMRG start)."""
    clean = _noiseless(runs)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), facecolor=SURFACE)
    for ax in axes:
        ax.set_facecolor(SURFACE)

    ax = axes[0]
    for seed, ls in ((0, "-"), (1, "--")):
        for mode, color, name in (("circuit", C_CIRCUIT, "VQE (circuit only)"),
                                  ("both", C_BOTH, "TN-VQE (both)")):
            rs = _find(clean, hamiltonian="h2_631g", init="random", seed=seed, mode=mode,
                       entangler="LU")
            for r in rs:
                ax.plot(_best_so_far(r), color=color, ls=ls, lw=2, label=f"{name}, seed {seed}")
    _style(ax, "cost evaluations", "energy error (Ha), best so far",
           "H2 / 6-31G, LU, random start")
    ax.legend(frameon=False, fontsize=7, labelcolor=INK)

    for ax, h in ((axes[1], "fermi_hubbard"), (axes[2], "heisenberg_xxz")):
        for ent, ls in (("LU", LS_LU), ("AU", LS_AU)):
            for r in _find(clean, hamiltonian=h, init="dmrg", mode="both", entangler=ent,
                           bond_dim=2, measurement_method="pauli"):
                if r["max_iterations"] == 2040:
                    ax.plot(_best_so_far(r), color=C_BOTH, ls=ls, lw=2, label=f"TN-VQE (both), {ent}")
        net = _find(clean, hamiltonian=h, init="dmrg", mode="network", entangler="LU", bond_dim=2)
        if net:
            ax.axhline(min(r["min_error"] for r in net), color=C_NETWORK, lw=1.5, ls=":",
                       label="network only, LU (final)")
        start = net[0]["start_error"] if net else None
        if start is not None:
            ax.axhline(start, color=INK_MUTED, lw=1, ls="--", label="QCMPS alone (start)")
        _style(ax, "cost evaluations", "", f"{NAMES[h]}, D = 2, DMRG start", logy=False)
        ax.legend(frameon=False, fontsize=7, labelcolor=INK)
    _save(fig, "tnvqe_convergence.png")


def plot_noise(runs):
    """Fermi-Hubbard both, LU, DMRG start: fake_aachen (4096 shots) vs noiseless."""
    base = dict(hamiltonian="fermi_hubbard", init="dmrg", mode="both", entangler="LU", bond_dim=2,
                measurement_method="pauli")
    noisy = [r for r in _find(runs, backend="fake_aachen", **base) if r["max_iterations"] == 2040]
    clean = [r for r in _find(runs, backend="default.qubit", **base) if r["max_iterations"] == 2040]
    if not noisy or not clean:
        return
    n, c = noisy[0], clean[0]
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(n["_cost"], color=C_NOISY, lw=0.8, alpha=0.6,
            label="fake_aachen, 4096 shots: measured energy per evaluation")
    ax.plot(c["_cost"], color=C_BOTH, lw=2, label="noiseless: energy per evaluation")
    ax.axhline(n["returned_error_exact"], color=C_NOISY, lw=1.5, ls="--",
               label=f"fake_aachen run, returned parameters evaluated noiselessly "
                     f"({n['returned_error_exact']:.3f})")
    ax.axhline(c["start_error"], color=INK_MUTED, lw=1, ls=":",
               label=f"QCMPS alone, start ({c['start_error']:.3f})")
    _style(ax, "cost evaluations", "energy error (Ha)",
           "Fermi-Hubbard, TN-VQE (both), LU, D = 2, DMRG start", logy=False)
    ax.legend(frameon=False, fontsize=7.5, labelcolor=INK)
    _save(fig, "tnvqe_noise_fermi_hubbard.png")


def plot_circuits(runs):
    """Circuits measured per evaluation: pauli vs grouped (Fermi-Hubbard both, same start)."""
    base = dict(hamiltonian="fermi_hubbard", init="dmrg", mode="both", entangler="LU",
                bond_dim=2, backend="default.qubit")
    pauli = [r for r in _find(runs, measurement_method="pauli", **base) if r["max_iterations"] == 2040]
    grouped = _find(runs, measurement_method="grouped", **base)
    if not pauli or not grouped:
        return
    p, g = pauli[0], grouped[0]
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(p["_circuits"], color=C_PAULI, lw=2, label="pauli: one circuit per term of H'")
    ax.plot(g["_circuits"], color=C_GROUPED, lw=2,
            label=f"grouped ({len(g['_circuits'])} evaluations)")
    _style(ax, "cost evaluations", "circuits per evaluation",
           "Fermi-Hubbard, TN-VQE (both), LU, D = 2: circuits measured per evaluation",
           logy=True)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    _save(fig, "tnvqe_circuits_per_evaluation.png")


# one fixed colour per system, the same as in the noise figures (noise_summary.py)
SYSTEM_COLORS = dict(zip(NAMES, SERIES))


def _local_sweep_error(hamiltonian, bond_dim, n_layers=2, entangler="LU"):
    """QCMPS alone after our local noiseless VQE (L-BFGS-B, DMRG start), from the sweeps."""
    import glob
    paths = glob.glob(f"simulation_results/[23]_*/results/sweep_{hamiltonian}_{entangler}"
                      "_L_BFGS_B_exact_init-dmrg.json")
    if not paths:
        return None
    for r in json.load(open(paths[0]))["grid"]:
        if r["bond_dim"] == bond_dim and r["n_layers"] == n_layers:
            return r["vqe_energy"] - r["exact_energy"]
    return None


# label placement (points) for the crowded corners of plot_where_it_helps
LABEL_OFFSETS = {("h2_631g", 2): (-10, -3, "right"), ("h2", 2): (8, -11, "left"), ("h2", 1): (8, -11, "left"), ("heisenberg_xxz", 2): (-10, 4, "right"),
                 ("fermi_hubbard", 2): (0, 10, "center"), ("fermi_hubbard", 4): (-10, -10, "right")}


def plot_qcmps_vs_floor(runs):
    """Does the QCMPS improve TN-VQE? Network only from the reference state (no variational circuit)
    vs QCMPS alone vs TN-VQE with the QCMPS (best noiseless run, DMRG start, LU, D = 2)."""
    systems = [("h2o_631g", 2), ("h2_631g", 2), ("h2", 1), ("h4", 2), ("tfim", 2),
               ("heisenberg_xxz", 2), ("fermi_hubbard", 2)]
    clean = _noiseless(runs)
    fig, ax = plt.subplots(figsize=(10, 4.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    labels = []
    for i, (h, L) in enumerate(systems):
        base = dict(hamiltonian=h, bond_dim=2, n_layers=L, measurement_method="pauli")
        floor = [r for r in _find(clean, init="reference", mode="network", entangler="LU", **base)
                 if h != "tfim" or r["n_orb"] == 8]
        tn = [r for r in _find(clean, init="dmrg", entangler="LU", **base) if r["mode"] in ("network", "both")
              and (h != "tfim" or r["n_orb"] == 8)]
        if not floor or not tn:
            continue
        ref0, ref1 = floor[0]["start_error"], min(r["min_error"] for r in floor)
        q0, q1 = tn[0]["start_error"], min(r["min_error"] for r in tn)
        ax.plot(i - 0.32, ref0, "o", ms=8, mfc=SURFACE, mec=C_FLOOR, mew=2, zorder=3)
        ax.plot(i - 0.12, ref1, "o", ms=9, color=C_FLOOR, mec=SURFACE, mew=1.5, zorder=4)
        ax.plot(i + 0.12, q0, "s", ms=9, color=C_START, mec=SURFACE, mew=1.5, zorder=3)
        ax.plot(i + 0.32, q1, "D", ms=9, color=C_BOTH, mec=SURFACE, mew=1.5, zorder=4)
        for x0, y0, x1, y1, c in ((i - 0.32, ref0, i - 0.12, ref1, C_FLOOR),
                                  (i + 0.12, q0, i + 0.32, q1, C_BOTH)):
            ax.plot([x0, x1], [y0, y1], color=c, lw=1, alpha=0.6, zorder=2)
        labels.append(NAMES[h] + ("\n(1 layer)" if L == 1 else "") + ("\n(8 sites)" if h == "tfim" else ""))
    _style(ax, "", "energy error (Ha)",
           "Does the QCMPS improve TN-VQE? (noiseless, LU, D = 2)")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8, color=INK_MUTED)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=8, mfc=SURFACE, mec=C_FLOOR, mew=2,
               label="reference state (Hartree-Fock / best basis state)"),
        Line2D([], [], marker="o", ls="", ms=8, color=C_FLOOR,
               label="reference state only + network (no variational circuit)"),
        Line2D([], [], marker="s", ls="", ms=8, color=C_START, label="QCMPS alone (DMRG start)"),
        Line2D([], [], marker="D", ls="", ms=8, color=C_BOTH,
               label="TN-VQE with the QCMPS (best run)")],
        frameon=False, fontsize=8, loc="upper left", labelcolor=INK, ncol=2)
    ax.set_ylim(top=40)
    _save(fig, "tnvqe_qcmps_vs_floor.png")


def plot_where_it_helps(runs):
    """Error before (QCMPS alone, DMRG start) vs after the TN-VQE (best noiseless run), per system."""
    systems = [("h2o_631g", 2), ("h2_631g", 2), ("h2", 1), ("h4", 2), ("tfim", 2),
               ("heisenberg_xxz", 2), ("fermi_hubbard", 2)]
    clean = _noiseless(runs)
    fig, ax = plt.subplots(figsize=(6.4, 5.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    lo, hi = 3e-4, 2.5
    ax.plot([lo, hi], [lo, hi], color=INK_MUTED, lw=1, ls="--", zorder=1)
    ax.text(1.2e-3, 1.75e-3, "no change", rotation=45, color=INK_MUTED, fontsize=8,
            ha="center", va="center")
    for h, L in systems:
        for D, marker, filled in ((2, "o", True), (4, "o", False)):
            rs = [r for r in _find(clean, hamiltonian=h, init="dmrg", entangler="LU", bond_dim=D,
                                   n_layers=L, measurement_method="pauli")
                  if r["mode"] in ("network", "both") and (h != "tfim" or r["n_orb"] == 8)]
            if not rs:
                continue
            x, y = rs[0]["start_error"], min(r["min_error"] for r in rs)
            color = SYSTEM_COLORS[h]
            ax.plot(x, y, marker, ms=10, color=color if filled else SURFACE, mec=color,
                    mew=2, zorder=3)
            label = NAMES[h] + (" (1 layer)" if L == 1 else "") + (" (8 sites)" if h == "tfim" else "")
            if D == 4:
                label = f"{NAMES[h]}, D = 4"
            dx, dy, ha = LABEL_OFFSETS.get((h, D), (8, 6, "left"))
            ax.annotate(label, (x, y), xytext=(dx, dy), ha=ha,
                        textcoords="offset points", fontsize=7.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    _style(ax, "QCMPS alone, DMRG start (energy error, Ha)",
           "after TN-VQE, best run (energy error, Ha)",
           "Where the network lowered the error (noiseless, LU)")
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=9, color=INK_MUTED, label="D = 2"),
        Line2D([], [], marker="o", ls="", ms=9, mfc=SURFACE, mec=INK_MUTED, mew=2,
               label="D = 4 (network only)")], frameon=False, fontsize=8, loc="upper left",
        labelcolor=INK)
    _save(fig, "tnvqe_where_it_helps.png")


def plot_vs_bond_dimension(runs):
    """Fermi-Hubbard and Heisenberg: adding the network at D = 2 vs a larger QCMPS (D = 4)."""
    clean = _noiseless(runs)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), facecolor=SURFACE)
    for ax, h in zip(axes, ("fermi_hubbard", "heisenberg_xxz")):
        ax.set_facecolor(SURFACE)
        base = dict(hamiltonian=h, init="dmrg", entangler="LU", n_layers=2,
                    measurement_method="pauli")
        def best(D, mode):
            rs = [r for r in _find(clean, bond_dim=D, mode=mode, **base)
                  if r["max_iterations"] in (2040, 10, 120)]
            return min(r["min_error"] for r in rs) if rs else None
        net2 = _find(clean, bond_dim=2, mode="network", **base)
        net4 = _find(clean, bond_dim=4, mode="network", **base)
        floor = [r for r in _find(clean, hamiltonian=h, init="reference", mode="network", entangler="LU",
                                  bond_dim=2)]
        rows = [("Reference state only + network (no variational circuit)",
                 min(r["min_error"] for r in floor) if floor else None, C_FLOOR),
                ("D = 2, QCMPS alone (DMRG start)", net2[0]["start_error"] if net2 else None, C_START),
                ("D = 2 + network only", best(2, "network"), C_NETWORK),
                ("D = 2 + network and circuit (both)", best(2, "both"), C_BOTH),
                ("D = 4, QCMPS alone (DMRG start)", net4[0]["start_error"] if net4 else None, C_START),
                ("D = 4, QCMPS alone after local VQE*", _local_sweep_error(h, 4), C_CIRCUIT),
                ("D = 4 + network only", best(4, "network"), C_NETWORK)]
        rows = [r for r in rows if r[1] is not None]
        ys = np.arange(len(rows))[::-1]
        for y, (name, val, color) in zip(ys, rows):
            ax.hlines(y, 0, val, color=GRID, lw=2, zorder=1)
            ax.plot(val, y, "o", ms=9, color=color, mec=SURFACE, mew=1.5, zorder=3)
            ax.text(val, y + 0.28, f"{val:.3g}", ha="center", fontsize=7.5, color=INK)
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in rows], fontsize=8, color=INK_MUTED)
        _style(ax, "energy error (Ha)", "", NAMES[h], logy=False)
        ax.set_xlim(0, max(r[1] for r in rows) * 1.12)
        ax.set_ylim(-0.6, len(rows) - 0.25)
        ax.grid(False, axis="y")
    fig.text(0.01, -0.04, "* our local noiseless VQE (L-BFGS-B, exact gradient), not a Cebule run. "
             "Cebule runs: 2040 evaluations (both), ExcitationSolve or COBYLA (network only).",
             fontsize=7.5, color=INK_MUTED)
    fig.tight_layout()
    _save(fig, "tnvqe_vs_bond_dimension.png")


def plot_error_vs_circuits(runs):
    """H2 / 6-31G, random start: best error vs circuits measured so far, VQE vs TN-VQE."""
    clean = _noiseless(runs)
    fig, ax = plt.subplots(figsize=(8, 4.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for seed, ls in ((0, "-"), (1, "--")):
        for r in _find(clean, hamiltonian="h2_631g", init="random", seed=seed, entangler="LU"):
            if r["mode"] == "both" and r["_circuits"] is not None:
                x = np.cumsum(r["_circuits"])
                ax.plot(x, _best_so_far(r), color=C_BOTH, ls=ls, lw=2,
                        label=f"TN-VQE (both), seed {seed}")
            elif r["mode"] == "circuit":
                # circuit mode keeps the network at the identity, so H' = H and every
                # evaluation measures the h_terms terms of H (Cebule does not record it here)
                x = np.arange(1, len(r["_cost"]) + 1) * r["h_terms"]
                ax.plot(x, _best_so_far(r), color=C_CIRCUIT, ls=ls, lw=2,
                        label=f"VQE (circuit only), seed {seed}")
    ax.set_xscale("log")
    _style(ax, "circuits measured so far (pauli measurement)", "energy error (Ha), best so far",
           "H2 / 6-31G, LU, random start: error vs measurement cost")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.text(0.01, -0.06, "VQE: 185 circuits per evaluation (the terms of H; Cebule does not record "
             "circuit counts in circuit mode). TN-VQE: counts recorded by Cebule.",
             fontsize=7.5, color=INK_MUTED)
    _save(fig, "tnvqe_error_vs_circuits.png")


def plot_measurement_growth(runs):
    """Circuits per evaluation divided by the terms of H, during each both-mode run (DMRG start)."""
    clean = _noiseless(runs)
    fig, ax = plt.subplots(figsize=(8, 4.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for h in ("h2o_631g", "h2_631g", "heisenberg_xxz", "fermi_hubbard"):
        rs = [r for r in _find(clean, hamiltonian=h, init="dmrg", mode="both", entangler="LU",
                               bond_dim=2, measurement_method="pauli")
              if r["max_iterations"] == 2040 and r["_circuits"] is not None]
        for r in rs:
            ratio = r["_circuits"] / r["h_terms"]
            ax.plot(ratio, color=SYSTEM_COLORS[h], lw=1.8,
                    label=f"{NAMES[h]} ({r['h_terms']} terms in H)")
    _style(ax, "cost evaluations", "circuits per evaluation / terms of H",
           "TN-VQE (both): measurement cost during the optimisation (pauli)", logy=False)
    ax.axhline(1, color=INK_MUTED, lw=1, ls="--")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    _save(fig, "tnvqe_measurement_growth.png")


# ----------------------------------------------------------------------------
# What the network costs, where the gain comes from, how far the angles move
# ----------------------------------------------------------------------------
# marker = what was optimised; colour = system; hollow = D = 4
MODE_MARKERS = [("o", "network only (Givens, 1 layer)"), ("s", "network only (Givens, 2 layers)"),
                ("^", "network only (number-preserving)"), ("D", "circuit + network (both)")]


def _run_marker(r):
    if r["mode"] == "both":
        return "D"
    if r["tn_ansatz"] == "number_preserving":
        return "^"
    return "s" if r["n_layers_tn"] == 2 else "o"


def _network_runs(runs):
    """Noiseless LU runs that optimise the network from a QCMPS start (DMRG; for the 3- and
    6-site TFIM, our local QCMPS VQE), measuring one circuit per term of H'."""
    return [r for r in _find(_noiseless(runs), entangler="LU", measurement_method="pauli")
            if r["mode"] in ("network", "both") and r["init"] in ("dmrg", "qcmps")]


def _gain(r):
    """Error of the returned parameters over the error at the start (1 = no gain)."""
    return r["returned_error_exact"] / r["start_error"]


def _mark(ax, x, y, r, ms=8):
    color = SYSTEM_COLORS[r["hamiltonian"]]
    if r["bond_dim"] == 2:
        ax.plot(x, y, _run_marker(r), ms=ms, color=color, mec=SURFACE, mew=1.5, zorder=3)
    else:
        ax.plot(x, y, _run_marker(r), ms=ms, mfc=SURFACE, mec=color, mew=2, zorder=3)


def _system_label(h, rs):
    if h == "tfim":
        sites = sorted({r["n_orb"] for r in rs if r["hamiltonian"] == "tfim"})
        return f"TFIM ({', '.join(map(str, sites))} sites)"
    return NAMES[h] + (" (1 layer)" if h == "h2" else "")


def _legend_handles(rs):
    systems = [Line2D([], [], marker="o", ls="", ms=8, color=SYSTEM_COLORS[h], mec=SURFACE,
                      label=_system_label(h, rs))
               for h in NAMES if any(r["hamiltonian"] == h for r in rs)]
    shapes = [Line2D([], [], marker=m, ls="", ms=8, color=INK_MUTED, mec=SURFACE, label=label)
              for m, label in MODE_MARKERS]
    shapes.append(Line2D([], [], marker="o", ls="", ms=8, mfc=SURFACE, mec=INK_MUTED, mew=2,
                         label="hollow: D = 4"))
    return systems, shapes


def _fig_legends(fig, rs, y):
    """Two legends under the panels: colour = system, marker = what was optimised."""
    systems, shapes = _legend_handles(rs)
    for handles, title, loc, x, ncol in ((systems, "system (colour)", "upper left", 0.04, 4),
                                         (shapes, "what was optimised (marker)", "upper right", 0.99, 2)):
        leg = fig.legend(handles=handles, title=title, loc=loc, bbox_to_anchor=(x, y), ncol=ncol,
                         frameon=False, fontsize=8, labelcolor=INK, alignment="left",
                         title_fontsize=8)
        leg.get_title().set_color(INK_MUTED)


def _gain_ylim(ax, rs):
    ax.set_ylim(min(0.4, min(_gain(r) for r in rs) - 0.05), 1.05)


def _no_gain_line(ax):
    ax.axhline(1, color=INK_MUTED, lw=1, ls="--", zorder=1)


def plot_network_cost_vs_gain(runs):
    """Per run: growth of H' over H (terms, 1-norm, longer Pauli strings) vs the error ratio."""
    rs = _network_runs(runs)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True, facecolor=SURFACE)
    panels = [(lambda r: r["hprime_terms"] / r["h_terms"], "terms of H' / terms of H",
               "Circuits to measure", True),
              (lambda r: r["hprime_norm"] / r["h_norm"], "1-norm of H' / 1-norm of H",
               "Shots for a given precision", False),
              (lambda r: 100 * r["heavy_share"],
               "share of H' (by |coefficient|) on Pauli strings\nlonger than any term of H (%)",
               "Longer Pauli strings", False)]
    for ax, (fx, xlabel, title, logx) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        _no_gain_line(ax)
        for r in rs:
            _mark(ax, fx(r), _gain(r), r)
        _style(ax, xlabel, "", title, logy=False)
        if logx:
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("error after / error before\n(1 = no gain)", color=INK_MUTED)
    _gain_ylim(axes[0], rs)
    fig.suptitle("What the network costs vs what it gains (noiseless, LU, QCMPS start)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    _fig_legends(fig, rs, 0.0)
    fig.text(0.01, -0.2, "Each point is one Cebule run; the cost is that of the returned network. "
             "Shots for precision ε grow at most as (1-norm / ε)². Identity term left out of the "
             "1-norm.", fontsize=7.5, color=INK_MUTED)
    _save(fig, "tnvqe_network_cost_vs_gain.png")


def plot_gain_split(runs):
    """Both-mode runs, recomputed noiselessly: the final circuit with the network removed, the
    final network on the starting circuit, and both together, each relative to the start."""
    order = list(NAMES)
    rs = sorted(_find(_noiseless(runs), mode="both", entangler="LU", measurement_method="pauli"),
                key=lambda r: (r["init"] == "random", order.index(r["hamiltonian"]), r["n_orb"],
                               str(r["seed"])))
    # one bar per (label, colour, hatched); the hatched one is a separate network-only run
    bars = [("final circuit, network removed (H)", C_CIRCUIT, False),
            ("starting circuit, final network (H')", C_NETWORK, False),
            ("network optimised alone (separate run, same start; where run)", C_NETWORK, True),
            ("final circuit + final network (the run)", C_BOTH, False)]
    width = 0.2
    offsets = (np.arange(len(bars)) - (len(bars) - 1) / 2) * width
    fig, ax = plt.subplots(figsize=(12, 4.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    labels, top = [], 1.0
    for i, r in enumerate(rs):
        d = r["_dir"]
        def err(phi, H):
            return _energy(d, phi, *H) + r["_offset"] - r["_exact"]
        start = err(r["_phi_init"], r["_h"])
        alone = [a for a in _find(_noiseless(runs), hamiltonian=r["hamiltonian"], init=r["init"],
                                  mode="network", entangler="LU", bond_dim=r["bond_dim"],
                                  n_orb=r["n_orb"], n_layers=r["n_layers"],
                                  measurement_method="pauli")]
        vals = [err(r["_phi"], r["_h"]), err(r["_phi_init"], r["_hprime"]),
                min(a["min_error"] for a in alone) if alone else None, r["returned_error_exact"]]
        for k, (dx, val, (_, color, hatched)) in enumerate(zip(offsets, vals, bars)):
            if val is None:
                continue
            y = val / start
            top = max(top, y)
            if hatched:
                ax.bar(i + dx, y, width, facecolor=SURFACE, edgecolor=color, hatch="////",
                       lw=1.2, zorder=2)
            else:
                ax.bar(i + dx, y, width, color=color, edgecolor=SURFACE, lw=1.5, zorder=2)
            if k == len(bars) - 1:                       # the run's own result
                ax.text(i + dx, y + 0.02, f"×{y:.2f}" if y >= 0.1 else f"×{y:.1g}",
                        ha="center", va="bottom", fontsize=7, color=INK, zorder=4,
                        bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.6))
        name = NAMES[r["hamiltonian"]]
        if r["hamiltonian"] == "tfim":
            name += f", {r['n_orb']} sites"
        if r["init"] == "random":
            name += f"\nrandom, seed {r['seed']}"
        labels.append(f"{name}\n{start:.2g} Ha at start")
    n_qcmps = sum(r["init"] != "random" for r in rs)
    if 0 < n_qcmps < len(rs):
        ax.axvline(n_qcmps - 0.5, color=GRID, lw=1.5)
    _style(ax, "", "error / error at the start (1 = no gain)",
           "Where the gain of TN-VQE (both) comes from (noiseless, LU, D = 2)", logy=False)
    ax.axhline(1, color=INK_MUTED, lw=1, ls="--", zorder=3)
    ax.text(len(rs) - 0.5, 1.01, "start", ha="right", va="bottom", fontsize=7.5, color=INK_MUTED)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.5, color=INK_MUTED)
    ax.set_xlim(-0.5, len(rs) - 0.5)
    ax.set_ylim(0, top * 1.1)
    ax.grid(False, axis="x")
    fig.legend(handles=[Patch(facecolor=SURFACE, edgecolor=c, hatch="////", lw=1.2, label=lab)
                        if h else Patch(color=c, label=lab) for lab, c, h in bars],
               frameon=False, fontsize=8, loc="upper left", labelcolor=INK, ncol=4,
               bbox_to_anchor=(0.01, -0.02))
    fig.text(0.01, -0.1, "All four energies are noiseless statevector values of the returned "
             "parameters. The TFIM runs start from our local QCMPS VQE; H2O, H2, Fermi-Hubbard and "
             "Heisenberg from DMRG.", fontsize=7.5, color=INK_MUTED)
    _save(fig, "tnvqe_gain_split.png")


def _wrap(theta):
    return (np.asarray(theta) + np.pi) % (2 * np.pi) - np.pi


def plot_angles_vs_gain(runs):
    """Largest network angle at the end vs the error ratio, and the angles during the
    both-mode runs (at the best point so far)."""
    rs = _network_runs(runs)
    fig = plt.figure(figsize=(13, 5.4), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1, 1], wspace=0.3, hspace=0.6)
    ax = fig.add_subplot(gs[:, 0])
    ax.set_facecolor(SURFACE)
    _no_gain_line(ax)
    for r in rs:
        _mark(ax, np.abs(_wrap(r["_theta"])).max(), _gain(r), r)
    _style(ax, "largest network angle |theta| at the end (rad)",
           "error after / error before (1 = no gain)", "Network angles vs gain", logy=False)
    ax.set_xticks(np.arange(5) * np.pi / 4)
    ax.set_xticklabels(["0", "π/4", "π/2", "3π/4", "π"])
    _gain_ylim(ax, rs)

    traces = []
    for h in ("fermi_hubbard", "heisenberg_xxz", "h2_631g", "h2o_631g"):
        both = [r for r in rs if r["hamiltonian"] == h and r["mode"] == "both"
                and r["init"] == "dmrg" and r.get("_theta_path") is not None]
        if both:
            traces.append(both[0])
    for k, r in enumerate(traces):
        a = fig.add_subplot(gs[k // 2, 1 + k % 2])
        a.set_facecolor(SURFACE)
        a.plot(r["_theta_path"], color=SYSTEM_COLORS[r["hamiltonian"]], lw=1.2, alpha=0.75)
        _style(a, "cost evaluations" if k >= 2 else "", "angle (rad)" if k % 2 == 0 else "",
               f"{NAMES[r['hamiltonian']]}: error ×{_gain(r):.2f}", logy=False)
        a.title.set_fontsize(9.5)
        lo, hi = a.get_ylim()
        ticks = np.arange(np.floor(lo / (np.pi / 2)), np.ceil(hi / (np.pi / 2)) + 1) * np.pi / 2
        a.set_yticks(ticks)
        a.set_yticklabels([{-2: "-π", -1: "-π/2", 0: "0", 1: "π/2", 2: "π"}.get(int(round(t / (np.pi / 2))),
                                                                              f"{t:.1f}") for t in ticks])
    _fig_legends(fig, rs, 0.02)
    fig.text(0.42, 0.97, "Right: the 12 network angles during TN-VQE (both), DMRG start, at the "
             "best point so far", fontsize=9, color=INK_MUTED)
    fig.text(0.01, -0.2, "Where the error does not change, the energy does not depend on those "
             "angles and the optimiser can leave them anywhere (COBYLA's first step moves each "
             "parameter by 1 rad).", fontsize=7.5, color=INK_MUTED)
    _save(fig, "tnvqe_angles_vs_gain.png")


if __name__ == "__main__":
    runs = collect()
    write_csv(runs, OUT_DIR / "summary_runs.csv")
    plot_by_system(runs)
    plot_convergence(runs)
    plot_noise(runs)
    plot_circuits(runs)
    plot_where_it_helps(runs)
    plot_qcmps_vs_floor(runs)
    plot_vs_bond_dimension(runs)
    plot_error_vs_circuits(runs)
    plot_measurement_growth(runs)
    plot_network_cost_vs_gain(runs)
    plot_gain_split(runs)
    plot_angles_vs_gain(runs)
