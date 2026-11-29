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
LS_LU, LS_AU = "-", "--"            # entangler = line style; the colour stays the method's


# ----------------------------------------------------------------------------
# Collect
# ----------------------------------------------------------------------------
def _pauli_op(ops, coeffs, n):
    return SparsePauliOp.from_sparse_list(
        [("".join(t[0] for t in o.split()), [int(t[1:]) for t in o.split()], c)
         for o, c in zip(ops, coeffs)], num_qubits=n)


def _exact_energy_of_result(run_dir, res):
    qc = qasm3.loads((run_dir / "ansatz.qasm").read_text())
    params = sorted(qc.parameters, key=lambda p: p.name)
    psi = Statevector(qc.assign_parameters(dict(zip(params, res["phi"]))))
    ops, coeffs = res["H_TN_opt_qubit"]
    return float(np.real(psi.expectation_value(_pauli_op(ops, coeffs, qc.num_qubits))))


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
                     _cost=cost, _circuits=nc)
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


if __name__ == "__main__":
    runs = collect()
    write_csv(runs, OUT_DIR / "summary_runs.csv")
    plot_by_system(runs)
    plot_convergence(runs)
    plot_noise(runs)
    plot_circuits(runs)
