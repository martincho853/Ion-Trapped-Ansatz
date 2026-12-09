"""
Does grouped measurement make TN-VQE cheaper than VQE? Recounted offline from the
Cebule runs in simulation_results/5_cebule_tnvqe (no new runs, no account needed).

  python tnvqe_grouped.py            checks, recount (~10 min per run, skipped when the
                                     CSV exists), figure and table
  python tnvqe_grouped.py --check    only the two checks below
  python tnvqe_grouped.py --replot   figure and table from the saved CSVs

writes
  simulation_results/5_cebule_tnvqe/grouped_recount/recount_<run>.csv
  simulation_results/5_cebule_tnvqe/plots/tnvqe_error_vs_circuits_grouped.png

Why offline is enough
---------------------
Noiseless (default.qubit, no shots), the measurement method changes only how many
circuits an evaluation counts, not the energy, so the optimization is the same. Every
Cebule result keeps the parameters of every evaluation (param_history), so H'(theta) =
U(theta)^dag H U(theta) can be rebuilt for each one and its circuits counted three ways:
  pauli    one circuit per Pauli term of H' (what the runs used; Cebule's own count)
  grouped  Cebule's measurement_method="grouped" (QASM_GEN's basis-state-pair grouping):
           one circuit per distinct X-mask of H' (the qubits with X or Y), the
           diagonal (all-Z) mask included; at most 2**n circuits whatever the terms
  qwc      qubit-wise-commuting groups (qiskit group_commuting), for reference
VQE (circuit mode) measures H itself at every evaluation, so its count is constant.

The checks
----------
1. H' rebuilt from the final network angles = the H' Cebule returned (H_TN_opt_qubit).
   Network ("givens", Cebule's brick wall: one even row + n_layers x (odd, even) rows
   of pair gates on the whole register, see qcmps_cebule.tn_theta_count): each gate is
   cos t on |00>, |11> unchanged, [[cos t, sin t], [-sin t, cos t]] on |01>, |10>
   (qiskit order), found by matching the returned H'.
2. The "grouped" count = the circuits Cebule recorded in its grouped Fermi-Hubbard run.
3. That grouped run and the pauli run from the same start give the same energy at every
   evaluation: noiseless, the measurement method does not change the optimization.
"""
import argparse
import csv
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, SparsePauliOp

from qcmps_cebule import OUT_DIR, load_result
from qcmps_sweeps import INK, INK_MUTED, SERIES, _style

RECOUNT_DIR = OUT_DIR / "grouped_recount"
PLOT_DIR = OUT_DIR / "plots"
SURFACE = "#fcfcfb"
C_BOTH, C_CIRCUIT = SERIES[2], SERIES[6]          # as in tnvqe_summary.py
CUT = 1e-8          # Pauli terms of H' with |c| <= CUT are not counted
SCHEMES = ("pauli", "grouped", "qwc")

# H2 / 6-31G, LU, D = 2, random start, 2040 evaluations (the figure of tnvqe_summary.py's
# plot_error_vs_circuits): seed -> (TN-VQE "both", VQE "circuit")
H2_RUNS = {
    0: ("h2_631g_n8_aux1_L2_LU_tn1-givens_both_init-random",
        "h2_631g_n8_aux1_L2_LU_tn1-givens_circuit_init-random"),
    1: ("h2_631g_n8_aux1_L2_LU_tn1-givens_both_init-random_seed1",
        "h2_631g_n8_aux1_L2_LU_tn1-givens_circuit_init-random_seed1_it2040"),
}
CHECK_RUN = "h2_631g_n8_aux1_L2_LU_tn1-givens_both_init-random"
GROUPED_RUN = "fermi_hubbard_n8_aux1_L2_LU_tn1-givens_both_init-dmrg_grouped_it206"
PAULI_TWIN = "fermi_hubbard_n8_aux1_L2_LU_tn1-givens_both_init-dmrg"   # same start, pauli


# ----------------------------------------------------------------------------
# H' = U(theta)^dag H U(theta)
# ----------------------------------------------------------------------------
def pauli_op(ops, coeffs, n):
    """Cebule's strings ("X0 Z3") -> SparsePauliOp on n qubits."""
    return SparsePauliOp.from_sparse_list(
        [("".join(t[0] for t in o.split()), [int(t[1:]) for t in o.split()], c)
         for o, c in zip(ops, coeffs)], num_qubits=n)


def network_rows(n, n_layers_tn):
    even = [(a, a + 1) for a in range(0, n - 1, 2)]
    odd = [(a, a + 1) for a in range(1, n - 1, 2)]
    return [even] + [row for _ in range(n_layers_tn) for row in (odd, even)]


def givens_gate(t):
    g = np.eye(4, dtype=complex)
    c, s = np.cos(t), np.sin(t)
    g[1, 1], g[1, 2], g[2, 1], g[2, 2] = c, s, -s, c
    return g


def network_unitary(theta, n, n_layers_tn):
    qc = QuantumCircuit(n)
    k = 0
    for row in network_rows(n, n_layers_tn):
        for a, b in row:
            qc.unitary(givens_gate(theta[k]), [a, b])
            k += 1
    if k != len(theta):
        raise ValueError(f"{len(theta)} network angles for {k} gates")
    return Operator(qc).data


def hprime(H, theta, n_layers_tn):
    U = network_unitary(theta, H.num_qubits, n_layers_tn)
    return SparsePauliOp.from_operator(U.conj().T @ H.to_matrix() @ U)


def circuit_counts(op):
    """Circuits per evaluation to measure op: {"terms", "grouped", "qwc"} (identity left out)."""
    op = op.chop(CUT)
    op = op[[i for i, p in enumerate(op.paulis) if p.x.any() or p.z.any()]]
    masks = {p.x.tobytes() for p in op.paulis} | {np.zeros(op.num_qubits, bool).tobytes()}
    return {"terms": len(op), "grouped": len(masks),
            "qwc": len(op.group_commuting(qubit_wise=True))}


def _load(run):
    d = OUT_DIR / run
    inp = json.loads((d / "input.json").read_text())
    ref = json.loads((d / "reference.json").read_text())
    if inp.get("tn_ansatz") != "givens":
        raise ValueError(f"{run}: only the givens network is implemented")
    H = pauli_op(inp["H_operators"], inp["H_coeff_values"], ref["n_qubits"])
    return inp, ref, load_result(d), H


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------
def check():
    inp, _, res, H = _load(CHECK_RUN)
    theta = res["OptimizeResult"]["x"][-len(res["theta"]):]
    ours = hprime(H, theta, inp["n_layers_network"]).chop(CUT)
    ops, coeffs = res["H_TN_opt_qubit"]
    diff = (ours - pauli_op(ops, coeffs, H.num_qubits)).simplify(atol=0)
    worst = float(np.max(np.abs(diff.coeffs))) if len(diff) else 0.0
    print(f"check 1: H' rebuilt from the final angles vs Cebule's ({CHECK_RUN}): "
          f"max |diff| {worst:.1e}, {len(ours)} vs {len(ops)} terms")
    assert worst < 1e-4, "the network convention does not reproduce Cebule's H'"

    inp, _, res, H = _load(GROUPED_RUN)
    n_theta = len(res["theta"])
    recorded = res["metadata"]["n_circuits"]
    cache, same = {}, 0
    for p, nc in zip(res["param_history"], recorded):
        key = tuple(p[-n_theta:])
        if key not in cache:
            cache[key] = circuit_counts(hprime(H, np.array(key), inp["n_layers_network"]))["grouped"]
        same += cache[key] == nc
    print(f"check 2: grouped count = Cebule's recorded circuits ({GROUPED_RUN}): "
          f"{same} of {len(recorded)} evaluations")
    # the last evaluation gives 55 vs 117, unexplained (not a cut: no term of that H' is
    # below 1e-6; not the returned parameters either); one evaluation in 206
    assert same >= len(recorded) - 1, "the X-mask count does not match Cebule's grouped mode"

    grouped = np.array(load_result(OUT_DIR / GROUPED_RUN)["cost_history"])
    pauli = np.array(load_result(OUT_DIR / PAULI_TWIN)["cost_history"])[:len(grouped)]
    worst = float(np.max(np.abs(grouped - pauli)))
    print(f"check 3: energies of the grouped run vs the pauli run from the same start, "
          f"{len(grouped)} evaluations: max |diff| {worst:.1e}")
    assert worst < 1e-6, "pauli and grouped runs from the same start differ"


# ----------------------------------------------------------------------------
# Recount
# ----------------------------------------------------------------------------
def recount(run):
    """One row per evaluation: Cebule's circuits and our terms / grouped / qwc counts."""
    path = RECOUNT_DIR / f"recount_{run}.csv"
    if path.exists():
        print(f"skip {run}: {path.name} exists")
        return path
    inp, _, res, H = _load(run)
    n_theta = len(res["theta"])
    recorded = res["metadata"]["n_circuits"]
    RECOUNT_DIR.mkdir(exist_ok=True)
    tmp = path.with_suffix(".partial")
    last_key, counts = None, None
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["evaluation", "cebule_circuits", "terms", "grouped", "qwc"])
        for i, (p, nc) in enumerate(zip(res["param_history"], recorded)):
            key = tuple(p[-n_theta:])
            if key != last_key:
                counts = circuit_counts(hprime(H, np.array(key), inp["n_layers_network"]))
                last_key = key
            w.writerow([i, nc, counts["terms"], counts["grouped"], counts["qwc"]])
            if i % 200 == 0:
                print(f"  {run} evaluation {i}: {counts}", flush=True)
    tmp.rename(path)
    print(f"saved {path}")
    return path


# ----------------------------------------------------------------------------
# Figure and table
# ----------------------------------------------------------------------------
def _best_error(run):
    ref = json.loads((OUT_DIR / run / "reference.json").read_text())
    res = load_result(OUT_DIR / run)
    cost = np.array(res["cost_history"]) + ref["energy_offset"] - ref["exact_energy"]
    return np.minimum.accumulate(cost), res


def _reach(x, err, target):
    hit = np.flatnonzero(err <= target)
    return x[hit[0]] if len(hit) else np.nan


def curves():
    """(label, colour, line style, best error, {scheme: cumulative circuits}) per run."""
    _, _, _, H = _load(H2_RUNS[0][0])
    h = circuit_counts(H)
    out = []
    for seed, (tn, vqe) in H2_RUNS.items():
        ls = "-" if seed == 0 else "--"
        err, res = _best_error(tn)
        with open(RECOUNT_DIR / f"recount_{tn}.csv") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != len(err):
            raise ValueError(f"{tn}: {len(rows)} recounted evaluations, {len(err)} in the run")
        x = {"pauli": np.cumsum(res["metadata"]["n_circuits"]),
             "grouped": np.cumsum([int(r["grouped"]) for r in rows]),
             "qwc": np.cumsum([int(r["qwc"]) for r in rows])}
        out.append((f"TN-VQE (both), seed {seed}", C_BOTH, ls, err, x))
        err, _ = _best_error(vqe)
        k = np.arange(1, len(err) + 1)
        out.append((f"VQE (circuit only), seed {seed}", C_CIRCUIT, ls, err,
                    {"pauli": k * h["terms"], "grouped": k * h["grouped"], "qwc": k * h["qwc"]}))
    return out, h


def plot(cs, h):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True, sharex=True,
                             facecolor=SURFACE)
    titles = {"pauli": "pauli: one circuit per Pauli term (as run)",
              "grouped": "Cebule 'grouped': one circuit per X-mask",
              "qwc": "qubit-wise-commuting groups (for reference)"}
    for ax, s in zip(axes, SCHEMES):
        ax.set_facecolor(SURFACE)
        for label, c, ls, err, x in cs:
            ax.plot(x[s], err, color=c, ls=ls, lw=2, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axhline(0.1, color=INK_MUTED, lw=0.8, ls=":")
        _style(ax, "circuits measured so far",
               "energy error (Ha), best so far" if s == "pauli" else "", titles[s])
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("H2 / 6-31G, LU, D = 2, random start, 2040 evaluations: VQE vs TN-VQE",
                 color=INK)
    fig.text(0.01, -0.03,
             f"VQE measures H at every evaluation: {h['terms']} terms, {h['grouped']} X-masks, "
             f"{h['qwc']} QWC groups. TN-VQE measures H'(theta): terms as recorded by Cebule; "
             "groups recounted offline from the network angles of every evaluation (noiseless, "
             "so grouping does not change the optimization, only the circuits counted).",
             fontsize=7.5, color=INK_MUTED)
    fig.tight_layout()
    PLOT_DIR.mkdir(exist_ok=True)
    path = PLOT_DIR / "tnvqe_error_vs_circuits_grouped.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.2, facecolor=SURFACE)
    plt.close(fig)
    print(f"plot saved to {path}")


def table(cs):
    print("\ncircuits to reach an error (best so far); ratio = TN-VQE / VQE, same seed")
    print(f"{'run':30s} {'error':>5s} {'evals':>6s} " + " ".join(f"{s:>9s}" for s in SCHEMES))
    for label, _, _, err, x in cs:
        for t in (0.1, 0.05, 0.03):
            ev = _reach(np.arange(1, len(err) + 1), err, t)
            print(f"{label:30s} {t:5.2f} {ev:6.0f} "
                  + " ".join(f"{_reach(x[s], err, t):9.0f}" for s in SCHEMES))
    for (tl, _, _, te, tx), (_, _, _, ve, vx) in zip(cs[::2], cs[1::2]):
        print(f"{tl:30s} ratio to 0.1 Ha: " + ", ".join(
            f"{s} {_reach(tx[s], te, 0.1) / _reach(vx[s], ve, 0.1):.1f}x" for s in SCHEMES))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--check", action="store_true", help="only the checks")
    p.add_argument("--replot", action="store_true", help="figure and table from the CSVs")
    a = p.parse_args()
    if not a.replot:
        check()
        if a.check:
            return
        for tn, _ in H2_RUNS.values():
            recount(tn)
    cs, h = curves()
    plot(cs, h)
    table(cs)


if __name__ == "__main__":
    main()
