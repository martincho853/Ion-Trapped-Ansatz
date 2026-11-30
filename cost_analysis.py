"""
Cost of the QCMPS runs: TN-VQE and VQE on quantum hardware vs classical methods.

  python cost_analysis.py            # everything
  python cost_analysis.py --quantum  # skip the classical timings (reuse the csv)

Writes simulation_results/6_cost_analysis/
  classical_timings.csv   exact diagonalization and DMRG, wall time on this machine
  quantum_costs.csv       per run: measurement groups, evaluations, estimated price
  cost_comparison.png     the figure

Everything quantum here is an ESTIMATE built from three measured inputs (the Cebule
runs: evaluations, Pauli terms of H' per evaluation, gate counts) and published
prices (PRICES below, with their source). It is not a hardware measurement.
Assumptions, all in one place:
  - each evaluation measures every qubit-wise-commuting group of H (VQE) or H'
    (TN-VQE) with SHOTS shots; groups of H' per evaluation = Pauli terms of H' in
    that evaluation (Cebule's count) x groups/terms of the run's final H';
  - IBM: billed seconds per evaluation = 11 + 1.125 x groups, the fit MQS made to
    their own billed ibm_aachen jobs at 4096 shots (qpubench, ibm_tn-vqe_qesem);
  - Braket: one task per group, $0.30 per task + price per shot;
  - Quantinuum: HQC per group = 5 + C (N1q + 10 N2q + 5 Nm) / 5000, at a price per
    HQC derived from the Azure Premium plan (175,000 USD for 17,000 HQC a month);
  - classical: one core of an AWS c7i at its on-demand price.
"""
import argparse
import csv
import json
import pathlib
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "simulation_results" / "6_cost_analysis"
CEBULE = HERE / "simulation_results" / "5_cebule_tnvqe"
SHOTS = 4096

PRICES = {   # USD; checked 2026-11-30
    "ibm_per_second": 96 / 60,          # IBM Quantum pay-as-you-go, $96/min (ibm.com/quantum/pricing)
    "braket_task": 0.30,                # Amazon Braket, per task (aws.amazon.com/braket/pricing)
    "braket_shot_iqm_garnet": 0.00145,
    "braket_shot_ionq_forte": 0.08,
    "quantinuum_per_hqc": 175000 / 17000,   # derived: Azure Premium plan, 17k HQC/month
    "cpu_core_hour": 0.1785 / 4,        # AWS c7i.xlarge on demand, us-east-1, 4 vCPU
}

SYSTEMS = [("h2o_631g", 8, 2), ("h2_631g", 8, 2), ("h2", 4, 1), ("h4", 8, 2),
           ("tfim", 8, 2), ("heisenberg_xxz", 8, 2), ("fermi_hubbard", 8, 2)]


# ----------------------------------------------------------------------------
# Classical
# ----------------------------------------------------------------------------
def classical_timings(repeats=3, bond_dims=(2, 4, 16)):
    from qcmps_core import best_mps_for, get_model, ground_energy
    rows = []
    for h, n_orb, _ in SYSTEMS:
        m = get_model(h, n_orb, 0)
        n_el = m["n_electrons"] if m["penalty"] > 0 else None
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            exact = ground_energy(m["H_small"], n_el)
            times.append(time.perf_counter() - t0)
        rows.append(dict(hamiltonian=h, n_orb=n_orb, method="exact diagonalization", bond_dim="",
                         seconds=min(times), error=0.0))
        for D in bond_dims:
            t0 = time.perf_counter()
            e, _ = best_mps_for(m["H_small"], D)
            rows.append(dict(hamiltonian=h, n_orb=n_orb, method="DMRG (10 starts)", bond_dim=D,
                             seconds=time.perf_counter() - t0, error=e - exact))
        print(f"{h}: exact {min(times):.3g} s")
    for r in rows:
        r["usd"] = r["seconds"] / 3600 * PRICES["cpu_core_hour"]
    return rows


# ----------------------------------------------------------------------------
# Quantum
# ----------------------------------------------------------------------------
def _op(ops, coeffs, n):
    from qiskit.quantum_info import SparsePauliOp
    return SparsePauliOp.from_sparse_list(
        [("".join(t[0] for t in o.split()), [int(t[1:]) for t in o.split()], c)
         for o, c in zip(ops, coeffs)], num_qubits=n)


def _groups(op):
    return len(op.group_commuting(qubit_wise=True))


def _gates(res):
    """(1q gates, 2q gates) of the circuit, from Cebule's metadata."""
    m = res.get("metadata")
    first = (m[0] if isinstance(m, list) else
             {k: v[0] for k, v in m.items() if isinstance(v, list) and v} if isinstance(m, dict) else {})
    sizes = (first.get("resources") or {}).get("gate_sizes") or {}
    return int(sizes.get("1", 0)), int(sizes.get("2", 0))


def per_group_prices(n1q, n2q, n_qubits):
    nm = 2 * n_qubits                     # state preparation + final measurement
    hqc = 5 + SHOTS * (n1q + 10 * n2q + 5 * nm) / 5000
    return {"braket_iqm": PRICES["braket_task"] + SHOTS * PRICES["braket_shot_iqm_garnet"],
            "braket_ionq": PRICES["braket_task"] + SHOTS * PRICES["braket_shot_ionq_forte"],
            "quantinuum": hqc * PRICES["quantinuum_per_hqc"], "hqc_per_group": hqc}


def _cost(groups_per_eval, n1q, n2q, n_qubits):
    g = np.asarray(groups_per_eval, dtype=float)
    p = per_group_prices(n1q, n2q, n_qubits)
    return {"ibm": float(np.sum(11 + 1.125 * g)) * PRICES["ibm_per_second"],
            "ibm_qpu_hours": float(np.sum(11 + 1.125 * g)) / 3600,
            "braket_iqm": float(g.sum()) * p["braket_iqm"],
            "braket_ionq": float(g.sum()) * p["braket_ionq"],
            "quantinuum": float(g.sum()) * p["quantinuum"]}


def quantum_costs(thresholds=(0.1, 0.05)):
    from qcmps_cebule import load_result
    rows, curves = [], {}
    gate_by_system = {}
    runs = []
    for d in sorted(CEBULE.iterdir()):
        if not ((d / "result.json").exists() or (d / "result.json.gz").exists()):
            continue
        ref = json.loads((d / "reference.json").read_text())
        inp = json.loads((d / "input.json").read_text())
        if inp.get("backend", "default.qubit") != "default.qubit":
            continue
        if inp["optimization_mode"] not in ("both", "circuit") or ref["entangler"] != "LU" \
                or ref["bond_dim"] != 2 or inp.get("measurement_method", "pauli") != "pauli" \
                or inp["n_iterations"] != 2040:
            continue
        res = load_result(d)
        runs.append((d, ref, inp, res))
        n1q, n2q = _gates(res)
        if n2q:
            gate_by_system[ref["hamiltonian"]] = (n1q, n2q)
    for d, ref, inp, res in runs:
        h, n_q = ref["hamiltonian"], ref["n_qubits"]
        n1q, n2q = gate_by_system[h]
        H = _op(inp["H_operators"], inp["H_coeff_values"], n_q)
        groups_H = _groups(H)
        cost = np.array(res["cost_history"], dtype=float) + ref["energy_offset"] - ref["exact_energy"]
        best = np.minimum.accumulate(cost)
        n_eval = len(cost)
        if inp["optimization_mode"] == "circuit":            # network at the identity: H' = H
            groups = np.full(n_eval, groups_H, dtype=float)
            method = "VQE"
        else:
            m = res["metadata"]
            terms = np.array(m["n_circuits"], dtype=float)
            ops, co = res["H_TN_opt_qubit"]
            Hp = _op(ops, co, n_q)
            ratio = _groups(Hp) / len(Hp)
            groups = terms * ratio
            method = "TN-VQE"
        total = _cost(groups, n1q, n2q, n_q)
        row = dict(run=d.name, hamiltonian=h, method=method, init=ref["init"],
                   seed=ref["seed"] if ref["init"] != "dmrg" else "", n_qubits=n_q,
                   gates_1q=n1q, gates_2q=n2q, h_terms=len(H), groups_H=groups_H,
                   groups_first=groups[0], groups_last=round(groups[-1], 1),
                   evaluations=n_eval, final_error=float(best[-1]),
                   **{f"usd_{k}": v for k, v in total.items() if k != "ibm_qpu_hours"},
                   ibm_qpu_hours=total["ibm_qpu_hours"])
        for thr in thresholds:
            hit = np.flatnonzero(best <= thr)
            if hit.size:
                k = hit[0] + 1
                row[f"evals_to_{thr}"] = int(k)
                row[f"usd_ibm_to_{thr}"] = _cost(groups[:k], n1q, n2q, n_q)["ibm"]
        rows.append(row)
        curves[d.name] = (method, h, ref, groups, best, (n1q, n2q, n_q))
    # VQE with the same evaluation budget for the systems that only have a TN-VQE run:
    # its cost does not depend on the optimizer path (every evaluation measures H)
    for d, ref, inp, res in runs:
        if inp["optimization_mode"] != "both" or ref["init"] != "dmrg":
            continue
        h, n_q = ref["hamiltonian"], ref["n_qubits"]
        n1q, n2q = gate_by_system[h]
        groups_H = _groups(_op(inp["H_operators"], inp["H_coeff_values"], n_q))
        total = _cost(np.full(2040, groups_H, dtype=float), n1q, n2q, n_q)
        rows.append(dict(run="(VQE, same 2040 evaluations, cost only)", hamiltonian=h,
                         method="VQE (same budget)", init="", seed="", n_qubits=n_q,
                         gates_1q=n1q, gates_2q=n2q, h_terms=len(inp["H_operators"]),
                         groups_H=groups_H, groups_first=groups_H, groups_last=groups_H,
                         evaluations=2040, final_error="",
                         **{f"usd_{k}": v for k, v in total.items() if k != "ibm_qpu_hours"},
                         ibm_qpu_hours=total["ibm_qpu_hours"]))
    return rows, curves


def check_grouping():
    """Our estimate of groups per evaluation vs Cebule's own grouped run (Fermi-Hubbard)."""
    from qcmps_cebule import load_result
    g = load_result(CEBULE / "fermi_hubbard_n8_aux1_L2_LU_tn1-givens_both_init-dmrg_grouped_it206")
    p = load_result(CEBULE / "fermi_hubbard_n8_aux1_L2_LU_tn1-givens_both_init-dmrg")
    n_g = np.array([x["n_circuits"] for x in g["metadata"]] if isinstance(g["metadata"], list)
                   else g["metadata"]["n_circuits"], dtype=float)
    terms = np.array(p["metadata"]["n_circuits"][:len(n_g)], dtype=float)
    ops, co = p["H_TN_opt_qubit"]
    Hp = _op(ops, co, 9)
    est = terms * _groups(Hp) / len(Hp)
    return {"cebule_grouped_total": float(n_g.sum()), "our_estimate_total": float(est.sum()),
            "ratio_estimate_over_cebule": float(est.sum() / n_g.sum())}


# ----------------------------------------------------------------------------
def plot(out=OUT):
    """Cost of one run (2040 evaluations) per method, log scale; classical for comparison."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from qcmps_sweeps import INK, INK_MUTED, SERIES, _style
    surface = "#fcfcfb"
    names = {"h2o_631g": "H2O / 6-31G\nCAS(4,4)", "h2_631g": "H2 / 6-31G",
             "heisenberg_xxz": "Heisenberg", "fermi_hubbard": "Fermi-Hubbard"}
    classical = list(csv.DictReader(open(out / "classical_timings.csv")))
    quantum = list(csv.DictReader(open(out / "quantum_costs.csv")))
    series = [("exact diagonalization (classical)", SERIES[6], "o"),
              ("DMRG, D = 16 (classical)", SERIES[4], "o"),
              ("VQE, IBM, 2040 evaluations", SERIES[0], "s"),
              ("TN-VQE, IBM, 2040 evaluations", SERIES[2], "D"),
              ("TN-VQE, Braket IQM Garnet", SERIES[3], "D")]
    fig, ax = plt.subplots(figsize=(10, 4.8), facecolor=surface)
    ax.set_facecolor(surface)
    width = 0.16
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2) * width
    floor = 1e-9                       # bars on a log axis start here
    for i, h in enumerate(names):
        vals = [
            next(float(r["usd"]) for r in classical if r["hamiltonian"] == h
                 and r["method"].startswith("exact")),
            next(float(r["usd"]) for r in classical if r["hamiltonian"] == h and r["bond_dim"] == "16"),
            next(float(r["usd_ibm"]) for r in quantum if r["hamiltonian"] == h
                 and r["method"] == "VQE (same budget)"),
            next(float(r["usd_ibm"]) for r in quantum if r["hamiltonian"] == h
                 and r["method"] == "TN-VQE" and r["init"] == "dmrg"),
            next(float(r["usd_braket_iqm"]) for r in quantum if r["hamiltonian"] == h
                 and r["method"] == "TN-VQE" and r["init"] == "dmrg")]
        for (label, color, marker), x, v in zip(series, offsets, vals):
            ax.bar(i + x, v - floor, bottom=floor, width=width * 0.88, color=color,
                   edgecolor=surface, linewidth=1, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(bottom=floor)
    _style(ax, "system", "cost (USD)", "Cost of one run: quantum hardware (estimate) vs classical (measured)")
    ax.grid(False, axis="x")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(list(names.values()), fontsize=8, color=INK_MUTED)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=l) for l, c, m in series],
              frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), labelcolor=INK)
    fig.text(0.01, -0.07, "Quantum: estimate from the Cebule runs (groups of H or H' per evaluation, "
             "4096 shots) and list prices; an upper bound (Cebule groups the terms ~1.4x better than "
             "this estimate). Classical: wall time on a laptop, priced at one AWS c7i core.",
             fontsize=7.5, color=INK_MUTED, wrap=True)
    fig.savefig(out / "cost_comparison.png", dpi=150, bbox_inches="tight", pad_inches=0.2,
                facecolor=surface)
    plt.close(fig)
    print(f"plot saved to {out / 'cost_comparison.png'}")


def write_csv(rows, path):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"table saved to {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantum", action="store_true", help="skip the classical timings")
    ap.add_argument("--plot", action="store_true", help="only redraw the figure from the csv files")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.plot:
        plot()
        return
    if not a.quantum:
        write_csv(classical_timings(), OUT / "classical_timings.csv")
    rows, _ = quantum_costs()
    write_csv(rows, OUT / "quantum_costs.csv")
    check = check_grouping()
    (OUT / "grouping_check.json").write_text(json.dumps(check, indent=1))
    print("grouping check:", check)
    (OUT / "prices.json").write_text(json.dumps(dict(PRICES, shots=SHOTS), indent=1))
    plot()


if __name__ == "__main__":
    main()
