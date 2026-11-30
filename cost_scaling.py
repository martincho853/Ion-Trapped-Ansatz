"""
How the cost grows with the size of the molecule: hydrogen chains H4 ... H12
(STO-3G, 2.0 Angstrom spacing, the same family as H4 and H6 in this project).

  python cost_scaling.py 4 6 8 10 12

MEASURED on this machine, per chain:
  - qubits, Pauli terms of the Jordan-Wigner Hamiltonian and its qubit-wise
    commuting groups (what one VQE evaluation measures), by a low-memory greedy
    grouping (qiskit's coloring too, up to 20 qubits: at 24 it used all 7.4 GB);
  - wall time of the exact energy (PySCF FCI) and of CCSD(T), and the CCSD(T) error.
MODEL (not measured), with the rules of our Cebule runs:
  - QCMPS D = 2, 2 layers: 24 parameters per qubit; 10 evaluations per parameter
    (the budget our runs used);
  - IBM billed seconds per evaluation = 11 + 1.125 x groups (MQS's fit, 4096 shots);
  - TN-VQE = VQE x 3.8-4.1, the ratio measured for H2/6-31G and H2O with 2040
    evaluations (simulation_results/6_cost_analysis/quantum_costs.csv).
The model ignores noise, the shots needed for a given precision and the
evaluations needed to converge, which all grow with size.

Writes simulation_results/6_cost_analysis/scaling_h_chains.csv and .png
"""
import csv
import sys
import time

import numpy as np

from cost_analysis import OUT, PRICES

PARAMS_PER_QUBIT = 24          # QCMPS LU, D = 2, 2 layers (192 parameters for 8 orbital qubits)
EVALS_PER_PARAM = 10
TN_OVER_VQE = (3.8, 4.1)


def chain(n, d=2.0):
    return "; ".join(f"H 0 0 {i * d}" for i in range(n))


QISKIT_GROUPING_MAX_QUBITS = 20   # qiskit's coloring ran out of 7.4 GB of RAM at H12 (24 qubits)


def greedy_groups(H):
    """Qubit-wise commuting groups, first fit, heaviest terms first. Low memory."""
    code = H.paulis.z.astype(np.int8) + 2 * H.paulis.x.astype(np.int8)   # 0 I, 1 Z, 2 X, 3 Y
    order = np.argsort(-(code != 0).sum(axis=1), kind="stable")
    G = np.zeros((len(order), H.num_qubits), dtype=np.int8)
    n = 0
    for i in order:
        t = code[i]
        if n:
            ok = np.flatnonzero(np.all((G[:n] == 0) | (t == 0) | (G[:n] == t), axis=1))
            if ok.size:
                G[ok[0]] = np.where(G[ok[0]] == 0, t, G[ok[0]])
                continue
        G[n] = t
        n += 1
    return n


def measure(n_atoms):
    from pyscf import cc, fci, gto, scf
    from qiskit_nature.second_q.drivers import PySCFDriver
    from qiskit_nature.second_q.mappers import JordanWignerMapper

    atom = chain(n_atoms)
    t0 = time.perf_counter()
    problem = PySCFDriver(atom=atom, basis="sto3g").run()
    H = JordanWignerMapper().map(problem.hamiltonian.second_q_op()).simplify()
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    groups = greedy_groups(H)
    t_group = time.perf_counter() - t0
    groups_qiskit = (len(H.group_commuting(qubit_wise=True))
                     if H.num_qubits <= QISKIT_GROUPING_MAX_QUBITS else "")

    mol = gto.M(atom=atom, basis="sto3g", verbose=0)
    mf = scf.RHF(mol).run()
    t0 = time.perf_counter()
    e_fci = fci.FCI(mf).kernel()[0]
    t_fci = time.perf_counter() - t0
    t0 = time.perf_counter()
    mycc = cc.CCSD(mf).run()
    e_cc = mycc.e_tot + mycc.ccsd_t()
    t_cc = time.perf_counter() - t0
    return dict(molecule=f"H{n_atoms}", qubits=H.num_qubits, pauli_terms=len(H), groups=groups,
                groups_qiskit_coloring=groups_qiskit,
                seconds_build_hamiltonian=t_build, seconds_grouping=t_group,
                seconds_fci=t_fci, seconds_ccsd_t=t_cc,
                error_hartree_fock=mf.e_tot - e_fci, error_ccsd_t=e_cc - e_fci)


def model(row):
    n_q = row["qubits"]
    evals = EVALS_PER_PARAM * PARAMS_PER_QUBIT * n_q
    seconds = evals * (11 + 1.125 * row["groups"])
    core = PRICES["cpu_core_hour"] / 3600
    return dict(model_evaluations=evals, model_vqe_ibm_qpu_hours=seconds / 3600,
                model_vqe_ibm_usd=seconds * PRICES["ibm_per_second"],
                model_tnvqe_ibm_usd_low=seconds * PRICES["ibm_per_second"] * TN_OVER_VQE[0],
                model_tnvqe_ibm_usd_high=seconds * PRICES["ibm_per_second"] * TN_OVER_VQE[1],
                usd_fci=row["seconds_fci"] * core, usd_ccsd_t=row["seconds_ccsd_t"] * core)


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from qcmps_sweeps import INK, INK_MUTED, SERIES, _style
    surface = "#fcfcfb"
    q = [r["qubits"] for r in rows]
    fig, ax = plt.subplots(figsize=(8.5, 4.8), facecolor=surface)
    ax.set_facecolor(surface)
    ax.fill_between(q, [r["model_tnvqe_ibm_usd_low"] for r in rows],
                    [r["model_tnvqe_ibm_usd_high"] for r in rows], color=SERIES[2], alpha=0.35, lw=0)
    ax.plot(q, [r["model_tnvqe_ibm_usd_high"] for r in rows], color=SERIES[2], lw=2, marker="D",
            label="TN-VQE on IBM (model)")
    ax.plot(q, [r["model_vqe_ibm_usd"] for r in rows], color=SERIES[0], lw=2, marker="s",
            label="VQE on IBM (model)")
    ax.plot(q, [r["usd_ccsd_t"] for r in rows], color=SERIES[4], lw=2, marker="o",
            label="CCSD(T), laptop (measured)")
    ax.plot(q, [r["usd_fci"] for r in rows], color=SERIES[6], lw=2, marker="o",
            label="exact (FCI), laptop (measured)")
    for r in rows:
        ax.annotate(r["molecule"], (r["qubits"], r["model_tnvqe_ibm_usd_high"]), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8, color=INK_MUTED)
    _style(ax, "qubits (spin orbitals)", "cost (USD)", "Hydrogen chains: cost vs size")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="center right")
    fig.text(0.01, -0.06, "Model: QCMPS D = 2, 2 layers, 10 evaluations per parameter, 4096 shots "
             "per group, MQS's billed-seconds fit, IBM $96/min; TN-VQE = 3.8-4.1x VQE (measured ratio "
             "for H2 and H2O). Noise, precision and convergence not included.",
             fontsize=7.5, color=INK_MUTED, wrap=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.2, facecolor=surface)
    plt.close(fig)
    print(f"plot saved to {path}")


def main():
    sizes = [int(a) for a in sys.argv[1:]] or [4, 6, 8, 10, 12]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in sizes:
        t0 = time.perf_counter()
        r = measure(n)
        r.update(model(r))
        rows.append(r)
        print(f"H{n}: {r['qubits']} qubits, {r['pauli_terms']} terms, {r['groups']} groups, "
              f"FCI {r['seconds_fci']:.3g} s, CCSD(T) {r['seconds_ccsd_t']:.3g} s "
              f"(error {r['error_ccsd_t']:.2e}), VQE on IBM ~${r['model_vqe_ibm_usd']:.3g}  "
              f"[{time.perf_counter() - t0:.0f} s]", flush=True)
    path = OUT / "scaling_h_chains.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"table saved to {path}")
    plot(rows, OUT / "scaling_h_chains.png")


if __name__ == "__main__":
    main()
