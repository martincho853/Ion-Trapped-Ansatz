"""
Diagnostic: is the LU QCMPS circuit (variational_MPS_ansatz_paper.py) able to
represent the best MPS of bond dimension D, and does the VQE converge when it
starts there instead of from random parameters?

For every (D, N_layers):
1. target   : best MPS with bond dimension D for the TFIM, from DMRG.
2. block fit: write the target in right-canonical form, where every site
              tensor B[k] is an isometry (left bond) -> (orbital, right bond),
              exactly what circuit block k does to |0>_orb x |bond>_aux.
              Fit the angles of each block to its tensor (block fidelity).
3. global   : starting from the block fit, maximize the fidelity
              <psi_DMRG| rho_orb(theta) |psi_DMRG> of the whole circuit. This
              takes care of the MPS gauge freedom (the same state can be
              written with different site tensors, some easier for the
              circuit than the SVD ones).
4. VQE      : minimize the energy starting from the fitted angles.
5. baseline : the usual VQE from random angles (run_experiment).

Reading the result: if the fitted circuit reaches fidelity ~1 and the energy
of the best MPS, the circuit CAN represent it, so a worse random-start VQE is
an optimizer problem. If the fidelity stays < 1, the circuit itself (that D,
that number of layers) cannot represent the best MPS.

Conventions (same as variational_MPS_ansatz_paper.build_ansatz): aux qubits
0..n_aux-1, orbital k = qubit n_aux + k; a bond index r <-> aux bits
r = sum_j a_j 2^j; vectors are in qiskit (little-endian) order.
"""

import os
import sys

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hamiltonians_to_test import tfim
from qcmps_core import (
    apply_block,
    best_mps,
    build_ansatz,
    make_energy_and_grad_fn,
    params_per_block,
    run_experiment,
)
from qcmps_sweeps import INK, INK_MUTED, SERIES, _style


# ----------------------------------------------------------------------------
# MPS -> circuit angles
# ----------------------------------------------------------------------------
def mps_to_vector(mps, n_orb: int) -> np.ndarray:
    """Dense state of a quimb MPS in qiskit order (orbital k = bit k)."""
    psi = np.asarray(mps.to_dense()).ravel()       # quimb: site 0 = most significant
    return psi.reshape([2] * n_orb).transpose(range(n_orb - 1, -1, -1)).reshape(-1)


def right_canonical_tensors(psi: np.ndarray, n_orb: int, chi_max: int, tol=1e-12):
    """
    Site tensors B[k] with shape (left bond, 2, right bond), bonds <= chi_max,
    such that psi[i_0..i_{N-1}] = B[0][0,i_0,:] B[1][:,i_1,:] ... B[N-1][:,i_{N-1},0]
    and every B[k] is an isometry: sum_{i,r} B[l,i,r] B*[l',i,r] = delta_{l,l'}.
    """
    T = psi.reshape([2] * n_orb).transpose(range(n_orb - 1, -1, -1))  # axis k = orbital k
    tensors = [None] * n_orb
    R, chi_right = T.reshape(2 ** (n_orb - 1), 2), 1
    for k in range(n_orb - 1, 0, -1):
        U, S, Vh = np.linalg.svd(R, full_matrices=False)
        chi = min(chi_max, int(np.sum(S > tol * S[0])))
        tensors[k] = Vh[:chi].reshape(chi, 2, chi_right)
        R = (U[:, :chi] * S[:chi]).reshape(2 ** (k - 1), 2 * chi)
        chi_right = chi
    B0 = R.reshape(1, 2, chi_right)
    tensors[0] = B0 / np.linalg.norm(B0)
    return tensors


def fit_block(B: np.ndarray, n_aux: int, n_layers: int, n_starts: int = 3,
              entangler: str = "LU"):
    """
    Angles of one circuit block that best reproduce the isometry B, via the
    fidelity |sum_l <t_l| W |0, l>|^2 / m^2 (m = left bond), computed as a
    state fidelity with a reference register (Choi state). Returns (angles,
    fidelity); fidelity 1 means the block reproduces B up to a global phase.
    """
    m, _, r_dim = B.shape
    assert max(m, r_dim) <= 2 ** n_aux, f"bond {max(m, r_dim)} > D = {2 ** n_aux}"
    n = 2 * n_aux + 1                    # aux (0..n_aux-1), orbital (n_aux), reference
    qc = QuantumCircuit(n)
    per = params_per_block(1 + n_aux, n_layers, entangler)
    theta = ParameterVector("t", per)
    apply_block(qc, [qc.qubits[n_aux]] + qc.qubits[:n_aux], theta, n_layers, entangler)

    ref = 2 ** (n_aux + 1)               # weight of the reference register
    psi0 = np.zeros(2 ** n, dtype=complex)
    target = np.zeros(2 ** n, dtype=complex)
    for l in range(m):
        psi0[l + l * ref] = 1 / np.sqrt(m)                     # |l>_ref |0>_orb |l>_aux
        for i in range(2):
            for r in range(r_dim):
                target[r + i * 2 ** n_aux + l * ref] = B[l, i, r] / np.sqrt(m)
    f = make_energy_and_grad_fn(qc, theta, -np.outer(target, target.conj()), psi0)

    best = None
    for s in range(n_starts):
        x0 = np.random.default_rng(s).normal(scale=0.5, size=per)
        res = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 3000})
        if best is None or res.fun < best.fun:
            best = res
    return best.x, -best.fun


def fit_circuit(psi_target: np.ndarray, n_orb: int, n_aux: int, n_layers: int,
                entangler: str = "LU", maxiter: int = 5000):
    """
    Circuit angles for psi_target: block-by-block fit of its right-canonical
    tensors, then global fidelity maximization from there.
    Returns (angles, worst block fidelity, global fidelity).
    """
    tensors = right_canonical_tensors(psi_target, n_orb, 2 ** n_aux)
    fits = [fit_block(B, n_aux, n_layers, entangler=entangler) for B in tensors]
    x_blocks = np.concatenate([x for x, _ in fits])

    qc, theta = build_ansatz(n_orb, n_aux, n_layers, entangler)
    # projector on the target for the orbitals, anything for the final aux
    P = np.kron(np.outer(psi_target, psi_target.conj()), np.eye(2 ** n_aux))
    f = make_energy_and_grad_fn(qc, theta, -P)
    res = minimize(f, x_blocks, jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "maxfun": 10 * maxiter})
    return res.x, min(F for _, F in fits), -res.fun


# ----------------------------------------------------------------------------
# One diagnostic point
# ----------------------------------------------------------------------------
def diagnose(n_orb: int, n_aux: int, n_layers: int, entangler: str = "LU",
             n_seeds: int = 5, maxiter: int = 2000, verbose: bool = True) -> dict:
    D = 2 ** n_aux
    exact = float(np.linalg.eigvalsh(tfim(n_orb, num_qubits=n_orb).to_matrix())[0])
    e_mps, mps = best_mps(n_orb, D)
    psi_target = mps_to_vector(mps, n_orb)

    x_fit, block_fid, fid = fit_circuit(psi_target, n_orb, n_aux, n_layers, entangler)

    qc, theta = build_ansatz(n_orb, n_aux, n_layers, entangler)
    H = tfim(n_orb, num_qubits=qc.num_qubits, offset=n_aux)
    energy_and_grad = make_energy_and_grad_fn(qc, theta, H)
    e_fit = energy_and_grad(x_fit)[0]
    res = minimize(energy_and_grad, x_fit, jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "maxfun": 10 * maxiter})

    random = run_experiment(n_orb, n_aux, n_layers, entangler, n_seeds=n_seeds,
                            maxiter=maxiter, verbose=False)
    out = {
        "n_orb": n_orb, "n_aux": n_aux, "n_layers": n_layers,
        "entangler": entangler, "bond_dim": D,
        "best_mps_error": e_mps - exact,
        "block_fidelity": block_fid,          # worst block
        "fidelity": fid,                      # whole circuit vs best MPS
        "fit_error": e_fit - exact,           # energy of the fitted circuit
        "vqe_dmrg_init_error": float(res.fun) - exact,
        "vqe_dmrg_init_iter": int(res.nit),
        "vqe_random_error": random["error"],  # best of n_seeds random starts
    }
    if verbose:
        print(f"{entangler}  N_orb={n_orb} D={D} N_layers={n_layers}")
        print(f"  best MPS (DMRG) error:     {out['best_mps_error']:.2e}")
        print(f"  fidelity worst block:      {block_fid:.6f}")
        print(f"  fidelity whole circuit:    {fid:.6f}   (1 - F = {1 - fid:.1e})")
        print(f"  energy error, fitted:      {out['fit_error']:.2e}")
        print(f"  VQE from DMRG fit:         {out['vqe_dmrg_init_error']:.2e} "
              f"({out['vqe_dmrg_init_iter']} iterations)")
        print(f"  VQE from random ({n_seeds} seeds): {out['vqe_random_error']:.2e}")
    return out


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
def plot_diagnostic(results, path="dmrg_diagnostic.png"):
    """
    Left: infidelity 1 - F of the fitted circuit vs layers, one line per D.
    Right: energy error vs layers: VQE started from the DMRG fit (solid),
    VQE from random starts (dotted), best possible MPS for that D (dashed).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    floor = 1e-12
    dims = sorted({r["bond_dim"] for r in results})
    layers = sorted({r["n_layers"] for r in results})
    fig, (ax_f, ax_e) = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="#fcfcfb")
    for ax in (ax_f, ax_e):
        ax.set_facecolor("#fcfcfb")

    for i, (color, D) in enumerate(zip(SERIES, dims)):
        rs = sorted((r for r in results if r["bond_dim"] == D),
                    key=lambda r: r["n_layers"])
        xs = np.array([r["n_layers"] for r in rs]) + 0.06 * (i - 1)
        ax_f.plot(xs, np.maximum([1 - r["fidelity"] for r in rs], floor),
                  color=color, linewidth=2, marker="o", markersize=7)
        ax_e.plot(xs, np.maximum([r["vqe_dmrg_init_error"] for r in rs], floor),
                  color=color, linewidth=2, marker="o", markersize=7, zorder=3)
        ax_e.plot(xs, np.maximum([r["vqe_random_error"] for r in rs], floor),
                  color=color, linewidth=1.5, linestyle=":", marker="o",
                  markersize=7, markerfacecolor="none", zorder=2)
        ref = rs[0]["best_mps_error"]
        if ref > floor:
            ax_e.hlines(ref, layers[0] - 0.3, layers[-1] + 0.3, color=color,
                        linewidth=1.5, linestyle="--", zorder=1)

    n_orb, entangler = results[0]["n_orb"], results[0]["entangler"]
    for ax in (ax_f, ax_e):
        ax.set_xticks(layers)
        ax.set_xlim(layers[0] - 0.4, layers[-1] + 0.4)
    _style(ax_f, "number of layers N_layers", "infidelity  1 − F",
           f"Can the circuit represent the best MPS?  (N_orb = {n_orb}, {entangler})")
    _style(ax_e, "number of layers N_layers", "energy error (VQE − exact)",
           f"VQE: DMRG start vs random start  (N_orb = {n_orb}, {entangler})")

    exact_D = [D for D in dims
               if next(r for r in results if r["bond_dim"] == D)["best_mps_error"] <= floor]
    handles = [Line2D([], [], color=c, linewidth=2, marker="o", markersize=7,
                      label=f"D = {D}" + ("  (best MPS is exact)" if D in exact_D else ""))
               for c, D in zip(SERIES, dims)]
    handles += [
        Line2D([], [], color=INK_MUTED, linewidth=2, marker="o", markersize=7,
               label="VQE from DMRG fit"),
        Line2D([], [], color=INK_MUTED, linewidth=1.5, linestyle=":", marker="o",
               markersize=7, markerfacecolor="none", label="VQE from random (best seed)"),
        Line2D([], [], color=INK_MUTED, linewidth=1.5, linestyle="--",
               label="best possible MPS with that D (DMRG)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               labelcolor=INK, fontsize=9)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    ENTANGLER = "LU"
    N_ORB = 6
    results = []
    for n_aux in [1, 2, 3]:
        for n_layers in [1, 2, 3, 4]:
            results.append(diagnose(N_ORB, n_aux, n_layers, ENTANGLER))
            print()
    path = plot_diagnostic(results, path=f"dmrg_diagnostic_{ENTANGLER}.png")
    print(f"plot saved to {path}")
