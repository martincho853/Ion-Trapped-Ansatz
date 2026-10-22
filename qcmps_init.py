"""
Optional starting points for the QCMPS-VQE: run_experiment(init=...).

The default in qcmps_core is init="random" (random angles, as always); this
module is only used when another init is asked for.

  "dmrg" : fit the circuit to the best MPS with the same bond dimension
           (classical DMRG), then start the VQE there. Steps:
             1. best MPS for the model's Hamiltonian (qcmps_core.best_mps_for),
             2. right-canonical form: every site tensor B[k] is an isometry
                (left bond) -> (orbital, right bond), which is exactly what
                circuit block k does to |0>_orb x |bond>_aux,
             3. fit the angles of each block to its tensor,
             4. maximize the fidelity of the whole circuit with the MPS
                (fixes the MPS gauge freedom: the same state can be written
                with other tensors that the circuit reproduces more easily).
  "grow" : start from the solution with one layer less; the new layer starts
           with zero angles, i.e. as the identity, so the circuit starts
           exactly at the previous energy. grow_params builds that vector.

Conventions as in qcmps_core.build_ansatz: aux qubits 0..n_aux-1, orbital k
= qubit n_aux + k; a bond index r <-> aux bits r = sum_j a_j 2^j; vectors in
qiskit (little-endian) order.
"""

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

from qcmps_core import (
    apply_block,
    best_mps_for,
    build_ansatz,
    make_energy_and_grad_fn,
    params_per_block,
)


# ----------------------------------------------------------------------------
# "grow": one more layer, starting as the identity
# ----------------------------------------------------------------------------
def grow_params(prev_params, n_orb: int, n_aux: int, prev_layers: int,
                entangler: str = "LU", new_layers: int | None = None):
    """
    Angles for a circuit with `new_layers` (default prev_layers + 1) layers,
    from those of the same circuit with `prev_layers`. Every block keeps its
    angles and gets zeros for the extra layers at its end: CU(0, 0, 0) and
    U(0, 0, 0) are the identity, so the new circuit prepares the same state.
    """
    new_layers = prev_layers + 1 if new_layers is None else new_layers
    n_q = 1 + n_aux
    per_old = params_per_block(n_q, prev_layers, entangler)
    per_new = params_per_block(n_q, new_layers, entangler)
    prev = np.asarray(prev_params, dtype=float)
    if len(prev) != n_orb * per_old:
        raise ValueError(f"prev_params has {len(prev)} values, expected {n_orb * per_old}")
    blocks = [np.concatenate([prev[k * per_old:(k + 1) * per_old],
                              np.zeros(per_new - per_old)])
              for k in range(n_orb)]
    return np.concatenate(blocks)


# ----------------------------------------------------------------------------
# "dmrg": the circuit fitted to the best MPS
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


def fit_block(B: np.ndarray, n_aux: int, n_layers: int, entangler: str = "LU",
              n_starts: int = 3):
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
    fits = [fit_block(B, n_aux, n_layers, entangler) for B in tensors]
    x_blocks = np.concatenate([x for x, _ in fits])

    qc, theta = build_ansatz(n_orb, n_aux, n_layers, entangler)
    # projector on the target for the orbitals; the final aux may be anything
    # (aux qubits are spectators: the operator is P x I)
    P = np.outer(psi_target, psi_target.conj())
    f = make_energy_and_grad_fn(qc, theta, -P, n_spectator=n_aux)
    res = minimize(f, x_blocks, jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "maxfun": 10 * maxiter})
    return res.x, min(F for _, F in fits), -res.fun


_INIT_CACHE = {}


def dmrg_initial_params(H_small, n_orb: int, n_aux: int, n_layers: int,
                        entangler: str = "LU"):
    """
    Starting angles for run_experiment(init="dmrg"): the circuit fitted to the
    best MPS with D = 2**n_aux for H_small (the Hamiltonian on the orbital
    qubits, with the particle penalty for fermionic models). Cached per
    (Hamiltonian, size, D, layers, entangler), so e.g. every optimizer of a
    comparison starts from the same fit without redoing it.
    Returns (angles, info) with info = {"fidelity": circuit vs MPS,
    "block_fidelity": worst block before the global fit, "mps_energy": DMRG}.
    """
    key = (tuple(H_small.to_list()), n_orb, n_aux, n_layers, entangler)
    if key not in _INIT_CACHE:
        mps_energy, mps = best_mps_for(H_small, 2 ** n_aux)
        psi = mps_to_vector(mps, n_orb)
        x, block_fid, fid = fit_circuit(psi, n_orb, n_aux, n_layers, entangler)
        _INIT_CACHE[key] = (x, {"fidelity": fid, "block_fidelity": block_fid,
                                "mps_energy": mps_energy})
    x, info = _INIT_CACHE[key]
    return x.copy(), dict(info)
