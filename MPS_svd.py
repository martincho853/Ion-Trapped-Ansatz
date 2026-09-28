"""
Classical MPS construction via sequential SVD, with bond-dimension truncation.

 Given a statevector of N qubits, this:

  1. Reshapes it into an N-index tensor.
  2. Peels off one site at a time using SVD, building left-canonical
     MPS tensors A_1 ... A_N.
  3. Optionally truncates the bond dimension (chi) at each step, keeping
     only the largest singular values -> this is the actual approximation
     that makes MPS scalable.
  4. Reconstructs the full statevector from the MPS tensors and reports
     the fidelity loss caused by truncation.
"""

import numpy as np


def state_to_mps(psi: np.ndarray, n_qubits: int, chi_max: int | None = None):
    """
    Decompose a statevector into a list of MPS tensors via sequential SVD.

    Each tensor A_i has shape (bond_left, 2, bond_right).
    chi_max caps the bond dimension kept at every cut (None = no truncation,
    i.e. exact decomposition).
    """
    remaining = psi.reshape(1, -1)  # (bond_left, rest)
    bond_left = 1
    tensors = []

    for site in range(n_qubits - 1):
        remaining = remaining.reshape(bond_left * 2, -1)
        U, S, Vh = np.linalg.svd(remaining, full_matrices=False)

        chi = len(S) if chi_max is None else min(len(S), chi_max)
        U, S, Vh = U[:, :chi], S[:chi], Vh[:chi, :]

        tensors.append(U.reshape(bond_left, 2, chi))
        remaining = np.diag(S) @ Vh
        bond_left = chi

    tensors.append(remaining.reshape(bond_left, 2, 1))
    return tensors


def mps_to_state(tensors: list[np.ndarray]) -> np.ndarray:
    """Contract all MPS tensors back into a single statevector."""
    result = tensors[0]
    for A in tensors[1:]:
        result = np.tensordot(result, A, axes=([result.ndim - 1], [0]))
    return result.reshape(-1)


def fidelity(psi_a: np.ndarray, psi_b: np.ndarray) -> float:
    """|<psi_a|psi_b>|^2 for two normalized statevectors."""
    return float(np.abs(np.vdot(psi_a, psi_b)) ** 2)


def bond_dims(tensors: list[np.ndarray]) -> list[int]:
    """Right bond dimension of each tensor (the chi at each cut)."""
    return [A.shape[2] for A in tensors[:-1]]


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    n_qubits = 6
    dim = 2 ** n_qubits

    # Random normalized statevector to stand in for e.g. a Statevector
    # pulled from a Qiskit circuit (Statevector(qc).data), or any state
    # you want to compress into an MPS.
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi /= np.linalg.norm(psi)

    print(f"--- Exact decomposition (no truncation), {n_qubits} qubits ---")
    tensors_exact = state_to_mps(psi, n_qubits, chi_max=None)
    psi_rec = mps_to_state(tensors_exact)
    print(f"Bond dimensions: {bond_dims(tensors_exact)}")
    print(f"Fidelity vs original: {fidelity(psi, psi_rec):.10f}")

    print("\n--- Truncated decompositions ---")
    for chi_max in [1, 2, 4, 8]:
        tensors_trunc = state_to_mps(psi, n_qubits, chi_max=chi_max)
        psi_trunc = mps_to_state(tensors_trunc)
        fid = fidelity(psi, psi_trunc)
        print(f"chi_max={chi_max:>2}  ->  bonds={bond_dims(tensors_trunc)}  "
              f"fidelity={fid:.6f}")