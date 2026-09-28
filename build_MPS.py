from scipy.linalg import null_space
import numpy as np

from states_for_test import ghz, w_state, random_state, tfim_ground_state

from math import ceil, log2
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit_aer import AerSimulator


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

def mps_to_state(tensors):
    """Contract the MPS back to a dense vector (site 0 = most significant bit)."""
    out = tensors[0]
    for A in tensors[1:]:
        out = np.tensordot(out, A, axes=([out.ndim - 1], [0]))
    return out.reshape(-1)

def tensor_to_unitary(A, D):
    l, _, r = A.shape
    Ap = np.zeros((D, 2, D), dtype=complex)
    Ap[:l, :, :r] = A                        # pad bonds to D
    M = Ap.transpose(1, 0, 2).reshape(2*D, D)  # rows (s, left), cols right
    Q = M[:, :r]                              # the r nonzero orthonormal columns
    extra = null_space(Q.conj().T)            # orthonormal complement
    return np.hstack([Q, extra])              # (2D x 2D) unitary

def build_sequential_circuit(tensors):
    N = len(tensors)
    n_aux = max(1, ceil(log2(max(A.shape[2] for A in tensors))))
    D = 2 ** n_aux

    aux = QuantumRegister(n_aux, "aux")
    phys = QuantumRegister(1, "phys")
    cr = ClassicalRegister(N, "s")
    qc = QuantumCircuit(aux, phys, cr)

    # The tensor maps right bond -> (s, left bond), so the LAST site goes first.
    for k in reversed(range(N)):
        U = tensor_to_unitary(tensors[k], D)
        assert np.allclose(U.conj().T @ U, np.eye(2 * D), atol=1e-10)
        # qubit list is little-endian: aux first, phys last => phys is the MSB
        qc.append(UnitaryGate(U), list(aux) + [phys[0]])
        # site k -> classical bit N-1-k, so the printed key reads s_0 s_1 ... s_{N-1}
        qc.measure(phys[0], cr[N - 1 - k])
        if k > 0:
            qc.reset(phys[0])
    return qc

def run_test(psi, N, chi_max=None, shots=20000):
    tensors = state_to_mps(psi, N, chi_max)
    tensors[-1] = tensors[-1] / np.linalg.norm(tensors[-1])  # needed after truncation

    target = mps_to_state(tensors)
    print(f"fidelity |<psi|MPS>|^2 = {abs(np.vdot(psi, target))**2:.6f}")
    print(f"bond dims: {[A.shape[2] for A in tensors[:-1]]}")

    qc = build_sequential_circuit(tensors)
    print(f"qubits used: {qc.num_qubits}")

    sim = AerSimulator()
    counts = sim.run(transpile(qc, sim), shots=shots).result().get_counts()

    p_exact = np.abs(target) ** 2
    p_emp = np.array([counts.get(format(i, f"0{N}b"), 0) / shots for i in range(2**N)])
    print(f"total variation distance = {0.5 * np.abs(p_emp - p_exact).sum():.4f}")
    return counts, p_exact

if __name__ == "__main__":
    N = 6
    for name, psi in [("GHZ", ghz(N)), ("W", w_state(N)), ("TFIM", tfim_ground_state(N))]:
        print(f"\n=== {name} ===")
        run_test(psi, N,chi_max=2)