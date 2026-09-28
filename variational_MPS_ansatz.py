"""
Simple variational QCMPS ansatz (after Fan et al., arXiv:2301.06376) + a toy VQE.

Structure
---------
* One block per orbital (N blocks), each with its OWN parameters.
* A block acts on 1 "physical" qubit (the orbital) + n_aux auxiliary qubits.
  The aux register is shared by all blocks and carries the bond information.
  Bond dimension D = 2**n_aux; the paper's N_q = n_aux + 1.
* A block = single-qubit RY/RZ layer, then n_layers x [AU entangling layer
  + single-qubit RY/RZ layer].
  AU = a 3-parameter controlled-U on every qubit pair (all-to-all).

Energy evaluation
-----------------
The sequential circuit reuses one physical qubit (measure + reset). For an exact
energy on a simulator we use the equivalent version where each orbital gets its
own fresh physical qubit and nothing is reset (deferred-measurement principle).
Total qubits: N + n_aux. Operators act on the N orbital qubits only; the aux
register is never measured.

Qubit layout in the simulated circuit: aux = 0..n_aux-1, orbital k = n_aux + k.
"""

from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector, SparsePauliOp


# ----------------------------------------------------------------------------
# Ansatz
# ----------------------------------------------------------------------------
def params_per_block(n_q: int, n_layers: int) -> int:
    """n_q = qubits per block = 1 + n_aux."""
    n_pairs = n_q * (n_q - 1) // 2
    return 2 * n_q + n_layers * (3 * n_pairs + 2 * n_q)


def apply_block(qc: QuantumCircuit, qubits, params, n_layers: int):
    """Apply one AU block on `qubits`, consuming `params` in order."""
    """Maybe we could consider using LU because the super conducting computer that we are 
    going to use can only apply entangled gates to neighbouring qubits"""
    p = iter(params)
    for q in qubits:                       # initial single-qubit layer
        qc.ry(next(p), q)
        qc.rz(next(p), q)
    for _ in range(n_layers):
        for a, b in combinations(qubits, 2):   # AU: all pairs, 3-param CU
        # for a in range(len(qubits) - 1):   # LU: neighbouring pairs, 3-param CU
        #     b = a + 1
            qc.cu(next(p), next(p), next(p), 0.0, a, b)
        for q in qubits:
            qc.ry(next(p), q)
            qc.rz(next(p), q)
    leftover = sum(1 for _ in p)
    assert leftover == 0, f"{leftover} unused parameters"


def build_ansatz(n_orb: int, n_aux: int, n_layers: int):
    """Fresh-qubit-per-orbital version (no reset) for exact simulation."""
    aux = QuantumRegister(n_aux, "aux")
    orb = QuantumRegister(n_orb, "orb")
    qc = QuantumCircuit(aux, orb)

    per = params_per_block(1 + n_aux, n_layers)
    theta = ParameterVector("t", n_orb * per)
    for k in range(n_orb):
        qubits = [orb[k]] + list(aux)
        apply_block(qc, qubits, theta[k * per:(k + 1) * per], n_layers)
    return qc, theta


def build_sequential_circuit(n_orb: int, n_aux: int, n_layers: int, x):
    """
    The real qubit-efficient circuit: 1 + n_aux qubits, measure + reset the
    physical qubit after every block. Z-basis sampling only. `x` = numeric
    parameters, same ordering as in build_ansatz.
    """
    q = QuantumRegister(1 + n_aux, "q")
    cr = ClassicalRegister(n_orb, "orb")
    qc = QuantumCircuit(q, cr)

    per = params_per_block(1 + n_aux, n_layers)
    for k in range(n_orb):
        apply_block(qc, list(q), x[k * per:(k + 1) * per], n_layers)
        qc.measure(q[0], cr[k])
        if k < n_orb - 1:
            qc.reset(q[0])
    return qc


# ----------------------------------------------------------------------------
# Toy Hamiltonian + VQE
# ----------------------------------------------------------------------------
def tfim(n_orb: int, num_qubits: int, offset: int = 0, J: float = 1.0, g: float = 1.0):
    """H = -J sum Z_i Z_{i+1} - g sum X_i, orbital i sitting on qubit offset+i."""
    terms = [("ZZ", [offset + i, offset + i + 1], -J) for i in range(n_orb - 1)]
    terms += [("X", [offset + i], -g) for i in range(n_orb)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=num_qubits)


def make_energy_fn(qc, theta, H):
    def energy(x):
        bound = qc.assign_parameters(dict(zip(theta, x)))
        return float(np.real(Statevector(bound).expectation_value(H)))
    return energy


if __name__ == "__main__":
    N_ORB = 4      # number of orbitals (= number of blocks)
    N_AUX = 1      # aux qubits -> D = 2**N_AUX. Try 2 to see the energy improve.
    N_LAYERS = 1   # AU layers per block

    qc, theta = build_ansatz(N_ORB, N_AUX, N_LAYERS)
    print(f"qubits: {qc.num_qubits}  parameters: {len(theta)}  "
          f"(per block: {params_per_block(1 + N_AUX, N_LAYERS)})")

    H_full = tfim(N_ORB, num_qubits=qc.num_qubits, offset=N_AUX)
    H_small = tfim(N_ORB, num_qubits=N_ORB)
    exact = np.linalg.eigvalsh(H_small.to_matrix())[0]

    rng = np.random.default_rng(0)
    x0 = rng.normal(scale=0.5, size=len(theta))

    energy = make_energy_fn(qc, theta, H_full)
    print(f"initial energy: {energy(x0):.6f}")

    res = minimize(energy, x0, method="L-BFGS-B", options={"maxiter": 200})
    print(f"VQE energy:   {res.fun:.6f}")
    print(f"exact energy: {exact:.6f}")
    print(f"error:        {res.fun - exact:.2e}")

    # Sampling version of the same circuit with the optimized parameters
    seq = build_sequential_circuit(N_ORB, N_AUX, N_LAYERS, res.x)
    print(f"sequential circuit uses {seq.num_qubits} qubits, {seq.num_clbits} classical bits")