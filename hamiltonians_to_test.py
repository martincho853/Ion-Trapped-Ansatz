"""List of hamiltonians to use as test for small systems."""

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector, SparsePauliOp
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper


def tfim(n_orb: int, num_qubits: int, offset: int = 0, J: float = 1.0, g: float = 1.0):
    """H = -J sum Z_i Z_{i+1} - g sum X_i, orbital i sitting on qubit offset+i."""
    terms = [("ZZ", [offset + i, offset + i + 1], -J) for i in range(n_orb - 1)]
    terms += [("X", [offset + i], -g) for i in range(n_orb)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=num_qubits)


def h2_hamiltonian(bond_length: float = 0.735, num_qubits: int = 4, offset: int = 0):

    driver = PySCFDriver(atom=f"H 0 0 0; H 0 0 {bond_length}", basis="sto3g")
    problem = driver.run()
    op = JordanWignerMapper().map(problem.hamiltonian.second_q_op())

    terms = []
    for label, coeff in op.to_list():          # little-endian: rightmost = qubit 0
        n = len(label)
        idx = [offset + (n - 1 - i) for i, c in enumerate(label) if c != "I"]
        pauli = "".join(c for c in label if c != "I")
        if not idx:                            # identity term
            pauli, idx = "I", [offset]
        terms.append((pauli, idx, float(np.real(coeff))))
    terms.append(("I", [offset], float(problem.nuclear_repulsion_energy)))
    return SparsePauliOp.from_sparse_list(terms, num_qubits=num_qubits)

def h4_hamiltonian(distance: float = 2.0, num_qubits: int = 8, offset: int = 0):
    d = distance
    atom = f"H 0 0 0; H 0 0 {d}; H 0 0 {2 * d}; H 0 0 {3 * d}"   # linear chain

    driver = PySCFDriver(atom=atom, basis="sto3g")
    problem = driver.run()
    op = JordanWignerMapper().map(problem.hamiltonian.second_q_op())

    terms = []
    for label, coeff in op.to_list():          # little-endian: rightmost = qubit 0
        n = len(label)
        idx = [offset + (n - 1 - i) for i, c in enumerate(label) if c != "I"]
        pauli = "".join(c for c in label if c != "I")
        if not idx:                            # identity term
            pauli, idx = "I", [offset]
        terms.append((pauli, idx, float(np.real(coeff))))
    terms.append(("I", [offset], float(problem.nuclear_repulsion_energy)))
    return SparsePauliOp.from_sparse_list(terms, num_qubits=num_qubits)

def heisenberg_xxz(n_orb, num_qubits, offset=0, J=1.0, delta=1.0):
    terms = []
    for i in range(n_orb - 1):
        a, b = offset + i, offset + i + 1
        terms += [("XX", [a, b], J), ("YY", [a, b], J), ("ZZ", [a, b], J * delta)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=num_qubits)
