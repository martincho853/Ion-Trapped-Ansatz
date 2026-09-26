from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
import quimb.tensor as qtn
import numpy as np

def get_qubit_hamiltonian():
    print("\n--- 1. Extract Molecule Data (PySCF Driver) ---")
    # This driver runs PySCF internally
    driver = PySCFDriver(atom="H 0 0 0; H 0 0 0.735", basis="sto-3g")
    problem = driver.run()
    
    print("--- 2. Get Fermionic Operator ---")
    # Takes the h1 and h2 matrices and packs them into an electron equation
    fermionic_hamiltonian = problem.hamiltonian.second_q_op()
    
    print("--- 3. Jordan-Wigner Mapping (Translation to Qubits) ---")
    # Translates Fermions into Pauli Matrices (X, Y, Z)
    mapper = JordanWignerMapper()
    qubit_hamiltonian = mapper.map(fermionic_hamiltonian)
    
    print("\n--- Qubit Hamiltonian (The equation to be transformed into MPO) ---")
    print(qubit_hamiltonian)
    
    return qubit_hamiltonian

def build_mpo_from_paulis(qubit_hamiltonian):
    print("\n--- 4. Building the MPO (MQS Methodology) ---")
    num_qubits = qubit_hamiltonian.num_qubits
    
    mpo_total = None
    
    # Iterate through all 15 Pauli strings and their energy coefficients
    for pauli, coeff in zip(qubit_hamiltonian.paulis, qubit_hamiltonian.coeffs):
        pauli_str = str(pauli)[::-1] # Reverse to map Qiskit order (q0 -> q_N)
        weight = coeff.real
        
        arrays = []
        for i, char in enumerate(pauli_str):
            # Base 2x2 Pauli Matrices
            if char == 'I': mat = np.array([[1, 0], [0, 1]], dtype=complex)
            elif char == 'X': mat = np.array([[0, 1], [1, 0]], dtype=complex)
            elif char == 'Y': mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
            elif char == 'Z': mat = np.array([[1, 0], [0, -1]], dtype=complex)
            
            # Absorb the energy coefficient into the first tensor
            if i == 0:
                mat = weight * mat
                
            # Reshape into Tensors with Bond Dimension = 1
            # quimb convention: ends have 3 indices, middle tensors have 4
            if i == 0:
                T = mat.reshape(1, 2, 2) # (bond_right, phys_out, phys_in)
            elif i == num_qubits - 1:
                T = mat.reshape(1, 2, 2) # (bond_left, phys_out, phys_in)
            else:
                T = mat.reshape(1, 1, 2, 2) # (bond_left, bond_right, phys_out, phys_in)
                
            arrays.append(T)
            
        # Create the MPO for this specific Pauli string
        string_mpo = qtn.MatrixProductOperator(arrays)
        
        # Sum the MPOs together
        if mpo_total is None:
            mpo_total = string_mpo
        else:
            mpo_total = mpo_total + string_mpo
            
    print(f"MPO Bond Dimension before compression: {mpo_total.max_bond()}")
    
    print("\n--- 5. Compressing the MPO (The Core TN Advantage) ---")
    # Apply SVD to compress the Tensor Network, truncating weak correlations.
    # This keeps the physics intact while drastically reducing memory size!
    mpo_total.compress(max_bond=10, cutoff=1e-8)
    
    print(f"MPO Bond Dimension after compression: {mpo_total.max_bond()}")
    print(f"Number of Tensors in chain: {mpo_total.L}")
    
    return mpo_total

if __name__ == "__main__":
    qubit_op = get_qubit_hamiltonian()
    mpo_hamiltonian = build_mpo_from_paulis(qubit_op)

