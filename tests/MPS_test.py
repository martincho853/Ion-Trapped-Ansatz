import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit_aer import AerSimulator

import matplotlib.pyplot as plt

def create_qcmps_circuit(num_orbitals: int, num_aux: int = 2):
    # 1 physical qubit + auxiliary qubits
    qr = QuantumRegister(1 + num_aux, name="q")
    cr = ClassicalRegister(num_orbitals, name="meas_orbital")
    qc = QuantumCircuit(qr, cr)

    q_phys = qr[0]
    q_aux = qr[1:]

    # Sequential orbital generation
    for k in range(num_orbitals):
        # 1. Parameterized single-qubit rotations
        for qubit in qr:
            qc.ry(np.pi / 2, qubit)
            qc.rz(np.pi / 3, qubit)

        # 2. Entangling block (connecting physical qubit to auxiliary memory)
        for aux in q_aux:
            qc.cx(q_phys, aux)
        qc.cx(q_aux[0], q_aux[1])

        # 3. Mid-circuit measurement and reset of the physical qubit
        qc.measure(q_phys, cr[k])
        if k < num_orbitals - 1:
            qc.reset(q_phys)

    return qc

if __name__ == "__main__":
    # 1. Generate circuit for 3 orbitals using 3 total qubits
    qc = create_qcmps_circuit(num_orbitals=3, num_aux=2)
    print("--- Circuit Summary ---")
    print(f"Total physical qubits needed: {qc.num_qubits}")
    print(f"Total classical bits: {qc.num_clbits}")
    print(qc.draw(output="text"))

    # 2. Run on the local AerSimulator
    simulator = AerSimulator()
    transpiled_qc = transpile(qc, simulator)
    result = simulator.run(transpiled_qc, shots=1000).result()
    counts = result.get_counts()

    print("\n--- Measurement Outcomes (Sampled Bitstrings) ---")
    print(counts)

    # counts is the dict you got from result.get_counts()
    labels = sorted(counts.keys())
    values = [counts[k] for k in labels]

    plt.figure(figsize=(8, 5))
    plt.bar(labels, values, color="steelblue", edgecolor="black")
    plt.xlabel("Bitstring outcome")
    plt.ylabel("Counts")
    plt.title("Measurement Outcomes")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()