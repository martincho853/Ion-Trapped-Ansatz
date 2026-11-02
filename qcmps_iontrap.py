"""Trapped-ion-like noise for the QCMPS ansatz (qiskit-aer).

The noise model follows your pytket/Aer example:
  * depolarizing error p1q on every single-qubit gate,
  * depolarizing error p2q + thermal relaxation (T1, T2, gate_time) on every
    two-qubit gate (cx, or rxx if you compile to that),
  * optionally a readout error p_meas.

Noise is attached to GATE NAMES, so the circuit has to be compiled to gates
that the model knows. Your ansatz uses u and cu; cu is not a native gate, it
becomes 2 cx plus single-qubit gates. Everything here therefore transpiles to
basis_gates = ("u", "cx") first: each U is one single-qubit operation (an
arbitrary rotation, as on ion traps) and each cu costs 2 two-qubit gates.

The energy is always estimated from shots (the sequential measure + reset
circuit on qiskit-aer, see make_sampled_energy_fn in qcmps_core.py), so the
optimization and every reported energy include the noise:
       nm = ion_trap_noise_model()
       run_experiment(..., optimizer="COBYLA", noise_model=nm)
"""

ONE_QUBIT_GATES = ["u", "rz", "ry", "rx", "h"]     # single-qubit gates that carry p1q
TWO_QUBIT_GATES = ["cx", "rxx"]                    # two-qubit gates that carry p2q + relaxation
DEFAULT_BASIS = ("u", "cx")


def ion_trap_noise_model(p1q: float = 1e-4, p2q: float = 5e-3,
                         t1: float = 100.0, t2: float = 1.0,
                         gate_time: float = 50e-6, p_meas: float = 0.0):
    """
    Aer NoiseModel with trapped-ion-like errors. Times in seconds.

    p1q, p2q : depolarizing probabilities of the 1- and 2-qubit gates
    t1, t2   : relaxation and dephasing times; gate_time: duration of a
               two-qubit gate (the relaxation acts on both qubits of the gate)
    p_meas   : probability of flipping a measured bit (0 = perfect readout)

    Your example had t1 = 100e6 with the comment "100+ seconds"; the number
    is in seconds, so 100e6 would be three years. Here t1 = 100 s; at a 50 us
    gate time the difference is irrelevant (the T1 error is ~5e-7 either way).
    """
    from qiskit_aer.noise import (NoiseModel, ReadoutError, depolarizing_error,
                                  thermal_relaxation_error)

    if t2 > 2 * t1:
        raise ValueError("thermal relaxation needs t2 <= 2 * t1")
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(p1q, 1), ONE_QUBIT_GATES)

    # thermal_relaxation_error is a 1-qubit error; a 2-qubit gate needs the
    # 2-qubit one (one relaxation channel on each qubit), composed with the
    # depolarizing error.
    relax = thermal_relaxation_error(t1, t2, gate_time)
    err_2q = depolarizing_error(p2q, 2).compose(relax.tensor(relax))
    nm.add_all_qubit_quantum_error(err_2q, TWO_QUBIT_GATES)

    if p_meas > 0:
        nm.add_all_qubit_readout_error(ReadoutError([[1 - p_meas, p_meas],
                                                     [p_meas, 1 - p_meas]]))
    return nm


def compile_for_noise(qc, basis_gates=DEFAULT_BASIS, optimization_level: int = 1):
    """Transpile to the gates the noise model knows (symbolic parameters are fine)."""
    from qiskit import transpile
    return transpile(qc, basis_gates=list(basis_gates),
                     optimization_level=optimization_level)


def noisy_gate_counts(n_orb: int, n_aux: int, n_layers: int, entangler: str = "LU",
                      basis_gates=DEFAULT_BASIS) -> dict:
    """Number of two-qubit and single-qubit gates of the compiled ansatz.
    Rough guide to the damage: the circuit fidelity is about (1 - p2q)**n_2q."""
    from qcmps_core import build_ansatz

    qc, _ = build_ansatz(n_orb, n_aux, n_layers, entangler)
    ops = compile_for_noise(qc, basis_gates).count_ops()
    n_2q = sum(n for name, n in ops.items() if name in TWO_QUBIT_GATES)
    n_1q = sum(n for name, n in ops.items() if name not in TWO_QUBIT_GATES)
    return {"n_2q": int(n_2q), "n_1q": int(n_1q), "ops": dict(ops)}