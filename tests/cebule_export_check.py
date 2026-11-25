"""Checks of qcmps_cebule.py (offline): python tests/cebule_export_check.py."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qiskit import qasm3
from qiskit.quantum_info import SparsePauliOp, Statevector

from qcmps_cebule import build_run, qcmps_qasm, to_cebule_operators
from qcmps_core import build_ansatz, get_model, make_energy_and_grad_fn
from qcmps_tnvqe import parse_cebule_input


def check_qasm_reproduces_circuit():
    """The exported QASM, read back and bound in declaration order, is our state."""
    for n_orb, n_aux, n_layers, ent in ((3, 1, 1, "LU"), (4, 2, 2, "LU"), (3, 2, 1, "AU")):
        qc, theta = build_ansatz(n_orb, n_aux, n_layers, ent)
        x = np.random.default_rng(n_orb + n_aux).uniform(-np.pi, np.pi, len(theta))
        ref = Statevector(qc.assign_parameters(dict(zip(theta, x))))
        back = qasm3.loads(qcmps_qasm(n_orb, n_aux, n_layers, ent))
        params = sorted(back.parameters, key=lambda p: p.name)   # Cebule binds in name order
        assert len(params) == len(theta)
        got = Statevector(back.assign_parameters(dict(zip(params, x))))
        fid = abs(np.vdot(ref.data, got.data)) ** 2
        assert fid > 1 - 1e-12, (n_orb, n_aux, n_layers, ent, fid)
        ops = dict(back.count_ops())
        assert set(ops) <= {"rz", "ry", "cx"}, ops
        print(f"QASM {ent} n_orb={n_orb} n_aux={n_aux} L={n_layers}: fidelity {fid:.15f}, "
              f"gates {ops}")


def check_operators_roundtrip():
    """Cebule strings + offset give back H_full; the energy on the QASM circuit matches."""
    for name, n_orb in (("tfim", 3), ("fermi_hubbard", 4)):
        n_aux = 1
        model = get_model(name, n_orb, n_aux)
        coeffs, ops, offset = to_cebule_operators(model["H_full"])
        H, _ = parse_cebule_input(json.dumps({"H_coeff_values": coeffs, "H_operators": ops}))
        n = n_aux + n_orb
        H = SparsePauliOp(H.paulis, H.coeffs)
        if H.num_qubits < n:                      # top qubits untouched: pad with identity
            H = SparsePauliOp("I" * (n - H.num_qubits)).tensor(H)
        H_back = (H + SparsePauliOp("I" * n, offset)).simplify()
        assert np.allclose(H_back.to_matrix(), model["H_full"].to_matrix())

        qc, theta = build_ansatz(n_orb, n_aux, 1)
        x = np.random.default_rng(3).normal(size=len(theta))
        back = qasm3.loads(qcmps_qasm(n_orb, n_aux, 1))
        params = sorted(back.parameters, key=lambda p: p.name)   # Cebule binds in name order
        psi = Statevector(back.assign_parameters(dict(zip(params, x))))
        e_cebule = float(np.real(psi.expectation_value(H))) + offset
        e_ours = make_energy_and_grad_fn(qc, theta, model["H_small"], n_spectator=n_aux).energy(x)
        assert abs(e_cebule - e_ours) < 1e-10, (name, e_cebule, e_ours)
        print(f"operators {name}: {len(ops)} strings, offset {offset:+.3f}; energy on QASM "
              f"circuit {e_cebule:.10f} = ours")


def check_build_run():
    payload, ref, _ = build_run("tfim", 3, 1, 1, 1, init="random")
    assert ref["n_qubits"] == 4 and ref["n_theta"] == 2 + 1 * (1 + 2)
    assert len(payload["phi_init"]) == ref["n_phi"]
    assert payload["n_iterations"] >= ref["n_phi"] + ref["n_theta"] + 2
    try:
        build_run("tfim", 3, 1, 1, 1, init="random", n_iterations=10)
        raise AssertionError("a too-small COBYLA budget must be rejected")
    except ValueError:
        pass
    print(f"build_run: {ref['n_phi']} phi + {ref['n_theta']} theta, "
          f"n_iterations {payload['n_iterations']}")


if __name__ == "__main__":
    check_qasm_reproduces_circuit()
    check_operators_roundtrip()
    check_build_run()
    print("all Cebule export checks passed")
