"""Sanity checks of qcmps_tnvqe.py: python tests/tnvqe_check.py (a few seconds)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qiskit.quantum_info import Operator

from qcmps_core import build_ansatz, get_model, make_energy_and_grad_fn
from qcmps_tnvqe import (CEBULE_ISING_3, build_tn_circuit, build_tnvqe_ansatz,
                         n_tn_params, parse_cebule_input, transformed_hamiltonian)

N_ORB, N_AUX, N_LAYERS = 4, 1, 1


def check_identity():
    """x_tn = 0: the TN is the identity, so TN-VQE energy = QCMPS energy."""
    H = get_model("heisenberg_xxz", N_ORB, N_AUX)["H_small"]
    for three in (True, False):
        qc, th, ph = build_tnvqe_ansatz(N_ORB, N_AUX, N_LAYERS, 2, three_param=three)
        x_qc = np.random.default_rng(0).normal(size=len(th))
        e_tn = make_energy_and_grad_fn(qc, list(th) + list(ph), H, n_spectator=N_AUX).energy(
            np.concatenate([x_qc, np.zeros(len(ph))]))
        qc0, th0 = build_ansatz(N_ORB, N_AUX, N_LAYERS)
        e0 = make_energy_and_grad_fn(qc0, th0, H, n_spectator=N_AUX).energy(x_qc)
        assert abs(e_tn - e0) < 1e-12, (three, e_tn, e0)
        U = Operator(build_tn_circuit(N_ORB, 2, np.zeros(len(ph)), three)).data
        assert np.allclose(U, np.eye(2 ** N_ORB))
    print("identity: x_tn = 0 gives the QCMPS energy")


def check_transformed_hamiltonian():
    """Appended TN measuring H == plain QCMPS measuring H' = U^dag H U; same spectrum."""
    H = get_model("tfim", N_ORB, N_AUX)["H_small"]
    rng = np.random.default_rng(1)
    for three in (True, False):
        L = 2
        qc, th, ph = build_tnvqe_ansatz(N_ORB, N_AUX, N_LAYERS, L, three_param=three)
        x_qc, x_tn = rng.normal(size=len(th)), rng.normal(size=len(ph))
        e_tn = make_energy_and_grad_fn(qc, list(th) + list(ph), H, n_spectator=N_AUX).energy(
            np.concatenate([x_qc, x_tn]))
        Hp = transformed_hamiltonian(H, x_tn, L, three)
        qc0, th0 = build_ansatz(N_ORB, N_AUX, N_LAYERS)
        e_hp = make_energy_and_grad_fn(qc0, th0, Hp, n_spectator=N_AUX).energy(x_qc)
        assert abs(e_tn - e_hp) < 1e-10, (three, e_tn, e_hp)
        ev, ev_p = (np.linalg.eigvalsh(M.to_matrix()) for M in (H, Hp))
        assert np.allclose(ev, ev_p)
        print(f"H' ({'3' if three else '1'}-param, {L} TN layers): energies agree "
              f"({e_tn:.10f}), same spectrum; {len(H)} -> {len(Hp)} Pauli terms")


def check_gradient():
    """Joint adjoint gradient vs central finite differences."""
    H = get_model("mixed_field_ising", N_ORB, N_AUX)["H_small"]
    qc, th, ph = build_tnvqe_ansatz(N_ORB, N_AUX, N_LAYERS, 1)
    f = make_energy_and_grad_fn(qc, list(th) + list(ph), H, n_spectator=N_AUX)
    x = np.random.default_rng(2).normal(size=len(th) + len(ph))
    _, g = f(x)
    h = 1e-6
    fd = np.array([(f.energy(x + h * e) - f.energy(x - h * e)) / (2 * h)
                   for e in np.eye(len(x))])
    err = np.max(np.abs(g - fd))
    assert err < 1e-6, err
    print(f"gradient: max |adjoint - finite diff| = {err:.1e} over {len(x)} parameters "
          f"({len(th)} QC + {len(ph)} TN)")


def check_cebule_parser():
    H, cfg = parse_cebule_input(CEBULE_ISING_3)
    assert H.num_qubits == 3 and len(H) == 5
    dense = H.to_matrix()
    # Z0 Z1 coefficient: qubit 0 = rightmost Pauli character in qiskit labels
    assert dict(H.to_list())["IZZ"] == 0.25 and dict(H.to_list())["XII"] == -0.5
    assert cfg == {"n_layers": 3, "n_layers_tn": 3, "three_param": True, "maxiter": 100}
    assert n_tn_params(3, 3, True) == 3 * 2 * 9
    print(f"cebule parser: 3-site Ising, ground energy {np.linalg.eigvalsh(dense)[0]:.8f}")


if __name__ == "__main__":
    check_identity()
    check_transformed_hamiltonian()
    check_gradient()
    check_cebule_parser()
    print("all TN-VQE checks passed")
