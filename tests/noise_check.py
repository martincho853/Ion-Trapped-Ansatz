"""Sanity checks of qcmps_noise.py: python tests/noise_check.py (about a minute)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qiskit import QuantumCircuit
from qiskit.quantum_info import PTM, SparsePauliOp, Statevector

import qcmps_noise
from qiskit_aer.noise import depolarizing_error
from qcmps_noise import (_sign_of_flips, depolarizing_parameter, electron_check,
                         idle_z_probability, make_noisy_energy_fn, noisy_energy, orbital_sign_flips,
                         reoptimize, to_native)
from qcmps_core import build_sequential_circuit

RESULTS = os.path.join(os.path.dirname(__file__), "..", "simulation_results", "3_molecules", "results")
SMALL = os.path.join(os.path.dirname(__file__), "..", "simulation_results", "2_dmrg_start_8_models", "results")


def check_device_values():
    """p1, p2 are Pauli-fault probabilities; idle errors follow the published rates."""
    for n, p in ((1, 2e-5), (2, 1e-3)):
        error = depolarizing_error(depolarizing_parameter(p, n), n)
        # the identity Pauli has probability 1 - p (from the channel's Pauli transfer matrix)
        shrink = PTM(error.to_quantumchannel()).data[1, 1]
        fault = (1 - shrink) * (4 ** n - 1) / 4 ** n
        assert abs(fault - p) < 1e-12, (n, fault, p)
    assert abs(idle_z_probability(1.0) - (0.0028 + np.sin(0.043) ** 2)) < 1e-12
    print(f"device values: idle Z {idle_z_probability(1e-4):.1e} per rzz, "
          f"{idle_z_probability(1e-3):.1e} per measurement")


def check_controlled_u():
    """The native circuit (without resets, idles and measurements) is the original unitary."""
    x = np.random.default_rng(1).uniform(-3, 3, 99)
    ref = build_sequential_circuit(1, 2, 2, x, "AU", "Z").remove_final_measurements(inplace=False)
    for rzz_per_cu in (1, 2):
        native = to_native(build_sequential_circuit(1, 2, 2, x, "AU", "Z"), rzz_per_cu)
        gates = QuantumCircuit(3)
        for inst in native.data:
            if inst.operation.name in ("rz", "ry", "rzz"):
                gates.append(inst.operation, [native.find_bit(q).index for q in inst.qubits])
        overlap = Statevector(ref).inner(Statevector(gates))
        assert abs(abs(overlap) - 1) < 1e-9, (rzz_per_cu, overlap)
        print(f"{rzz_per_cu} rzz per controlled-U: same state as the original block, "
              f"{native.count_ops()['rzz']} rzz")


def check_native_gates():
    x = np.random.default_rng(2).uniform(-3, 3, 66)
    native = to_native(build_sequential_circuit(2, 3, 1, x, "LU", "XZ"))
    names = set(native.count_ops())
    assert names <= {"ry", "rz", "rzz", "measure", "reset", "id"}, names
    assert native.count_ops()["rzz"] == 2 * 3, native.count_ops()
    print("native gate set and 1 rzz per controlled-U:", dict(native.count_ops()))


def load(name, entangler, D, layers, folder=None):
    with open(os.path.join(folder or RESULTS, f"sweep_{name}_{entangler}_L_BFGS_B_exact_init-dmrg.json")) as f:
        return next(r for r in json.load(f)["grid"] if r["bond_dim"] == D and r["n_layers"] == layers)


def energy(name, r, **kw):
    return noisy_energy(name, r["n_orb"], r["n_aux"], r["n_layers"], r["entangler"], r["params"],
                        flips=orbital_sign_flips(name, r), **kw)


def check_electron_check():
    """All-Z: exact count. Mixed bases: only what the Z orbitals can rule out."""
    bits = np.array([[1, 1, 0, 0], [1, 1, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
    assert electron_check(bits, "ZZZZ", 2).tolist() == [True, False, False, False]
    # orbital 3 in X: 2 seen is fine, 3 seen is not, 1 seen is fine, 0 seen cannot reach 2
    assert electron_check(bits, "ZZZX", 2).tolist() == [True, False, True, False]
    # orbitals 2 and 3 in X: whatever they read is ignored, and 0 seen can still reach 2
    assert electron_check(bits, "ZZXX", 2).tolist() == [True, True, True, True]
    print("electron check: right outcomes kept")


def check_postselection():
    """Without noise nothing is discarded; with noise shots go (the energy need not improve)."""
    r = load("h2o_631g", "AU", 2, 1)
    clean = energy("h2o_631g", r, scale=0, shots=4096, seed=0)["post"]
    assert clean["kept_fraction"] > 0.999, clean
    noisy = energy("h2o_631g", r, scale=10, shots=4096, seed=0)
    raw, post = noisy["energy"] - r["exact_energy"], noisy["post"]["energy"] - r["exact_energy"]
    print(f"scale 0 keeps {clean['kept_fraction']:.2%}; scale 10 keeps "
          f"{noisy['post']['kept_fraction']:.1%}, all-Z groups "
          f"{noisy['post']['kept_fraction_all_z']:.1%} ({noisy['post']['n_groups_all_z']} of "
          f"{noisy['n_groups']} groups); error {raw:+.3f} -> {post:+.3f} Ha")
    assert noisy["post"]["kept_fraction"] < clean["kept_fraction"]


def check_reoptimize():
    """The optimizer runs under noise and scores the result with fresh shots."""
    r = load("h2", "LU", 2, 2, SMALL)
    flips = orbital_sign_flips("h2", r)
    fn = lambda shots, seed: make_noisy_energy_fn("h2", r["n_orb"], r["n_aux"], 2, "LU", 1.0, shots,
                                                  seed, None, flips)
    o = reoptimize(fn(128, 1), fn(1024, 2), r["params"], maxiter=120, repeats=2)
    assert o["n_evaluations"] > 0 and len(o["params"]) == len(r["params"]) and o["stderr"] is not None
    print(f"re-optimization runs: {o['n_evaluations']} evaluations, energy {o['energy']:.4f}")


def check_energy():
    """Without noise, shots reproduce the saved VQE energy; noise raises it."""
    r = load("h2o_631g", "AU", 2, 1)
    clean = energy("h2o_631g", r, scale=0, shots=8192, seed=0)
    delta = clean["energy"] - r["energy_without_penalty"]
    print(f"scale 0: {delta:+.2e} Ha from the saved energy, stderr {clean['stderr']:.1e}")
    assert abs(delta) < 5 * clean["stderr"]
    noisy = energy("h2o_631g", r, scale=30, shots=8192, seed=0)
    print(f"scale 30: {noisy['energy_with_penalty'] - r['vqe_energy']:+.3f} Ha")
    assert noisy["energy_with_penalty"] > clean["energy_with_penalty"] + 5 * clean["stderr"]


def check_orbital_signs():
    """A Hamiltonian with flipped orbital signs is detected and the energy still matches."""
    r = load("h2_631g", "LU", 8, 2)
    true_get_model = qcmps_noise.get_model
    # this process may already have the other signs; if not, force them (spatial orbital 1)
    wrong = [] if orbital_sign_flips("h2_631g", r) else [2, 3]

    def flipped(name, n_orb, n_aux, **kw):
        m = dict(true_get_model(name, n_orb, n_aux, **kw))
        for key, shift in (("H_small", 0), ("H_full", n_aux)):
            H = m[key]
            signs = [_sign_of_flips(P, [shift + i for i in wrong]) for P in H.paulis]
            m[key] = SparsePauliOp(H.paulis, H.coeffs * np.array(signs))
        return m

    qcmps_noise.get_model = flipped
    try:
        flips = orbital_sign_flips("h2_631g", r)
        e = energy("h2_631g", r, scale=0, shots=8192, seed=0)
    finally:
        qcmps_noise.get_model = true_get_model
    delta = e["energy"] - r["energy_without_penalty"]
    print(f"forced sign flip: found {flips}, {delta:+.2e} Ha, stderr {e['stderr']:.1e}")
    assert flips and abs(delta) < 5 * e["stderr"]


if __name__ == "__main__":
    check_device_values()
    check_controlled_u()
    check_native_gates()
    check_energy()
    check_orbital_signs()
    check_electron_check()
    check_postselection()
    check_reoptimize()
    print("all checks passed")
