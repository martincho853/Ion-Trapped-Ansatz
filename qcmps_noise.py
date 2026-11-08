"""
Noise resilience of the QCMPS circuit on a generic trapped-ion device.

Only the real sequential circuit is used (1 + n_aux qubits, measure + reset of
q0 after every block): the fewer qubits are the point of the ansatz. The saved
optimized parameters of a qcmps_sweeps.py run are evaluated under noise for
several noise strengths and, with --reoptimize, improved under that noise with a
gradient-free optimizer starting from them. For molecules every result also has
the post-selected energy (see electron_check), from the same shots.

Device model (ION_TRAP): native gates ry, rz, rzz, all-to-all connectivity.
  - p1, p2: probability of a Pauli fault after an ry / rzz gate (depolarizing); rz
    is virtual, so noiseless. A controlled-U takes one rzz with an arbitrary angle or, with
    --rzz-per-cu 2, two fixed-angle ones (a device without arbitrary-angle gates).
  - p_meas: bit flip of a measurement outcome. p_init: wrong initial or reset state.
  - dephasing_linear, dephasing_quadratic, coherent_to_incoherent: qubits that wait
    get a Z error with the probability of idle_z_probability. They wait for t_gate
    during every rzz (gates run one at a time) and t_meas during every measurement
    + reset of q0.
`scale` multiplies all error probabilities together. The defaults follow the published
values of the Quantinuum H2-1E emulator, rounded and with one p_meas for both outcomes;
this is a reference point for a generic device, not a model of H2. t_gate and t_meas are
ASSUMPTIONS (the real waits include ion transport and may be much longer, try
--device t_gate=... t_meas=...). Not included: crosstalk, transport as such, leakage,
coherent dephasing (it is applied as random Z errors), angle-dependent gate errors.

  python qcmps_noise.py --hamiltonian h2_631g --bond-dims 2 4 8 --layers 2
  python qcmps_noise.py --hamiltonian h2o_631g --rzz-per-cu 2 --device p2=5e-3 p1=1e-4
  python qcmps_noise.py --hamiltonian h2_631g --bond-dims 2 --reoptimize --maxiter 1000
  python qcmps_noise.py --smoke
"""

import argparse
import json
import os
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import IGate, UGate
from qiskit.quantum_info import Statevector
from qiskit.synthesis import OneQubitEulerDecomposer
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, pauli_error
from scipy.linalg import schur
import time


from hamiltonians_to_test import MOLECULES
from qcmps_core import _pauli_chars, build_ansatz, build_sequential_circuit, get_model, optimize

ION_TRAP = {"p1": 2e-5, "p2": 1e-3, "p_meas": 1e-3, "p_init": 4e-5,
            "dephasing_linear": 0.0028,        # 1 / s
            "dephasing_quadratic": 0.043,      # rad / s
            "coherent_to_incoherent": 2.0,
            "t_gate": 1e-4, "t_meas": 1e-3}    # s, assumed
NATIVE_GATES = ["ry", "rz", "rzz"]

RESULTS_DIR = "simulation_results/3_molecules/results"
OUT_DIR = "simulation_results/4_noise_ion_trap"
SCALES = [0, 0.1, 0.3, 1, 3, 10]
SHOTS = 8192
OPT_SHOTS = 1024       # per group, at every evaluation of the re-optimization
EVAL_REPEATS = 3       # independent evaluations of the re-optimized parameters


def depolarizing_parameter(fault: float, n_qubits: int) -> float:
    """Aer's depolarizing parameter for a probability `fault` of a non-identity Pauli."""
    return fault * 4 ** n_qubits / (4 ** n_qubits - 1)


def idle_z_probability(duration: float, device: dict | None = None) -> float:
    """Probability of a Z error on a qubit that waits for `duration` seconds."""
    d = {**ION_TRAP, **(device or {})}
    f = d["coherent_to_incoherent"] * d["dephasing_quadratic"]
    return d["dephasing_linear"] * duration + float(np.sin(0.5 * f * duration) ** 2)


def ion_trap_noise(scale: float = 1.0, device: dict | None = None) -> NoiseModel:
    """Aer noise model of the device, with all error probabilities times `scale`."""
    d = {**ION_TRAP, **(device or {})}
    model = NoiseModel(basis_gates=NATIVE_GATES)
    if scale == 0:
        return model

    model.add_all_qubit_quantum_error(
        depolarizing_error(depolarizing_parameter(scale * d["p1"], 1), 1), ["ry"])
    model.add_all_qubit_quantum_error(
        depolarizing_error(depolarizing_parameter(scale * d["p2"], 2), 2), ["rzz"])
    p = scale * d["p_meas"]
    model.add_all_qubit_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]))
    p = scale * d["p_init"]
    model.add_all_qubit_quantum_error(pauli_error([("X", p), ("I", 1 - p)]), ["reset"])
    for label, t in (("idle_gate", d["t_gate"]), ("idle_meas", d["t_meas"])):
        p = min(1.0, scale * idle_z_probability(t, d))
        model.add_all_qubit_quantum_error(pauli_error([("Z", p), ("I", 1 - p)]), [label])
    return model


def controlled_u_parts(u):
    """
    Controlled-U with one rzz: U = V diag(e^{ia}, e^{ib}) V^dagger, so CU = V on
    the target after a phase on the control and CRz(d) = Rz(d / 2) RZZ(-d / 2),
    with d = b - a, after V^dagger on the target. Returns (single-qubit gate on
    the target before the rzz, rzz angle, gates after it on control and target).
    """
    T, V = schur(u, output="complex")      # V is unitary even when U is close to the identity
    a, b = np.angle(np.diag(T))
    d = b - a
    before = np.diag(np.exp([-0.25j * d, 0.25j * d])) @ V.conj().T
    phase = np.diag([1, np.exp(0.5j * (a + b))])
    return before, -d / 2, phase, V


def to_native(qc: QuantumCircuit, rzz_per_cu: int = 1) -> QuantumCircuit:
    """
    The sequential circuit in native gates, ready for ion_trap_noise: initial
    resets (for p_init), consecutive single-qubit gates merged into rz ry rz,
    rzz_per_cu rzz per controlled-U (1: arbitrary angle, 2: the two CNOTs of the
    usual decomposition, each one rzz(-pi / 2)), and idle markers on the qubits
    that wait.
    """
    if rzz_per_cu not in (1, 2):
        raise ValueError(f"rzz_per_cu must be 1 or 2 (got {rzz_per_cu})")
    euler = OneQubitEulerDecomposer("ZYZ")
    native = QuantumCircuit(*qc.qregs, *qc.cregs)
    native.reset(native.qubits)
    pending = {q: np.eye(2, dtype=complex) for q in native.qubits}
    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    rz_quarter = np.diag(np.exp([-0.25j * np.pi, 0.25j * np.pi]))

    def flush(q):
        th, ph, la = euler.angles(pending[q])
        if abs(th) > 1e-12:
            native.rz(la, q)
            native.ry(th, q)
            native.rz(ph, q)
        else:
            native.rz(la + ph, q)
        pending[q] = np.eye(2, dtype=complex)

    def idle(label, busy):
        for q in native.qubits:
            if q not in busy:
                native.append(IGate(label=label), [q])

    def rzz(angle, control, target):
        flush(control)
        flush(target)
        native.rzz(angle, control, target)
        idle("idle_gate", (control, target))

    def cx(control, target):               # H CZ H, CZ = Rz(pi / 2) Rz(pi / 2) RZZ(-pi / 2)
        pending[target] = hadamard @ pending[target]
        rzz(-np.pi / 2, control, target)
        pending[control] = rz_quarter
        pending[target] = hadamard @ rz_quarter

    for inst in qc.data:
        name, qubits = inst.operation.name, inst.qubits
        if name == "cu":
            th, ph, la, gamma = (float(v) for v in inst.operation.params)
            assert gamma == 0.0
            control, target = qubits
            if rzz_per_cu == 1:
                before, angle, phase, after = controlled_u_parts(UGate(th, ph, la).to_matrix())
                pending[target] = before @ pending[target]
                rzz(angle, control, target)
                pending[control] = phase
                pending[target] = after
            else:
                definition = inst.operation.definition
                local = dict(zip(definition.qubits, qubits))
                for sub in definition.data:
                    if sub.operation.name == "cx":
                        cx(local[sub.qubits[0]], local[sub.qubits[1]])
                    else:
                        q = local[sub.qubits[0]]
                        pending[q] = sub.operation.to_matrix() @ pending[q]
        elif name == "measure":
            flush(qubits[0])
            native.append(inst)
            idle("idle_meas", qubits)
        elif name == "reset":
            pending[qubits[0]] = np.eye(2, dtype=complex)
            native.append(inst)
        else:
            pending[qubits[0]] = inst.operation.to_matrix() @ pending[qubits[0]]
    for q in native.qubits:
        flush(q)
    return native


def _sign_of_flips(pauli, flips) -> int:
    """How an X / Y on a sign-flipped orbital changes the sign of a Pauli term."""
    chars = _pauli_chars(pauli)
    return -1 if sum(chars[i] in "XY" for i in flips) % 2 else 1


def orbital_sign_flips(name, r, tol: float = 1e-6):
    """
    The molecular orbitals of two runs can differ by signs: the same physics, but
    saved parameters only fit the Hamiltonian of their own run. Returns the
    orbital qubits to flip so that the saved record r reproduces its energy.
    Stops if no choice of signs does.
    """
    m = get_model(name, r["n_orb"], r["n_aux"])
    qc, theta = build_ansatz(r["n_orb"], r["n_aux"], r["n_layers"], r["entangler"])
    psi = Statevector(qc.assign_parameters(dict(zip(theta, r["params"])))).data
    H = m["H_full"].to_matrix(sparse=True)
    spatial = r["n_orb"] // 2 if name in MOLECULES else 0
    indices = np.arange(len(psi))
    for chosen in product((0, 1), repeat=spatial):
        flips = [2 * k + spin for k, c in enumerate(chosen) if c for spin in (0, 1)]
        mask = sum(1 << (r["n_aux"] + i) for i in flips)
        signs = 1 - 2 * (np.bitwise_count(indices & mask).astype(int) % 2)
        phi = signs * psi
        if abs(np.real(np.vdot(phi, H @ phi)) - r["vqe_energy"]) < tol:
            return flips
    raise SystemExit(f"{name}: the saved parameters do not reproduce their energy "
                     f"{r['vqe_energy']} on this Hamiltonian")


def gate_counts(native: QuantumCircuit) -> dict:
    ops = native.count_ops()
    return {"rzz": ops.get("rzz", 0), "ry": ops.get("ry", 0),
            "measure": ops.get("measure", 0), "reset": ops.get("reset", 0)}


def electron_check(bits, bases, n_electrons):
    """
    Which outcomes can come from a state with n_electrons (post-selection). Only
    the orbitals measured in Z show their occupation, so a group checks that the
    electrons it sees are at most n_electrons and that the orbitals it does not
    see (X or Y) can hold the rest. An all-Z group checks the exact count. Errors
    that keep the number of electrons are not detected.
    bits[s, i] = outcome of orbital i in sample s; bases[i] = its basis.
    """
    in_z = [i for i, b in enumerate(bases) if b == "Z"]
    seen = bits[:, in_z].sum(axis=1)
    return (seen <= n_electrons) & (seen >= n_electrons - (len(bases) - len(in_z)))


def make_noisy_energy_fn(name, n_orb, n_aux, n_layers, entangler, scale=1.0, shots=SHOTS,
                         seed=None, device=None, flips=(), rzz_per_cu=1):
    """
    Returns evaluate(x): <H> of the circuit with parameters x under noise, from
    `shots` runs per qubit-wise commuting group, with new shots at every call.
    "energy" is the physical H, what a chemist reads (noise can take the state out
    of the electron sector, so it is not variational); "energy_with_penalty" adds
    the particle penalty and "stderr" is the shot-noise standard error of "energy".
    For molecules, "post" has the same energy after discarding the shots that fail
    electron_check, and the fraction of shots kept. flips: see orbital_sign_flips.
    """
    model = get_model(name, n_orb, 0)
    H, n_electrons = model["H_small"], model["n_electrons"]
    H_phys = get_model(name, n_orb, 0, particle_penalty=0)["H_small"]
    phys = dict(zip(H_phys.paulis.to_labels(), H_phys.coeffs))
    sim = AerSimulator(noise_model=ion_trap_noise(scale, device))
    rng = np.random.default_rng(seed)

    groups = []                                # (basis of every orbital, terms)
    for group in H.group_commuting(qubit_wise=True):
        bases = ["Z"] * n_orb
        terms = []
        for pauli, coeff in zip(group.paulis, group.coeffs):
            chars = _pauli_chars(pauli)
            for i, c in enumerate(chars):
                if c != "I":
                    bases[i] = c
            sign = _sign_of_flips(pauli, flips)
            terms.append((sign * float(np.real(coeff)),
                          sign * float(np.real(phys.get(pauli.to_label(), 0))),
                          [i for i, c in enumerate(chars) if c != "I"]))
        groups.append((bases, terms))

    def evaluate(x):
        circuits = [to_native(build_sequential_circuit(n_orb, n_aux, n_layers, x, entangler, bases),
                              rzz_per_cu) for bases, _ in groups]
        result = sim.run(circuits, shots=shots, seed_simulator=int(rng.integers(2 ** 31))).result()
        total, total_phys, variance = 0.0, 0.0, 0.0
        post_energy, post_variance, kept, kept_z, empty = 0.0, 0.0, [], [], 0
        for k, (bases, terms) in enumerate(groups):
            counts = result.get_counts(k)
            bits = np.array([[int(b) for b in key.replace(" ", "")[::-1]] for key in counts])
            weights = np.array(list(counts.values())) / shots
            values = np.zeros(len(weights))    # physical energy of every distinct outcome
            for coeff, coeff_phys, support in terms:
                sign = 1 - 2 * (bits[:, support].sum(axis=1) % 2) if support else 1
                total += coeff * float(np.sum(weights * sign))
                values = values + coeff_phys * sign
            mean = float(np.sum(weights * values))
            total_phys += mean
            variance += float(np.sum(weights * (values - mean) ** 2)) / shots
            if n_electrons is None:
                continue
            keep = electron_check(bits, bases, n_electrons)
            fraction = float(weights[keep].sum())
            kept.append(fraction)
            if all(b == "Z" for b in bases):
                kept_z.append(fraction)
            if fraction == 0:                  # nothing left: this group stays unfiltered
                empty += 1
                keep, fraction = np.ones(len(weights), dtype=bool), 1.0
            w = weights[keep] / fraction
            mean = float(np.sum(w * values[keep]))
            post_energy += mean
            post_variance += float(np.sum(w * (values[keep] - mean) ** 2)) / (fraction * shots)
        out = {"energy": total_phys, "energy_with_penalty": total,
               "stderr": float(np.sqrt(variance)), "n_groups": len(groups),
               "gates": gate_counts(circuits[0])}
        if n_electrons is not None:
            out["post"] = {"energy": post_energy, "stderr": float(np.sqrt(post_variance)),
                           "kept_fraction": float(np.mean(kept)),
                           "kept_fraction_all_z": float(np.mean(kept_z)) if kept_z else None,
                           "n_groups_all_z": len(kept_z), "n_groups_unfiltered": empty}
        return out

    return evaluate


def noisy_energy(name, n_orb, n_aux, n_layers, entangler, x, scale=1.0, shots=SHOTS,
                 seed=None, device=None, flips=(), rzz_per_cu=1):
    """One evaluation of make_noisy_energy_fn."""
    return make_noisy_energy_fn(name, n_orb, n_aux, n_layers, entangler, scale, shots,
                                seed, device, flips, rzz_per_cu)(x)


def reoptimize(train, final, x0, optimizer="COBYLA", maxiter=1000, repeats=EVAL_REPEATS):
    """
    Improve x0 under noise, minimizing the energy with the penalty as estimated by
    train(x). The result is scored by `repeats` new estimates of final(x), not by
    the optimizer's last value, which is biased low by the shot noise: "energy" is
    their mean and "stderr" its standard error.
    """
    options = {"maxiter": maxiter}
    if optimizer == "COBYLA":
        options["rhobeg"] = 0.1                # small first steps: x0 is already good
    out = optimize(np.asarray(x0, dtype=float), lambda x: train(x)["energy_with_penalty"],
                   optimizer=optimizer, options=options)
    scored = [final(out["x"]) for _ in range(repeats)]
    energies = [e["energy"] for e in scored]
    post = {"energy": float(np.mean([e["post"]["energy"] for e in scored]))} if "post" in scored[0] else {}
    return {"energy": float(np.mean(energies)), **({"post": post} if post else {}),
            "energy_with_penalty": float(np.mean([e["energy_with_penalty"] for e in scored])),
            "stderr": float(np.std(energies, ddof=1) / np.sqrt(repeats)) if repeats > 1 else None,
            "optimizer": optimizer, "n_evaluations": len(out["history"]),
            "history": [float(e) for e in out["history"]], "params": out["x"].tolist()}


def hartree_fock_energy(name, n_orb):
    """Lowest determinant with the right number of electrons; None for spin models."""
    m = get_model(name, n_orb, 0, particle_penalty=0)
    if m["n_electrons"] is None:
        return None
    diagonal = m["H_small"].to_matrix(sparse=True).diagonal().real
    ones = np.array([bin(i).count("1") for i in range(2 ** n_orb)])
    return float(diagonal[ones == m["n_electrons"]].min())


def run(args):
    """Evaluate (and optionally re-optimize) every (entangler, D) at every noise strength."""
    os.makedirs(args.out_dir, exist_ok=True)
    t_run = time.perf_counter()
    curves = []
    reference = None
    for entangler in args.entanglers:
        path = os.path.join(args.results_dir,
                            f"sweep_{args.hamiltonian}_{entangler}_L_BFGS_B_exact_init-dmrg.json")
        with open(path) as f:
            grid = json.load(f)["grid"]
        for D in args.bond_dims:
            r = next((r for r in grid if r["bond_dim"] == D and r["n_layers"] == args.layers), None)
            if r is None:
                print(f"{entangler}, D = {D}, {args.layers} layers: not in {path}, skipped")
                continue
            reference = r["exact_energy"]
            flips = orbital_sign_flips(args.hamiltonian, r)
            points = []
            for scale in args.scales:
                def energy_fn(shots, seed):
                    return make_noisy_energy_fn(
                        args.hamiltonian, r["n_orb"], r["n_aux"], r["n_layers"], entangler, scale,
                        shots, seed, args.device, flips, args.rzz_per_cu)

                final = energy_fn(args.shots, args.seed)
                t0 = time.perf_counter()
                e = final(r["params"])
                e["seconds"] = time.perf_counter() - t0
                e.update(scale=scale, p2=scale * {**ION_TRAP, **(args.device or {})}["p2"],
                         error=e["energy"] - reference)
                points.append(e)
                print(f"{entangler} D={D} scale={scale:g}: error {e['error']:+.3e} "
                      f"+- {e['stderr']:.1e}, {e['gates']['rzz']} rzz, "
                      f"{e['seconds']:.1f} s", flush=True)
                if "post" in e:
                    e["post"]["error"] = e["post"]["energy"] - reference
                    print(f"  post-selected: error {e['post']['error']:+.3e} "
                          f"+- {e['post']['stderr']:.1e}, kept "
                          f"{e['post']['kept_fraction']:.1%} of the shots", flush=True)
                if args.reoptimize and scale > 0:
                    t0 = time.perf_counter()
                    o = reoptimize(energy_fn(args.opt_shots, args.seed + 1), final, r["params"],
                                   args.optimizer, args.maxiter, args.eval_repeats)
                    o["seconds"] = time.perf_counter() - t0
                    o["error"] = o["energy"] - reference
                    e["reoptimized"] = o
                    print(f"  re-optimized ({o['n_evaluations']} evaluations, "
                          f"{o['seconds'] / 60:.1f} min): error "
                          f"{o['error']:+.3e} +- {o['stderr']:.1e}", flush=True)
            curves.append({"entangler": entangler, "bond_dim": D, "n_layers": args.layers,
                           "n_qubits_hardware": r["n_aux"] + 1, "noiseless_error": r["error"],
                           "points": points})
    if not curves:
        raise SystemExit("no saved results match; nothing to do")
    n_orb = next(r["n_orb"] for r in grid)
    out = {"hamiltonian": args.hamiltonian, "exact_energy": reference, "shots": args.shots,
           "seconds": time.perf_counter() - t_run, "device": {**ION_TRAP, **(args.device or {})}, 
           "rzz_per_cu": args.rzz_per_cu, "hartree_fock_error": (lambda e: None if e is None else e - reference)(
            hartree_fock_energy(args.hamiltonian, n_orb)),
           "product_state_error": None if grid[0].get("product_energy") is None
           else grid[0]["product_energy"] - reference, "curves": curves}
    name = (f"noise_{args.hamiltonian}_layers{args.layers}"
            + (f"_{args.rzz_per_cu}rzz" if args.rzz_per_cu != 1 else "")
            + ("_custom-device" if args.device else "")
            + ("_reopt" if args.reoptimize else ""))
    with open(os.path.join(args.out_dir, name + ".json"), "w") as f:
        json.dump(out, f, indent=1)
    plot(out, os.path.join(args.out_dir, name + ".png"))
    if any("post" in p for c in curves for p in c["points"]):
        plot(out, os.path.join(args.out_dir, name + "_postselected.png"), post=True)

def _duration(seconds):
    """Short readable duration: 42 s, 3.5 min, 2.1 h."""
    if seconds is None:
        return "?"
    if seconds < 60:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"

def plot(data, path, post=False):
    """
    Energy error vs two-qubit gate error, with shot-noise error bars. post=True:
    the post-selected energies, with the raw ones behind them.
    """
    from qcmps_sweeps import INK, SERIES, _style

    fig, ax = plt.subplots(figsize=(8.5, 5.2), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    nonzero = sorted({p["p2"] for c in data["curves"] for p in c["points"] if p["p2"] > 0})
    x_zero = nonzero[0] / 3
    styles = {"LU": "--", "AU": "-"}
    dims = sorted({c["bond_dim"] for c in data["curves"]})
    for c in data["curves"]:
        x = [p["p2"] or x_zero for p in c["points"]]
        y = [abs(p["error"]) for p in c["points"]]
        color = SERIES[dims.index(c["bond_dim"]) % len(SERIES)]
        if post:
            ax.plot(x, y, linewidth=1, linestyle=styles[c["entangler"]], color=color, alpha=0.3)
            y = [abs(p["post"]["error"]) for p in c["points"]]
        ax.errorbar(x, y, yerr=[(p["post"] if post else p)["stderr"] for p in c["points"]],
                    capsize=2, marker="o", markersize=5, linewidth=1.8,
                    linestyle=styles[c["entangler"]], color=color,
                    label=f"{c['entangler']}, D = {c['bond_dim']} "
                          f"({c['points'][0]['gates']['rzz']} rzz gates)")
        again = [p for p in c["points"] if "reoptimized" in p and not post]
        if again:
            ax.errorbar([p["p2"] for p in again], [abs(p["reoptimized"]["error"]) for p in again],
                        yerr=[p["reoptimized"]["stderr"] for p in again], capsize=2, marker="s",
                        markersize=5, linewidth=1.2, linestyle=":",
                        color=color,
                        label=f"{c['entangler']}, D = {c['bond_dim']}, re-optimized under noise")
    if data["hartree_fock_error"] is not None:
        ax.axhline(data["hartree_fock_error"], color=INK, linewidth=1, linestyle=":",
                   label="Hartree-Fock (no quantum circuit)")
    if data.get("product_state_error") is not None:
        ax.axhline(data["product_state_error"], color=INK, linewidth=1, linestyle=":",
                   label="best product state (no entanglement)")
    ax.set_xscale("log")
    _style(ax, "two-qubit gate error p2 (other errors scaled with it)",
           f"|energy error| ({'Ha' if data['hamiltonian'] in MOLECULES else 'J'})",
            f"{data['hamiltonian']}: QCMPS on a generic trapped-ion device "
           f"({data['shots']} shots per group, total {_duration(data.get('seconds'))})"
           + ("\npost-selected on the electron number (faint: without post-selection)"
              if post else ""))
    ax.set_xticks([x_zero, *nonzero], ["0", *[f"{p:g}" for p in nonzero]])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(f"plot saved to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hamiltonian", default="h2_631g")
    parser.add_argument("--entanglers", nargs="+", default=["LU", "AU"])
    parser.add_argument("--bond-dims", nargs="+", type=int, default=[2, 4, 8])
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--scales", nargs="+", type=float, default=SCALES)
    parser.add_argument("--shots", type=int, default=SHOTS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--rzz-per-cu", type=int, choices=[1, 2], default=1,
                        help="1: arbitrary-angle rzz; 2: the conservative two-CNOT version")
    parser.add_argument("--device", nargs="+", default=[], metavar="NAME=VALUE",
                        help=f"change values of the device model, from {sorted(ION_TRAP)}")
    parser.add_argument("--reoptimize", action="store_true",
                        help="also improve the parameters under noise (much slower)")
    parser.add_argument("--optimizer", default="COBYLA", help="gradient-free, for --reoptimize")
    parser.add_argument("--maxiter", type=int, default=1000)
    parser.add_argument("--opt-shots", type=int, default=OPT_SHOTS)
    parser.add_argument("--eval-repeats", type=int, default=EVAL_REPEATS)
    parser.add_argument("--smoke", action="store_true", help="tiny run, to check that it works")
    args = parser.parse_args()
    args.device = {k: float(v) for k, v in (item.split("=") for item in args.device)}
    unknown = set(args.device) - set(ION_TRAP)
    if unknown:
        parser.error(f"unknown --device values {sorted(unknown)}, use {sorted(ION_TRAP)}")
    if args.smoke:
        args.hamiltonian, args.bond_dims, args.layers = "h2o_631g", [2], 1
        args.entanglers, args.scales, args.shots = ["LU"], [0, 1], 256
        args.out_dir = "noise_smoke"
    run(args)


if __name__ == "__main__":
    main()
