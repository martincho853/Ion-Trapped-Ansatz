"""
Noise resilience of the QCMPS circuit on a generic superconducting device of the
IQM Star type (like VLQ at IT4I: transmon qubits around one computational resonator).

Same experiment as qcmps_noise.py (trapped ions): only the real sequential circuit
(1 + n_aux qubits, measure + reset of q0 after every block), the saved parameters of a
qcmps_sweeps.py run evaluated under noise for several noise strengths and, with
--reoptimize, improved under that noise. For molecules every result also has the
post-selected energy (see electron_check). The device-independent helpers are imported
from qcmps_noise.py; only the device model and the native-gate translation differ.

Device model (SUPERCONDUCTING): native gates ry (a prx), rz (virtual, noiseless), cz.
  - Star topology: a CZ between two qubits is MOVE(q2, r) CZ(q1, r) MOVE(q2, r) through
    the resonator, modelled as one effective qubit-qubit cz with fidelity
    f_cz * f_move**2 and duration t_cz + 2 t_move. Connectivity is then all-to-all.
  - No arbitrary-angle two-qubit gate: a controlled-U takes its two CNOTs, each
    H CZ H, so 2 cz (and 4 MOVEs) per controlled-U.
  - Every gate: thermal relaxation (T1, T2) of its qubits during its duration, plus a
    depolarizing part so that the average gate fidelity is f_1q / f_cz * f_move**2
    (the depolarizing part is only what relaxation does not explain already).
  - Waiting qubits relax (T1, T2) during every cz (two-qubit gates run one at a time,
    there is one resonator) and during every measurement + reset of q0, which takes
    microseconds, compared with tens of ns for a gate: usually the largest error here.
  - Readout: asymmetric, p_meas_01 = P(read 1 | 0), p_meas_10 = P(read 0 | 1).
  - Reset (initial and mid-circuit): left in |1> with probability p_reset.
`scale` multiplies all infidelities and error probabilities and divides T1 and T2.
The defaults are TYPICAL VALUES for current transmon devices of this kind, not the
calibration of VLQ or of any machine; durations are assumptions too. Change them with
--device NAME=VALUE. Not included: leakage, crosstalk, measurement-induced dephasing of
the spectators, the resonator's own decoherence (folded into f_move), qubit-to-qubit
variation, coherent errors.

  python qcmps_noise_vlq.py --hamiltonian h2_631g --bond-dims 2 4 8 --layers 2
  python qcmps_noise_vlq.py --hamiltonian h2_631g --device t1=80e-6 t2=60e-6 f_cz=0.995
  python qcmps_noise_vlq.py --hamiltonian h2_631g --bond-dims 2 --reoptimize --maxiter 1000
  python qcmps_noise_vlq.py --smoke
"""

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import IGate
from qiskit.synthesis import OneQubitEulerDecomposer
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (NoiseModel, ReadoutError, depolarizing_error, pauli_error,
                              thermal_relaxation_error)

from hamiltonians_to_test import MOLECULES
from qcmps_core import _pauli_chars, build_sequential_circuit, get_model
from qcmps_noise import (EVAL_REPEATS, OPT_SHOTS, RESULTS_DIR, SCALES, SHOTS, _duration,
                         _sign_of_flips, electron_check, hartree_fock_energy,
                         orbital_sign_flips, reoptimize)

SUPERCONDUCTING = {
    "t1": 40e-6, "t2": 12e-6,              # s, energy relaxation and (echo) dephasing
    "f_1q": 0.9995,                         # average gate fidelity of a prx
    "f_cz": 0.995,                          # CZ qubit-resonator
    "f_move": 0.995,                       # MOVE qubit <-> resonator
    "p_meas_01": 0.02, "p_meas_10": 0.04,  # P(read 1 | 0), P(read 0 | 1)
    "p_reset": 0.01,                       # left in |1> after a reset
    "t_1q": 40e-9, "t_cz": 80e-9, "t_move": 60e-9,
    "t_meas": 1.5e-6, "t_reset": 1.0e-6,   # s, assumed
}
NATIVE_GATES = ["ry", "rz", "cz"]
OUT_DIR = "simulation_results/4_noise_superconducting"


def effective_cz_fidelity(device: dict | None = None) -> float:
    """Average gate fidelity of a qubit-qubit cz through the resonator (CZ + 2 MOVE)."""
    d = {**SUPERCONDUCTING, **(device or {})}
    return d["f_cz"] * d["f_move"] ** 2


def relaxation_process_fidelity(duration: float, t1: float, t2: float) -> float:
    """Process fidelity of thermal relaxation of one qubit for `duration` seconds."""
    if duration == 0:
        return 1.0
    e1, e2 = np.exp(-duration / t1), np.exp(-duration / t2)
    return float((1 + e1 + 2 * e2) / 4)


def gate_error(fidelity: float, n_qubits: int, duration: float, t1: float, t2: float):
    """
    Error of a gate with average gate fidelity `fidelity` on n_qubits that takes
    `duration`: thermal relaxation of every qubit, then the depolarizing part that
    brings the total down to `fidelity`. With E = relaxation, the channel
    (1 - lam) E + lam I / d has process fidelity (1 - lam) F_E + lam / d^2.
    """
    d = 2 ** n_qubits
    relax = thermal_relaxation_error(t1, t2, duration)
    f_relax = relaxation_process_fidelity(duration, t1, t2)
    for _ in range(n_qubits - 1):
        relax = relax.expand(thermal_relaxation_error(t1, t2, duration))
        f_relax *= relaxation_process_fidelity(duration, t1, t2)
    f_target = ((d + 1) * fidelity - 1) / d        # average -> process fidelity
    lam = (f_relax - f_target) / (f_relax - 1 / d ** 2)
    if lam <= 0:                                   # relaxation alone is already worse
        return relax
    return depolarizing_error(min(lam, d ** 2 / (d ** 2 - 1)), n_qubits).compose(relax)


def superconducting_noise(scale: float = 1.0, device: dict | None = None) -> NoiseModel:
    """Aer noise model of the device; `scale` multiplies error rates and infidelities."""
    d = {**SUPERCONDUCTING, **(device or {})}
    model = NoiseModel(basis_gates=NATIVE_GATES)
    if scale == 0:
        return model
    t1 = d["t1"] / scale
    t2 = min(d["t2"] / scale, 2 * t1)              # physical bound T2 <= 2 T1
    f_1q = 1 - scale * (1 - d["f_1q"])
    f_2q = 1 - scale * (1 - effective_cz_fidelity(d))
    t_2q = d["t_cz"] + 2 * d["t_move"]

    model.add_all_qubit_quantum_error(gate_error(f_1q, 1, d["t_1q"], t1, t2), ["ry"])
    model.add_all_qubit_quantum_error(gate_error(f_2q, 2, t_2q, t1, t2), ["cz"])
    p01, p10 = min(1.0, scale * d["p_meas_01"]), min(1.0, scale * d["p_meas_10"])
    model.add_all_qubit_readout_error(ReadoutError([[1 - p01, p01], [p10, 1 - p10]]))
    p = min(1.0, scale * d["p_reset"])
    model.add_all_qubit_quantum_error(pauli_error([("X", p), ("I", 1 - p)]), ["reset"])
    for label, t in (("idle_2q", t_2q), ("idle_meas", d["t_meas"] + d["t_reset"])):
        model.add_all_qubit_quantum_error(thermal_relaxation_error(t1, t2, t), [label])
    return model


def to_native(qc: QuantumCircuit) -> QuantumCircuit:
    """
    The sequential circuit in native gates, ready for superconducting_noise: initial
    resets (for p_reset), consecutive single-qubit gates merged into rz ry rz, every
    CNOT as H CZ H (a controlled-U takes the two CNOTs of its usual decomposition),
    and idle markers on the qubits that wait.
    """
    euler = OneQubitEulerDecomposer("ZYZ")
    native = QuantumCircuit(*qc.qregs, *qc.cregs)
    native.reset(native.qubits)
    pending = {q: np.eye(2, dtype=complex) for q in native.qubits}
    hadamard = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)

    def flush(q):
        th, ph, la = euler.angles(pending[q])
        if abs(th) > 1e-12:
            native.rz(la, q)
            native.ry(th, q)
            native.rz(ph, q)
        elif abs(la + ph) > 1e-12:
            native.rz(la + ph, q)
        pending[q] = np.eye(2, dtype=complex)

    def idle(label, busy):
        for q in native.qubits:
            if q not in busy:
                native.append(IGate(label=label), [q])

    def cz(a, b):
        flush(a)
        flush(b)
        native.cz(a, b)
        idle("idle_2q", (a, b))

    def cx(control, target):               # CNOT = (I x H) CZ (I x H)
        pending[target] = hadamard @ pending[target]
        cz(control, target)
        pending[target] = hadamard.copy()

    def two_qubit(op, qubits):
        if op.name == "cx":
            cx(*qubits)
        elif op.name == "cz":
            cz(*qubits)
        else:                              # e.g. cu: use its definition (cx + 1q gates)
            definition = op.definition
            local = dict(zip(definition.qubits, qubits))
            for sub in definition.data:
                sub_qubits = [local[q] for q in sub.qubits]
                if len(sub_qubits) == 1:
                    q = sub_qubits[0]
                    pending[q] = sub.operation.to_matrix() @ pending[q]
                elif sub.operation.name in ("cx", "cz"):
                    two_qubit(sub.operation, sub_qubits)
                else:
                    raise ValueError(f"cannot translate {sub.operation.name} in {op.name}")

    for inst in qc.data:
        name, qubits = inst.operation.name, inst.qubits
        if name == "measure":
            flush(qubits[0])
            native.append(inst)
            idle("idle_meas", qubits)
        elif name == "reset":
            pending[qubits[0]] = np.eye(2, dtype=complex)
            native.append(inst)
        elif name == "barrier":
            continue
        elif len(qubits) == 2:
            two_qubit(inst.operation, list(qubits))
        elif len(qubits) == 1:
            pending[qubits[0]] = inst.operation.to_matrix() @ pending[qubits[0]]
        else:
            raise ValueError(f"cannot translate {name} on {len(qubits)} qubits")
    for q in native.qubits:
        flush(q)
    return native


def gate_counts(native: QuantumCircuit) -> dict:
    ops = native.count_ops()
    return {"cz": ops.get("cz", 0), "move": 2 * ops.get("cz", 0), "ry": ops.get("ry", 0),
            "measure": ops.get("measure", 0), "reset": ops.get("reset", 0)}


def make_noisy_energy_fn(name, n_orb, n_aux, n_layers, entangler, scale=1.0, shots=SHOTS,
                         seed=None, device=None, flips=()):
    """
    Returns evaluate(x): <H> of the circuit with parameters x under noise, from
    `shots` runs per qubit-wise commuting group, with new shots at every call. Same
    output as in qcmps_noise.py: "energy" (physical H), "energy_with_penalty",
    "stderr" and, for molecules, "post" (post-selected on the electron number).
    """
    model = get_model(name, n_orb, 0)
    H, n_electrons = model["H_small"], model["n_electrons"]
    H_phys = get_model(name, n_orb, 0, particle_penalty=0)["H_small"]
    phys = dict(zip(H_phys.paulis.to_labels(), H_phys.coeffs))
    sim = AerSimulator(noise_model=superconducting_noise(scale, device))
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
        circuits = [to_native(build_sequential_circuit(n_orb, n_aux, n_layers, x, entangler, bases))
                    for bases, _ in groups]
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
                 seed=None, device=None, flips=()):
    """One evaluation of make_noisy_energy_fn."""
    return make_noisy_energy_fn(name, n_orb, n_aux, n_layers, entangler, scale, shots,
                                seed, device, flips)(x)


def run(args):
    """Evaluate (and optionally re-optimize) every (entangler, D) at every noise strength."""
    os.makedirs(args.out_dir, exist_ok=True)
    t_run = time.perf_counter()
    device = {**SUPERCONDUCTING, **args.device}
    p2_unit = 1 - effective_cz_fidelity(device)
    curves = []
    reference = None
    grid = None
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
                        shots, seed, args.device, flips)

                final = energy_fn(args.shots, args.seed)
                t0 = time.perf_counter()
                e = final(r["params"])
                e["seconds"] = time.perf_counter() - t0
                e.update(scale=scale, p2=scale * p2_unit, error=e["energy"] - reference)
                points.append(e)
                print(f"{entangler} D={D} scale={scale:g}: error {e['error']:+.3e} "
                      f"+- {e['stderr']:.1e}, {e['gates']['cz']} cz, "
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
    hf = hartree_fock_energy(args.hamiltonian, n_orb)
    out = {"hamiltonian": args.hamiltonian, "exact_energy": reference, "shots": args.shots,
           "seconds": time.perf_counter() - t_run, "device": device,
           "effective_cz_fidelity": effective_cz_fidelity(device),
           "hartree_fock_error": None if hf is None else hf - reference,
           "product_state_error": None if grid[0].get("product_energy") is None
           else grid[0]["product_energy"] - reference, "curves": curves}
    name = (f"noise_sc_{args.hamiltonian}_layers{args.layers}"
            + ("_custom-device" if args.device else "")
            + ("_reopt" if args.reoptimize else ""))
    with open(os.path.join(args.out_dir, name + ".json"), "w") as f:
        json.dump(out, f, indent=1)
    plot(out, os.path.join(args.out_dir, name + ".png"))
    if any("post" in p for c in curves for p in c["points"]):
        plot(out, os.path.join(args.out_dir, name + "_postselected.png"), post=True)


def plot(data, path, post=False):
    """
    Energy error vs effective two-qubit gate error, with shot-noise error bars.
    post=True: the post-selected energies, with the raw ones behind them.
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
                          f"({c['points'][0]['gates']['cz']} cz gates)")
        again = [p for p in c["points"] if "reoptimized" in p and not post]
        if again:
            ax.errorbar([p["p2"] for p in again], [abs(p["reoptimized"]["error"]) for p in again],
                        yerr=[p["reoptimized"]["stderr"] for p in again], capsize=2, marker="s",
                        markersize=5, linewidth=1.2, linestyle=":", color=color,
                        label=f"{c['entangler']}, D = {c['bond_dim']}, re-optimized under noise")
    if data["hartree_fock_error"] is not None:
        ax.axhline(data["hartree_fock_error"], color=INK, linewidth=1, linestyle=":",
                   label="Hartree-Fock (no quantum circuit)")
    if data.get("product_state_error") is not None:
        ax.axhline(data["product_state_error"], color=INK, linewidth=1, linestyle=":",
                   label="best product state (no entanglement)")
    ax.set_xscale("log")
    _style(ax, "effective two-qubit gate error 1 - F(CZ + 2 MOVE) (other errors scaled with it)",
           f"|energy error| ({'Ha' if data['hamiltonian'] in MOLECULES else 'J'})",
           f"{data['hamiltonian']}: QCMPS on a generic superconducting device (IQM Star type) "
           f"({data['shots']} shots per group, total {_duration(data.get('seconds'))})"
           + ("\npost-selected on the electron number (faint: without post-selection)"
              if post else ""))
    ax.set_xticks([x_zero, *nonzero], ["0", *[f"{p:.2g}" for p in nonzero]])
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
    parser.add_argument("--device", nargs="+", default=[], metavar="NAME=VALUE",
                        help=f"change values of the device model, from {sorted(SUPERCONDUCTING)}")
    parser.add_argument("--reoptimize", action="store_true",
                        help="also improve the parameters under noise (much slower)")
    parser.add_argument("--optimizer", default="COBYLA", help="gradient-free, for --reoptimize")
    parser.add_argument("--maxiter", type=int, default=1000)
    parser.add_argument("--opt-shots", type=int, default=OPT_SHOTS)
    parser.add_argument("--eval-repeats", type=int, default=EVAL_REPEATS)
    parser.add_argument("--smoke", action="store_true", help="tiny run, to check that it works")
    args = parser.parse_args()
    args.device = {k: float(v) for k, v in (item.split("=") for item in args.device)}
    unknown = set(args.device) - set(SUPERCONDUCTING)
    if unknown:
        parser.error(f"unknown --device values {sorted(unknown)}, use {sorted(SUPERCONDUCTING)}")
    if args.smoke:
        args.hamiltonian, args.bond_dims, args.layers = "h2o_631g", [2], 1
        args.entanglers, args.scales, args.shots = ["LU"], [0, 1], 256
        args.out_dir = "noise_sc_smoke"
    run(args)


if __name__ == "__main__":
    main()