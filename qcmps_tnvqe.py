"""
TN-VQE with the QCMPS ansatz: joint optimization of a classical unitary tensor
network and the quantum circuit (Ferreira Cores, Kristjuhan, Jones,
arXiv:2402.12105 -- the method behind MQS Cebule's TN_QC_OPT task, see
8_TN_VQE_task_Cebule.ipynb).

Cost function
-------------
    E(x_qc, x_tn) = <0| U_qc(x_qc)^dag  [U_tn(x_tn)^dag H U_tn(x_tn)]  U_qc(x_qc) |0>

U_qc is the QCMPS circuit of qcmps_core (the part that runs on hardware).
U_tn is never run on hardware: it transforms the Hamiltonian classically,
H' = U_tn^dag H U_tn (same spectrum), and H' is what the circuit measures.

Exact mode (this module)
------------------------
<psi| U_tn^dag H U_tn |psi> is just the energy of U_tn U_qc |0>, so for
statevector simulation the TN is appended as extra gates on the orbital
qubits after the QCMPS blocks, and qcmps_core.make_energy_and_grad_fn gives
the exact joint gradient (adjoint method) for both parameter sets at once.
transformed_hamiltonian() builds H' explicitly; it is used by the checks and
is what a sampled / hardware version would measure.

The tensor network
------------------
A brickwall of two-qubit unitaries on the orbital qubits: one TN layer = the
gates on bonds (0,1), (2,3), ... then on (1,2), (3,4), ..., i.e. n_orb - 1
gates per layer. One gate on (a, b):
  three_param=True  : U(3 params) on a, U(3 params) on b, then CU(3 params) a->b   (9 params)
  three_param=False : Rz on a, Rz on b, then CU(3 params) a->b                     (5 params)
(the analogue of Cebule's `three_para_tn`). The gate must entangle: a TN of
single-qubit unitaries only is a product of local unitaries, which the last
U layer of each QCMPS block already provides, so it would add nothing.
All angles 0 = identity, so with x_tn = 0 the TN-VQE energy is exactly the
QCMPS energy; starting from an optimized QCMPS (init="qcmps") the TN can
only lower it.

Why it helps the QCMPS: U_tn is an MPO, so U_tn |MPS of bond D> can have a
bond dimension larger than D = 2**n_aux without more aux qubits, and the
extra depth is classical (noiseless).

Conventions as in qcmps_core.build_ansatz: aux qubits 0..n_aux-1, orbital k
= qubit n_aux + k; H_small acts on the orbitals with orbital i = qubit i.
"""

import json

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Operator, SparsePauliOp

from qcmps_core import (
    _build,
    build_ansatz,
    get_model,
    ground_energy,
    make_energy_and_grad_fn,
    number_operator,
    optimize,
    run_experiment,
)


# ----------------------------------------------------------------------------
# Tensor network
# ----------------------------------------------------------------------------
def tn_pairs(n_orb: int, n_layers_tn: int):
    """(a, b) orbital pairs of the brickwall, in the order they are applied."""
    layer = ([(i, i + 1) for i in range(0, n_orb - 1, 2)]
             + [(i, i + 1) for i in range(1, n_orb - 1, 2)])
    return layer * n_layers_tn


def params_per_tn_gate(three_param: bool = True) -> int:
    return 9 if three_param else 5


def n_tn_params(n_orb: int, n_layers_tn: int, three_param: bool = True) -> int:
    return len(tn_pairs(n_orb, n_layers_tn)) * params_per_tn_gate(three_param)


def apply_tn(qc: QuantumCircuit, qubits, params, n_layers_tn: int,
             three_param: bool = True):
    """Append the TN on `qubits` (qubits[i] = orbital i), consuming `params` in order."""
    p = iter(params)
    for a, b in tn_pairs(len(qubits), n_layers_tn):
        for q in (qubits[a], qubits[b]):
            if three_param:
                qc.u(next(p), next(p), next(p), q)
            else:
                qc.rz(next(p), q)
        qc.cu(next(p), next(p), next(p), 0.0, qubits[a], qubits[b])
    leftover = sum(1 for _ in p)
    assert leftover == 0, f"{leftover} unused TN parameters"


def build_tn_circuit(n_orb: int, n_layers_tn: int, x_tn, three_param: bool = True):
    """The TN alone as a circuit on n_orb qubits (orbital i = qubit i)."""
    qc = QuantumCircuit(n_orb)
    apply_tn(qc, list(qc.qubits), x_tn, n_layers_tn, three_param)
    return qc


def build_tnvqe_ansatz(n_orb: int, n_aux: int, n_layers: int, n_layers_tn: int,
                       entangler: str = "LU", three_param: bool = True):
    """
    QCMPS circuit (build_ansatz) followed by the TN on the orbital register.
    Returns (qc, theta, phi): theta = QCMPS parameters, phi = TN parameters.
    The joint parameter vector is x = [x_qc, x_tn] (list(theta) + list(phi)).
    """
    qc, theta = build_ansatz(n_orb, n_aux, n_layers, entangler)
    phi = ParameterVector("p", n_tn_params(n_orb, n_layers_tn, three_param))
    orb = qc.qubits[n_aux:]
    apply_tn(qc, orb, phi, n_layers_tn, three_param)
    return qc, theta, phi


def transformed_hamiltonian(H_small: SparsePauliOp, x_tn, n_layers_tn: int,
                            three_param: bool = True, atol: float = 1e-12) -> SparsePauliOp:
    """
    H' = U_tn^dag H U_tn as a SparsePauliOp on the orbital qubits (dense, so
    for small n_orb only). The QCMPS circuit measuring H' gives the same
    energy as the circuit with the TN appended, measuring H.
    """
    n = H_small.num_qubits
    U = Operator(build_tn_circuit(n, n_layers_tn, x_tn, three_param)).data
    H = H_small.to_matrix()
    return SparsePauliOp.from_operator(U.conj().T @ H @ U).simplify(atol=atol)


# ----------------------------------------------------------------------------
# Cebule input
# ----------------------------------------------------------------------------
def parse_cebule_input(text: str):
    """
    The JSON input of a Cebule TN_QC_OPT task -> (H, config). H is a
    SparsePauliOp with operator "X2" = X on qubit 2, "Z0 Z1" = Z on 0 and 1.
    config maps Cebule's keys to this module's arguments:
      n_layers_circuit -> n_layers, n_layers_network -> n_layers_tn,
      three_para_tn -> three_param, n_iterations -> maxiter.
    """
    data = json.loads(text)
    terms = []
    for op, c in zip(data["H_operators"], data["H_coeff_values"]):
        paulis, qubits = "", []
        for factor in op.split():
            paulis += factor[0]
            qubits.append(int(factor[1:]))
        terms.append((paulis, qubits, c))
    n = 1 + max(q for _, qs, _ in terms for q in qs)
    H = SparsePauliOp.from_sparse_list(terms, num_qubits=n).simplify()
    config = {"n_layers": data.get("n_layers_circuit", 1),
              "n_layers_tn": data.get("n_layers_network", 1),
              "three_param": bool(data.get("three_para_tn", True)),
              "maxiter": data.get("n_iterations", 2000)}
    return H, config


# Input of the notebook 8_TN_VQE_task_Cebule.ipynb (3-site Ising)
CEBULE_ISING_3 = """
{
"H_coeff_values" : [-0.5, -0.5, 0.25, -0.5, 0.25],
"H_operators" : ["X2", "X1", "Z1 Z2", "X0", "Z0 Z1"],
"n_iterations" : 100,
"n_layers_network" : 3,
"n_layers_circuit" : 3,
"three_para_tn" : true,
"theta_init" : null,
"phi_init" : null,
"conv_tol" : 1e-6,
"opt_method" : null,
"qml_device" : "default.qubit"
}
"""


# ----------------------------------------------------------------------------
# Single experiment
# ----------------------------------------------------------------------------
def _mps_floor(H_small, bond_dim):
    """Best-MPS energy at this D (DMRG, needs quimb); None if quimb is missing."""
    try:
        from qcmps_core import best_mps_energy_for
        return best_mps_energy_for(H_small, bond_dim)
    except ImportError:
        return None


def run_tnvqe_experiment(n_orb: int, n_aux: int, n_layers: int, n_layers_tn: int,
                         three_param: bool = True, entangler: str = "LU",
                         hamiltonian: str = "tfim", model_params: dict | None = None,
                         H_small: SparsePauliOp | None = None,
                         particle_penalty: float | None = None,
                         seed: int = 0, n_seeds: int = 1, maxiter: int = 2000,
                         optimizer: str = "L_BFGS_B", optimizer_options: dict | None = None,
                         init: str = "qcmps", init_params_qc=None, init_params_tn=None,
                         init_noise: float = 0.01, mps_floor: bool = False,
                         verbose: bool = True) -> dict:
    """
    TN-VQE with the QCMPS circuit, exact energies and exact joint gradient.

    Hamiltonian: a model name as in qcmps_core.run_experiment (hamiltonian,
    model_params, particle_penalty), or any SparsePauliOp on the orbitals via
    H_small (e.g. from parse_cebule_input); then n_orb = H_small.num_qubits.

    init: where the joint optimization starts
      "qcmps" : optimize the plain QCMPS first (qcmps_core.run_experiment,
                same seeds), then add the TN at the identity (x_tn = 0) plus a
                kick of size init_noise. The TN-VQE energy is then <= the
                QCMPS energy, which is also reported ("qcmps_energy").
      "dmrg"  : QCMPS angles fitted to the best MPS (qcmps_init, needs
                quimb), TN at the identity + kick.
      "random": every angle random (scale 0.5), as in the paper.
    init_params_qc / init_params_tn override the starting point of either part.

    mps_floor=True also reports the best-MPS energy at D = 2**n_aux (needs
    quimb): the floor of the plain QCMPS, which the TN-VQE can go below.
    """
    n_el, use_sector, model = None, False, None
    if H_small is None:
        model = get_model(hamiltonian, n_orb, n_aux, model_params, particle_penalty)
        H_small, n_el = model["H_small"], model["n_electrons"]
        use_sector = n_el is not None and model["penalty"] > 0
    else:
        hamiltonian = "custom"
        n_orb = H_small.num_qubits
    exact = ground_energy(H_small, n_el if use_sector else None)

    qc, theta, phi = build_tnvqe_ansatz(n_orb, n_aux, n_layers, n_layers_tn,
                                        entangler, three_param)
    params = list(theta) + list(phi)
    n_qc, n_tn = len(theta), len(phi)
    f = make_energy_and_grad_fn(qc, params, H_small, n_spectator=n_aux)
    options = optimizer_options if optimizer_options is not None else {"maxiter": maxiter}

    qcmps = None
    if init == "qcmps" and init_params_qc is None:
        if model is not None:
            qcmps = run_experiment(n_orb, n_aux, n_layers, entangler, seed=seed,
                                   n_seeds=n_seeds, maxiter=maxiter, hamiltonian=hamiltonian,
                                   model_params=model_params, particle_penalty=particle_penalty,
                                   optimizer=optimizer, optimizer_options=optimizer_options,
                                   verbose=False)
        else:
            qcmps = _plain_qcmps(H_small, n_aux, n_layers, entangler, seed, n_seeds,
                                 optimizer, options)
        init_params_qc = qcmps["params"]
    elif init == "dmrg" and init_params_qc is None:
        from qcmps_init import dmrg_initial_params
        init_params_qc, _ = dmrg_initial_params(H_small, n_orb, n_aux, n_layers, entangler)
    elif init not in ("qcmps", "dmrg", "random"):
        raise ValueError(f"init must be 'qcmps', 'dmrg' or 'random' (got {init!r})")

    runs = []
    for s in range(seed, seed + n_seeds):
        rng = np.random.default_rng(s)
        x_qc = (rng.normal(scale=0.5, size=n_qc) if init_params_qc is None
                else np.asarray(init_params_qc, float) + rng.normal(scale=init_noise, size=n_qc))
        if init_params_tn is not None:
            x_tn = np.asarray(init_params_tn, float)
        elif init == "random":
            x_tn = rng.normal(scale=0.5, size=n_tn)
        else:
            x_tn = rng.normal(scale=init_noise, size=n_tn)      # identity + kick
        x0 = np.concatenate([x_qc, x_tn])
        out = optimize(x0, f.energy, f, optimizer, options)
        runs.append((s, out, f.energy(out["x"]), f.energy(x0)))
    best_seed, out, e_final, e_initial = min(runs, key=lambda r: r[2])
    x = out["x"]

    extra = {}
    if n_el is not None:
        H_plain = _build(hamiltonian, n_orb, n_orb, 0, model["params"])
        extra["energy_without_penalty"] = make_energy_and_grad_fn(
            qc, params, H_plain, n_spectator=n_aux).energy(x)
        extra["n_electrons_vqe"] = make_energy_and_grad_fn(
            qc, params, number_operator(n_orb, n_orb), n_spectator=n_aux).energy(x)

    floor = _mps_floor(H_small, 2 ** n_aux) if mps_floor else None
    result = {
        "hamiltonian": hamiltonian,
        "model_params": model["params"] if model else None,
        "n_orb": n_orb, "n_aux": n_aux, "n_layers": n_layers,
        "n_layers_tn": n_layers_tn, "three_param": three_param, "entangler": entangler,
        "optimizer": optimizer, "optimizer_options": options,
        "bond_dim": 2 ** n_aux, "n_qubits": qc.num_qubits, "n_qubits_hardware": 1 + n_aux,
        "n_params_qc": n_qc, "n_params_tn": n_tn,
        "init": init,
        "initial_energy": e_initial,
        "qcmps_energy": qcmps["vqe_energy"] if qcmps else None,
        "mps_floor": floor,
        "vqe_energy": e_final,
        "exact_energy": exact,
        "error": e_final - exact,
        "n_electrons": n_el,
        "converged": out["converged"], "n_iter": out["n_iter"],
        "n_evaluations": len(out["history"]), "message": out["message"],
        "seed": best_seed, "seed_errors": [e - exact for _, _, e, _ in runs],
        "history": out["history"],
        "params_qc": x[:n_qc], "params_tn": x[n_qc:],
        **extra,
    }

    if verbose:
        print(f"TN-VQE {hamiltonian}  {entangler}  N_orb={n_orb} N_aux={n_aux} "
              f"(D={2 ** n_aux}) QC layers={n_layers}  TN layers={n_layers_tn} "
              f"({'3' if three_param else '1'}-param)  params={n_qc}+{n_tn}  init {init}")
        print(f"  initial energy: {e_initial:.8f}")
        if qcmps:
            print(f"  QCMPS alone:    {qcmps['vqe_energy']:.8f}   "
                  f"(error {qcmps['vqe_energy'] - exact:.2e})")
        if floor is not None:
            print(f"  best MPS (D={2 ** n_aux}): {floor:.8f}   (error {floor - exact:.2e})")
        print(f"  TN-VQE energy:  {e_final:.8f}")
        print(f"  exact energy:   {exact:.8f}")
        print(f"  error:          {result['error']:.2e}")
        print(f"  converged:      {out['converged']} after {out['n_iter']} iterations, "
              f"{len(out['history'])} evaluations")
    return result


def _plain_qcmps(H_small, n_aux, n_layers, entangler, seed, n_seeds, optimizer, options):
    """QCMPS-only VQE for a custom Hamiltonian (run_experiment needs a model name)."""
    n_orb = H_small.num_qubits
    qc, theta = build_ansatz(n_orb, n_aux, n_layers, entangler)
    f = make_energy_and_grad_fn(qc, theta, H_small, n_spectator=n_aux)
    best = None
    for s in range(seed, seed + n_seeds):
        x0 = np.random.default_rng(s).normal(scale=0.5, size=len(theta))
        out = optimize(x0, f.energy, f, optimizer, options)
        e = f.energy(out["x"])
        if best is None or e < best["vqe_energy"]:
            best = {"vqe_energy": e, "params": out["x"]}
    return best


# ----------------------------------------------------------------------------
# Sweep: error vs TN layers for several bond dimensions (run_tnvqe_ucloud.sh)
# ----------------------------------------------------------------------------
OUT_DIR = "simulation_results/6_tnvqe"


def _to_json(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"cannot save {type(obj)}")


def _save(data, path):
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, default=_to_json)
    os.replace(tmp, path)


def sweep(hamiltonian: str, n_orb: int, bond_dims, n_layers: int, tn_layers,
          three_param: bool = True, entangler: str = "LU", init: str = "qcmps",
          n_seeds: int = 2, maxiter: int = 3000, seed: int = 0,
          floors: bool = True, path: str | None = None) -> dict:
    """
    For each D = 2**n_aux in bond_dims: optimize the plain QCMPS (init "qcmps":
    best of n_seeds random starts; "dmrg": fitted to the best MPS), then add TN
    layers one at a time. Every TN depth starts from the previous depth's
    optimum with the new layer at the identity, so the energy can only go
    down with depth. Saved after every run to `path` (+ ".partial"), so a
    stopped sweep resumes where it was.
    floors: also the best-MPS energies at D and 2D (DMRG, needs quimb), i.e.
    the QCMPS floor and what a QCMPS with one more aux qubit could reach.
    """
    import os
    import time

    partial = path + ".partial" if path else None
    data = {"hamiltonian": hamiltonian, "n_orb": n_orb, "n_layers": n_layers,
            "entangler": entangler, "three_param": three_param, "init": init,
            "n_seeds": n_seeds, "maxiter": maxiter, "bond_dims": list(bond_dims),
            "tn_layers": sorted(tn_layers), "runs": [], "mps_floor": {}}
    if partial and os.path.exists(partial):
        with open(partial) as f:
            data = json.load(f)
        print(f"resuming {partial}: {len(data['runs'])} runs done")
    done = {(r["bond_dim"], r["n_layers_tn"]) for r in data["runs"]}
    model = get_model(hamiltonian, n_orb, 1)
    H_small = model["H_small"]

    for D in bond_dims:
        n_aux = int(np.log2(D))
        if floors:
            for d in (D, 2 * D):
                if str(d) not in data["mps_floor"]:
                    e = _mps_floor(H_small, d)
                    if e is not None:
                        data["mps_floor"][str(d)] = e
        prev = None
        for L in sorted(tn_layers):
            old = next((r for r in data["runs"]
                        if r["bond_dim"] == D and r["n_layers_tn"] == L), None)
            if (D, L) in done:
                prev = old
                continue
            t0 = time.time()
            if prev is None:                                     # first depth of this D
                if L == 0 or init in ("qcmps", "dmrg"):
                    base = run_experiment(n_orb, n_aux, n_layers, entangler, seed=seed,
                                          n_seeds=n_seeds, maxiter=maxiter,
                                          hamiltonian=hamiltonian,
                                          init="dmrg" if init == "dmrg" else "random",
                                          verbose=False)
                    x_qc, x_tn = np.asarray(base["params"]), np.zeros(
                        n_tn_params(n_orb, L, three_param))
                    if L == 0:
                        r = {"vqe_energy": base["vqe_energy"], "error": base["error"],
                             "exact_energy": base["exact_energy"], "n_iter": base["n_iter"],
                             "converged": base["converged"], "params_qc": base["params"],
                             "params_tn": [], "n_params_qc": base["n_params"],
                             "n_params_tn": 0}
                    else:
                        r = run_tnvqe_experiment(n_orb, n_aux, n_layers, L, three_param,
                                                 entangler, hamiltonian, seed=seed,
                                                 maxiter=maxiter, init="qcmps",
                                                 init_params_qc=x_qc, init_params_tn=x_tn,
                                                 verbose=False)
                else:                                            # all random, as in the paper
                    r = run_tnvqe_experiment(n_orb, n_aux, n_layers, L, three_param, entangler,
                                             hamiltonian, seed=seed, n_seeds=n_seeds,
                                             maxiter=maxiter, init="random", verbose=False)
            else:                                                # grow from depth L - 1
                extra = n_tn_params(n_orb, L, three_param) - len(prev["params_tn"])
                r = run_tnvqe_experiment(n_orb, n_aux, n_layers, L, three_param, entangler,
                                         hamiltonian, seed=seed, maxiter=maxiter, init="qcmps",
                                         init_params_qc=prev["params_qc"],
                                         init_params_tn=np.concatenate(
                                             [prev["params_tn"], np.zeros(extra)]),
                                         verbose=False)
            rec = {"bond_dim": D, "n_aux": n_aux, "n_layers_tn": L,
                   "seconds": time.time() - t0,
                   **{k: r[k] for k in ("vqe_energy", "error", "exact_energy", "n_iter",
                                        "converged", "params_qc", "params_tn",
                                        "n_params_qc", "n_params_tn")}}
            data["runs"].append(rec)
            prev = rec
            print(f"  D={D:<3} TN layers={L}  params {rec['n_params_qc']}+{rec['n_params_tn']}"
                  f"  error {rec['error']:.2e}  ({rec['n_iter']} it, {rec['seconds']:.0f} s)",
                  flush=True)
            if partial:
                _save(data, partial)
    if path:
        _save(data, path)
        if os.path.exists(partial):
            os.remove(partial)
        print(f"results saved to {path}")
    return data


def plot_sweep(data, path):
    """Error vs TN layers, one line per D; dashed = best MPS at D (the plain QCMPS floor)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    floor_eps = 1e-12
    for k, D in enumerate(data["bond_dims"]):
        runs = sorted((r for r in data["runs"] if r["bond_dim"] == D),
                      key=lambda r: r["n_layers_tn"])
        if not runs:
            continue
        c = colors[k % len(colors)]
        ax.plot([r["n_layers_tn"] for r in runs], [max(r["error"], floor_eps) for r in runs],
                "-o", color=c, lw=2, ms=7, label=f"QCMPS + TN, D={D}")
        floor = data["mps_floor"].get(str(D))
        if floor is not None:
            exact = runs[0]["exact_energy"]
            ax.axhline(max(floor - exact, floor_eps), color=c, lw=1.2, ls="--",
                       label=f"best MPS, D={D}")
    ax.set_yscale("log")
    ax.set_xlabel("TN layers (classical, U$^\\dagger$HU)")
    ax.set_ylabel("energy error vs exact")
    gate = "U⊗U + CU" if data["three_param"] else "Rz⊗Rz + CU"
    s = "s" if data["n_layers"] > 1 else ""
    ax.set_title(f"{data['hamiltonian']}, {data['n_orb']} sites, {data['n_layers']} QCMPS "
                 f"layer{s} ({data['entangler']}), TN gate {gate}, init {data['init']}",
                 fontsize=9)
    ax.set_xticks(sorted({r["n_layers_tn"] for r in data["runs"]}))
    ax.grid(True, which="major", color="#e5e5e5", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"plot saved to {path}")


def main():
    import argparse
    import os

    from qcmps_core import FIXED_N_ORB, HAMILTONIANS

    ap = argparse.ArgumentParser(description="TN-VQE sweep: error vs TN layers per bond dimension")
    ap.add_argument("--hamiltonian", default="tfim", choices=HAMILTONIANS)
    ap.add_argument("--n-orb", type=int, default=None,
                    help="sites / spin orbitals (molecules: fixed, may be omitted)")
    ap.add_argument("--bond-dims", nargs="+", type=int, default=[2, 4])
    ap.add_argument("--layers", type=int, default=2, help="QCMPS layers per block")
    ap.add_argument("--tn-layers", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--tn-gate", choices=["3param", "1param"], default="3param",
                    help="U x U + CU (9 params) or Rz x Rz + CU (5 params) per TN gate")
    ap.add_argument("--entangler", default="LU", choices=["LU", "AU"])
    ap.add_argument("--init", default="qcmps", choices=["qcmps", "dmrg", "random"])
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--maxiter", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-floors", action="store_true", help="skip the DMRG reference energies")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--name", default=None, help="file name without extension")
    ap.add_argument("--replot", action="store_true", help="only redraw the plot from the JSON")
    ap.add_argument("--demo", action="store_true",
                    help="the notebook's Cebule input + a small TFIM example, nothing saved")
    a = ap.parse_args()

    if a.demo:
        H, cfg = parse_cebule_input(CEBULE_ISING_3)
        run_tnvqe_experiment(n_orb=H.num_qubits, n_aux=1, H_small=H, n_seeds=3, **cfg)
        for L in (0, 1, 2):
            run_tnvqe_experiment(n_orb=6, n_aux=1, n_layers=2, n_layers_tn=L,
                                 hamiltonian="tfim", n_seeds=2)
        return

    n_orb = a.n_orb or FIXED_N_ORB.get(a.hamiltonian)
    if n_orb is None:
        ap.error(f"--n-orb is required for {a.hamiltonian}")
    name = a.name or (f"tnvqe_{a.hamiltonian}_n{n_orb}_layers{a.layers}_{a.entangler}"
                      f"_{a.tn_gate}_init-{a.init}")
    path = os.path.join(a.out_dir, name + ".json")
    if a.replot:
        with open(path) as f:
            data = json.load(f)
    else:
        print(f"TN-VQE sweep {name}: D {a.bond_dims}, TN layers {sorted(a.tn_layers)}", flush=True)
        data = sweep(a.hamiltonian, n_orb, a.bond_dims, a.layers, a.tn_layers,
                     a.tn_gate == "3param", a.entangler, a.init, a.n_seeds, a.maxiter,
                     a.seed, not a.no_floors, path)
    try:
        plot_sweep(data, os.path.join(a.out_dir, name + ".png"))
    except ImportError as err:          # results are saved; redraw later with --replot
        print(f"no plot ({err}); redraw with --replot --name {name}")


if __name__ == "__main__":
    main()
