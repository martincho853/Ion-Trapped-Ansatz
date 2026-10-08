"""
QCMPS ansatz + toy VQE following Fig. 4 of Fan et al. (arXiv:2301.06376),
with the LU (linear) or AU (all-to-all) entangling layers.

Block structure (one block per orbital, on N_q = 1 + n_aux qubits)
-------------------------------------------------------------------
* a layer of general single-qubit gates U(theta, phi, lambda) on every qubit,
* then n_layers x [entangling layer + layer of single-qubit U gates].

Entangling layers (3-parameter controlled-U gates):
* LU: neighbouring qubits in a chain, top to bottom: q0->q1, q1->q2, ...
      (N_q - 1 gates). Only nearest neighbours -> fits superconducting chips.
* AU: every ordered pair, i.e. both directions: q0->q1, q0->q2, ..., q1->q0,
      q1->q2, ... (N_q (N_q - 1) gates).
Parameters per block: 3 N_q + n_layers (3 n_entanglers + 3 N_q). This
reproduces the paper's Table 1 (e.g. LU-4(1) = 33, AU-4(1) = 60 per block).

Differences with variational_MPS_ansatz.py
------------------------------------------
* single-qubit gates are general U (3 params) instead of Ry Rz (2 params),
* its AU uses each pair once, in one direction; the paper's AU uses both,
* its commented-out LU passes the loop indices (0, 1, ...) to qc.cu instead of
  the block's qubits, so it would act on the wrong qubits.

Qubit layout is the same as in variational_MPS_ansatz.py: q0 (top of the
paper's figure) is the physical orbital qubit, measured and reset after every
block in the sequential circuit; the others are the aux (bond) qubits. For
exact simulation each orbital gets its own fresh qubit instead:
aux = 0..n_aux-1, orbital k = n_aux + k.
"""

from itertools import permutations

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ParameterVector

from hamiltonians_to_test import tfim,h2_hamiltonian,h4_hamiltonian,heisenberg_xxz

from variational_MPS_ansatz import (
    make_energy_and_grad_fn,
    product_state_energy,
    best_mps_energy,
    plot_results,
    plot_layer_sweep,
)


# ----------------------------------------------------------------------------
# Ansatz
# ----------------------------------------------------------------------------
def entangler_pairs(n_q: int, entangler: str):
    """(control, target) positions inside a block, in the paper's order."""
    if entangler == "LU":
        return [(i, i + 1) for i in range(n_q - 1)]
    if entangler == "AU":
        return list(permutations(range(n_q), 2))
    raise ValueError(f"unknown entangler {entangler!r}, use 'LU' or 'AU'")


def params_per_block(n_q: int, n_layers: int, entangler: str = "LU") -> int:
    """n_q = qubits per block = 1 + n_aux."""
    n_ent = len(entangler_pairs(n_q, entangler))
    return 3 * n_q + n_layers * (3 * n_ent + 3 * n_q)


def apply_block(qc: QuantumCircuit, qubits: int, params, n_layers: int,
                entangler: str = "LU"):
    """Apply one circuit block on `qubits` (qubits[0] = physical), consuming `params` in order."""
    p = iter(params)
    pairs = entangler_pairs(len(qubits), entangler)
    for q in qubits:                               # initial single-qubit layer
        qc.u(next(p), next(p), next(p), q)
    for _ in range(n_layers):
        for a, b in pairs:                         # entangling layer
            qc.cu(next(p), next(p), next(p), 0.0, qubits[a], qubits[b])
        for q in qubits:                           # single-qubit layer
            qc.u(next(p), next(p), next(p), q)
    leftover = sum(1 for _ in p)
    assert leftover == 0, f"{leftover} unused parameters"


def build_ansatz(n_orb: int, n_aux: int, n_layers: int, entangler: str = "LU",
                 barriers: bool = False):
    """
    Fresh-qubit-per-orbital version (no reset) for exact simulation.
    barriers=True inserts a labelled barrier before each block, only to make
    drawings readable; it does not change the state.
    """
    aux = QuantumRegister(n_aux, "aux")
    orb = QuantumRegister(n_orb, "orb")
    qc = QuantumCircuit(aux, orb)

    per = params_per_block(1 + n_aux, n_layers, entangler)
    theta = ParameterVector("t", n_orb * per)
    for k in range(n_orb):
        if barriers:
            qc.barrier(label=f"block {k}")
        apply_block(qc, [orb[k]] + list(aux), theta[k * per:(k + 1) * per],
                    n_layers, entangler)
    return qc, theta


def build_sequential_circuit(n_orb: int, n_aux: int, n_layers: int, x,
                             entangler: str = "LU"):
    """
    The real qubit-efficient circuit of the paper's Fig. 4: 1 + n_aux qubits,
    measure + reset the physical qubit q0 after every block. Z-basis sampling
    only. `x` = numeric parameters (or a ParameterVector, e.g. for drawing),
    same ordering as in build_ansatz.
    """
    q = QuantumRegister(1 + n_aux, "q")
    cr = ClassicalRegister(n_orb, "orb")
    qc = QuantumCircuit(q, cr)

    per = params_per_block(1 + n_aux, n_layers, entangler)
    for k in range(n_orb):
        apply_block(qc, list(q), x[k * per:(k + 1) * per], n_layers, entangler)
        qc.measure(q[0], cr[k])
        if k < n_orb - 1:
            qc.reset(q[0])
    return qc


def draw_circuit(n_orb: int, n_aux: int, n_layers: int, entangler: str = "LU",
                 params=None, sequential: bool = False,
                 filename: str | None = None, fold: int = 120):
    """
    Print the ansatz as text and, if `filename` is given, save it as an image.

    sequential=True draws the hardware circuit with measure + reset (what the
    paper's Fig. 4 shows); False draws the fresh-qubit version that the VQE
    simulates. params=None draws the symbolic circuit (t[0], t[1], ...); pass
    the optimized parameters (run_experiment(...)["params"]) to see the
    values. The image needs `pip install pylatexenc`. Keep the sizes small:
    the drawing grows with every gate.
    """
    if sequential:
        theta = ParameterVector(
            "t", n_orb * params_per_block(1 + n_aux, n_layers, entangler))
        qc = build_sequential_circuit(n_orb, n_aux, n_layers, theta, entangler)
    else:
        qc, theta = build_ansatz(n_orb, n_aux, n_layers, entangler, barriers=True)
    if params is not None:
        qc = qc.assign_parameters(dict(zip(theta, np.round(params, 3))))
    print(qc.draw("text", fold=fold))
    if filename is not None:
        try:
            qc.draw("mpl", filename=filename, fold=-1)
            print(f"circuit saved to {filename}")
        except ImportError as err:      # MissingOptionalLibraryError
            print(f"could not save {filename}: {err}")
    return qc


# ----------------------------------------------------------------------------
# Single experiment, parameterized by problem size
# ----------------------------------------------------------------------------

def run_experiment(n_orb: int, n_aux: int, n_layers: int, entangler: str = "LU",
                    J: float = 1.0, g: float = 1.0,
                    seed: int = 0, n_seeds: int = 1, maxiter: int = 2000,
                    hamiltonian: str = "tfim",
                    verbose: bool = True) -> dict:
    """
    Build the QCMPS ansatz for a TFIM of `n_orb` sites, optimize it, and
    compare against the exact ground-state energy.

    The optimization is repeated from `n_seeds` random starting points
    (seeds seed, seed+1, ...) and the lowest energy is kept, since a single
    start can get stuck in a local minimum (typically the product state).

    Returns a dict with the sizing info, the optimization result of the best
    seed and the error vs. exact diagonalization, so you can loop over this
    and collect results (e.g. into a DataFrame) without touching global state.
    """
    qc, theta = build_ansatz(n_orb, n_aux, n_layers, entangler)
    n_params = len(theta)
    if hamiltonian == "tfim":
        H_full = tfim(n_orb, num_qubits=qc.num_qubits, offset=n_aux, J=J, g=g)
        H_small = tfim(n_orb, num_qubits=n_orb, offset=0, J=J, g=g)
    elif hamiltonian == "h2":
        H_full = h2_hamiltonian(num_qubits=qc.num_qubits, offset=n_aux)
        H_small = h2_hamiltonian(num_qubits=n_orb, offset=0)
    elif hamiltonian == "h4":
        H_full = h4_hamiltonian(num_qubits=qc.num_qubits, offset=n_aux)
        H_small = h4_hamiltonian(num_qubits=n_orb)
    elif hamiltonian == "heisenberg_xxz":
        H_full = heisenberg_xxz(n_orb, num_qubits=qc.num_qubits, offset=n_aux, J=J, delta=g)
        H_small = heisenberg_xxz(n_orb, num_qubits=n_orb, offset=0, J=J, delta=g)
    else: 
        raise ValueError(f"unknown hamiltonian {hamiltonian!r}, use 'tfim', 'h2' , 'h4' or 'heisenberg_xxz'")
    exact = float(np.linalg.eigvalsh(H_small.to_matrix())[0])

    energy_and_grad = make_energy_and_grad_fn(qc, theta, H_full)

    runs = []
    for s in range(seed, seed + n_seeds):
        rng = np.random.default_rng(s)
        x0 = rng.normal(scale=0.5, size=n_params)
        history = [energy_and_grad(x0)[0]]   # energy after every iteration

        def record(intermediate_result):
            history.append(float(intermediate_result.fun))

        res = minimize(energy_and_grad, x0, jac=True, method="L-BFGS-B",
                       callback=record,
                       options={"maxiter": maxiter, "maxfun": 10 * maxiter})
        runs.append((s, res, history))

    best_seed, res, history = min(runs, key=lambda r: r[1].fun)

    result = {
        "n_orb": n_orb,
        "n_aux": n_aux,
        "n_layers": n_layers,
        "entangler": entangler,
        "bond_dim": 2 ** n_aux,
        "n_qubits": qc.num_qubits,
        "n_params": n_params,
        "initial_energy": history[0],
        "vqe_energy": float(res.fun),
        "exact_energy": exact,
        "product_energy": product_state_energy(n_orb, J=J, g=g),
        "error": float(res.fun - exact),
        "converged": bool(res.success),
        "n_iter": int(res.nit),
        "message": str(res.message),
        "seed": best_seed,
        "seed_errors": [float(r.fun - exact) for _, r, _ in runs],
        "history": history,
        "params": res.x,
    }

    if verbose:
        print(f"{entangler}  N_orb={n_orb} N_aux={n_aux} (D={result['bond_dim']}) "
              f"N_layers={n_layers}  ->  qubits={result['n_qubits']}, "
              f"params={n_params}")
        if n_seeds > 1:
            print(f"  errors per seed: "
                  + "  ".join(f"{e:.1e}" for e in result["seed_errors"]))
            print(f"  best seed:      {best_seed}")
        print(f"  initial energy: {result['initial_energy']:.6f}")
        print(f"  VQE energy:     {result['vqe_energy']:.6f}")
        print(f"  exact energy:   {exact:.6f}")
        print(f"  product state:  {result['product_energy']:.6f}")
        print(f"  error:          {result['error']:.2e}")
        print(f"  converged:      {result['converged']} after {result['n_iter']} "
              f"iterations ({result['message']})")

    return result


if __name__ == "__main__":
    N_SEEDS = 5
    ENTANGLER = "LU"   # "LU" (nearest neighbours, superconducting) or "AU"
    N_LAYERS = 4
    HAMILTONIAN = "h4"  # "tfim", "h2", "h4" or "heisenberg_xxz"

    # Same circuit as the paper's Fig. 4(a): N_q = 4 qubits, N_l = 2
    print(f"--- {ENTANGLER} hardware circuit (N_orb=2, N_aux=3, N_layers={N_LAYERS}) ---")
    draw_circuit(n_orb=2, n_aux=3, n_layers=N_LAYERS, entangler=ENTANGLER,
                 sequential=True, filename=f"ansatz_circuit_{ENTANGLER}.png")
    print()

    N_ORB = 8
    AUX_SWEEP = [1, 2, 3]          # D = 2, 4, 8
    LAYER_SWEEP = [4]

    # Every (D, N_layers) pair once; the D sweep below reuses N_LAYERS from it
    print(f"--- Sweep over bond dimension and number of layers (N_orb={N_ORB}) ---")
    grid = {}
    for n_aux in AUX_SWEEP:
        for n_layers in LAYER_SWEEP:
            grid[n_aux, n_layers] = run_experiment(
                n_orb=N_ORB, n_aux=n_aux, n_layers=n_layers, entangler=ENTANGLER,
                n_seeds=N_SEEDS, hamiltonian=HAMILTONIAN)
            print()
    bond_sweep = [grid[n_aux, N_LAYERS] for n_aux in AUX_SWEEP]

    print("--- Sweep over problem size (n_orb) at fixed bond dimension ---")
    size_sweep = []
    for n_orb in [2, 4, N_ORB]:
        if n_orb == N_ORB:               # already computed in the grid
            size_sweep.append(grid[1, N_LAYERS])
            continue
        size_sweep.append(run_experiment(n_orb=n_orb, n_aux=1, n_layers=N_LAYERS,
                                         entangler=ENTANGLER, n_seeds=N_SEEDS,hamiltonian=HAMILTONIAN))
        print()

    # Reference: best energy any MPS with the same D can reach (DMRG)
    exact = bond_sweep[0]["exact_energy"]
    best_mps_error = {2 ** n_aux: best_mps_energy(N_ORB, 2 ** n_aux) - exact
                      for n_aux in AUX_SWEEP}
    print("best possible MPS error: "
          + "  ".join(f"D={D}: {e:.2e}" for D, e in best_mps_error.items()))

    path = plot_results(bond_sweep, size_sweep,hamiltonian=HAMILTONIAN,
                        path=(f"vqe_results_{ENTANGLER}_{HAMILTONIAN}.png"))
    print(f"plots saved to {path}")
    path = plot_layer_sweep(list(grid.values()), best_mps_error,
                            path=f"vqe_layers_{ENTANGLER}.png")
    print(f"plots saved to {path}")
