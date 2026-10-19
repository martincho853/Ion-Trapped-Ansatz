"""
QCMPS ansatz + VQE machinery (Fan et al., arXiv:2301.06376, Fig. 4).

Everything about the model lives here: circuit, Hamiltonian dispatch, exact
gradient, reference energies and `run_experiment`. The loops over parameters
and the plots live in qcmps_sweeps.py, which imports this module.
The Hamiltonian builders (tfim, h2_hamiltonian, h4_hamiltonian, heisenberg_xxz)
stay in hamiltonians_to_test.py.

Circuit
-------
One block per orbital, each with its own parameters, on N_q = 1 + n_aux qubits
(qubit 0 of the block = physical orbital qubit, the rest = aux/bond qubits).
Bond dimension D = 2**n_aux. A block is
  * a layer of general single-qubit gates U(theta, phi, lambda) on every qubit,
  * then n_layers x [entangling layer + layer of single-qubit U gates].
Entangling layers (3-parameter controlled-U gates):
  * LU: neighbouring qubits in a chain, q0->q1, q1->q2, ...   (N_q - 1 gates)
  * AU: every ordered pair, both directions                   (N_q (N_q - 1) gates)
Parameters per block: 3 N_q + n_layers (3 n_entanglers + 3 N_q), which
reproduces the paper's Table 1 (LU-4(1) = 33, AU-4(1) = 60).

Two versions of the same circuit
--------------------------------
* build_sequential_circuit: the hardware circuit, 1 + n_aux qubits, physical
  qubit measured and reset after every block.
* build_ansatz: the version that is simulated. Each orbital gets its own fresh
  qubit and nothing is reset (deferred-measurement principle), so the final
  state is pure and the energy is exact. Layout: aux = 0..n_aux-1,
  orbital k = n_aux + k. Total qubits: n_orb + n_aux.

Gradient
--------
make_energy_and_grad_fn computes the exact gradient by the adjoint method
(~3 statevector passes instead of ~n_params for finite differences).
"""

from itertools import permutations

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ParameterVector

from hamiltonians_to_test import tfim, h2_hamiltonian, h4_hamiltonian, heisenberg_xxz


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


def apply_block(qc: QuantumCircuit, qubits, params, n_layers: int,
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
# Hamiltonians
# ----------------------------------------------------------------------------
HAMILTONIANS = ("tfim", "h2", "h4", "heisenberg_xxz")
FIXED_N_ORB = {"h2": 4, "h4": 8}      # molecules fix the number of spin orbitals


def get_hamiltonians(name: str, n_orb: int, n_aux: int, J: float = 1.0, g: float = 1.0):
    """
    Return (H_full, H_small) for the chosen model.

    H_full acts on the whole simulated register (n_aux aux qubits, then the
    n_orb orbital qubits: orbital i sits on qubit n_aux + i), and is what the
    energy is evaluated with. H_small acts on the n_orb orbital qubits only
    and gives the exact reference by diagonalization.
    J, g: for "tfim" the coupling and the transverse field; for
    "heisenberg_xxz" the coupling J and the anisotropy Delta = g.
    "h2" / "h4" ignore J and g and need n_orb = 4 / 8.
    """
    if name not in HAMILTONIANS:
        raise ValueError(f"unknown hamiltonian {name!r}, use one of {HAMILTONIANS}")
    if name in FIXED_N_ORB and n_orb != FIXED_N_ORB[name]:
        raise ValueError(f"{name} has {FIXED_N_ORB[name]} spin orbitals, "
                         f"so n_orb must be {FIXED_N_ORB[name]} (got {n_orb})")

    def build(num_qubits, offset):
        if name == "tfim":
            return tfim(n_orb, num_qubits=num_qubits, offset=offset, J=J, g=g)
        if name == "h2":
            return h2_hamiltonian(num_qubits=num_qubits, offset=offset)
        if name == "h4":
            return h4_hamiltonian(num_qubits=num_qubits, offset=offset)
        return heisenberg_xxz(n_orb, num_qubits=num_qubits, offset=offset,
                              J=J, delta=g)

    return build(n_aux + n_orb, n_aux), build(n_orb, 0)


# ----------------------------------------------------------------------------
# Analytic gradient (adjoint method)
# ----------------------------------------------------------------------------
# Exact dE/dtheta for every parameter at the cost of ~3 statevector passes,
# instead of ~n_params passes for finite differences. Only supports the gates
# the ansatz uses: ry, rz, u, cu.

def _u3(th, ph, la):
    """Qiskit's U(theta, phi, lambda) single-qubit matrix."""
    c, s = np.cos(th / 2), np.sin(th / 2)
    return np.array([[c, -np.exp(1j * la) * s],
                     [np.exp(1j * ph) * s, np.exp(1j * (ph + la)) * c]])


def _du3(th, ph, la, j):
    """Derivative of _u3 with respect to its j-th parameter."""
    c, s = np.cos(th / 2), np.sin(th / 2)
    e_l, e_p, e_pl = np.exp(1j * la), np.exp(1j * ph), np.exp(1j * (ph + la))
    if j == 0:
        return 0.5 * np.array([[-s, -e_l * c], [e_p * c, -e_pl * s]])
    if j == 1:
        return np.array([[0, 0], [1j * e_p * s, 1j * e_pl * c]])
    return np.array([[0, -1j * e_l * s], [0, 1j * e_pl * c]])


def _gate(name, v):
    if name == "ry":
        c, s = np.cos(v[0] / 2), np.sin(v[0] / 2)
        return np.array([[c, -s], [s, c]], dtype=complex)
    if name == "rz":
        return np.diag([np.exp(-0.5j * v[0]), np.exp(0.5j * v[0])])
    if name == "u":
        return _u3(*v)
    if name == "cu":
        th, ph, la, ga = v
        return _controlled(np.exp(1j * ga) * _u3(th, ph, la), identity=True)
    raise ValueError(f"unsupported gate {name}")


def _dgate(name, v, j):
    """Derivative of _gate(name, v) with respect to its j-th parameter."""
    if name == "ry":
        c, s = np.cos(v[0] / 2), np.sin(v[0] / 2)
        return 0.5 * np.array([[-s, -c], [c, -s]], dtype=complex)
    if name == "rz":
        return np.diag([-0.5j * np.exp(-0.5j * v[0]), 0.5j * np.exp(0.5j * v[0])])
    if name == "u":
        return _du3(*v, j)
    if name == "cu":
        th, ph, la, ga = v
        du = 1j * _u3(th, ph, la) if j == 3 else _du3(th, ph, la, j)
        return _controlled(np.exp(1j * ga) * du, identity=False)
    raise ValueError(f"unsupported gate {name}")


def _controlled(u, identity):
    """4x4 matrix in (control, target) order; |0><0| block is I or 0."""
    g = np.zeros((4, 4), dtype=complex)
    if identity:
        g[0, 0] = g[1, 1] = 1.0
    g[2:, 2:] = u
    return g


def _apply(m, psi, axes):
    """Apply a 1- or 2-qubit matrix `m` to the tensor `psi` on `axes`."""
    k = len(axes)
    m = m.reshape([2] * (2 * k))
    out = np.tensordot(m, psi, axes=(list(range(k, 2 * k)), axes))
    return np.moveaxis(out, list(range(k)), axes)


def make_energy_and_grad_fn(qc, theta, H, psi0=None):
    """
    Returns f(x) -> (E, dE/dx) for scipy.optimize.minimize(..., jac=True).
    H: a SparsePauliOp, or directly a (dense or sparse) matrix in qiskit
    qubit order. psi0: initial statevector (qiskit order); default |0...0>.
    """
    n = qc.num_qubits
    index = {p: i for i, p in enumerate(theta)}
    program = []   # (gate name, tensor axes, param indices (-1 = constant), constants)
    for inst in qc.data:
        op = inst.operation
        if op.name == "barrier":            # drawing aid only, acts as identity
            continue
        # statevector tensor axis for qubit q is n-1-q (qiskit little-endian)
        axes = [n - 1 - qc.find_bit(q).index for q in inst.qubits]
        idx = [index.get(p, -1) if hasattr(p, "parameters") else -1 for p in op.params]
        const = [0.0 if i >= 0 else float(p) for i, p in zip(idx, op.params)]
        program.append((op.name, axes, idx, const))
    H_mat = H.to_matrix(sparse=True) if hasattr(H, "to_matrix") else H
    if psi0 is None:
        psi_init = np.zeros([2] * n, dtype=complex)
        psi_init[(0,) * n] = 1.0
    else:
        psi_init = np.asarray(psi0, dtype=complex).reshape([2] * n)

    def energy_and_grad(x):
        vals = [[x[i] if i >= 0 else c for i, c in zip(idx, const)]
                for _, _, idx, const in program]
        psi = psi_init
        for (name, axes, _, _), v in zip(program, vals):
            psi = _apply(_gate(name, v), psi, axes)

        lam = (H_mat @ psi.reshape(-1)).reshape([2] * n)
        energy = float(np.real(np.vdot(psi, lam)))

        grad = np.zeros(len(x))
        for (name, axes, idx, _), v in zip(reversed(program), reversed(vals)):
            u_dag = _gate(name, v).conj().T
            psi = _apply(u_dag, psi, axes)          # state before this gate
            for j, i in enumerate(idx):
                if i >= 0:
                    dpsi = _apply(_dgate(name, v, j), psi, axes)
                    grad[i] += 2 * np.real(np.vdot(lam, dpsi))
            lam = _apply(u_dag, lam, axes)
        return energy, grad

    return energy_and_grad


# ----------------------------------------------------------------------------
# Reference energies (TFIM only)
# ----------------------------------------------------------------------------
# These two references are written for the transverse-field Ising chain
# H = -J sum Z Z - g sum X. For any other Hamiltonian they would give
# unrelated numbers, so run_experiment / the sweeps only use them for "tfim".

def product_state_energy(n_orb: int, J: float = 1.0, g: float = 1.0,
                         n_starts: int = 20, seed: int = 0) -> float:
    """
    Lowest TFIM energy over product states |phi_0> x ... x |phi_{n-1}>, with
    |phi_i> = cos(t_i/2)|0> + sin(t_i/2)|1>, so <Z_i> = cos t_i, <X_i> = sin t_i:
        E(t) = -J sum cos t_i cos t_{i+1} - g sum sin t_i
    The "zero entanglement" baseline: a VQE stuck at this value found no
    useful entanglement.
    """
    def energy(t):
        return -J * np.sum(np.cos(t[:-1]) * np.cos(t[1:])) - g * np.sum(np.sin(t))

    rng = np.random.default_rng(seed)
    return float(min(minimize(energy, rng.uniform(-np.pi, np.pi, n_orb)).fun
                     for _ in range(n_starts)))


def best_mps(n_orb: int, bond_dim: int, J: float = 1.0, g: float = 1.0,
             n_starts: int = 5):
    """
    Lowest-energy TFIM state over ALL MPS with bond dimension `bond_dim`, via
    DMRG (quimb). Returns (energy, quimb MPS). A QCMPS circuit with n_aux aux
    qubits is an MPS with D = 2**n_aux, so it can never go below this energy:
    it is the target for the VQE.
    Not reliable for bond_dim = 1 (use product_state_energy instead).
    """
    import quimb.tensor as qtn

    builder = qtn.SpinHam1D(S=1 / 2)          # quimb spin operators = Pauli / 2
    builder += -4.0 * J, "Z", "Z"
    builder += -2.0 * g, "X"
    H = builder.build_mpo(n_orb)

    best = (np.inf, None)
    for s in range(n_starts):
        dmrg = qtn.DMRG2(H, bond_dims=[bond_dim], cutoffs=1e-14,
                         p0=qtn.MPS_rand_state(n_orb, bond_dim, seed=s))
        dmrg.solve(tol=1e-13, max_sweeps=300, verbosity=0)
        polish = qtn.DMRG1(H, bond_dims=[bond_dim], p0=dmrg.state)
        polish.solve(tol=1e-14, max_sweeps=300, verbosity=0)
        for d in (dmrg, polish):
            if d.energy.real < best[0]:
                best = (float(d.energy.real), d.state.copy())
    return best


def best_mps_energy(n_orb: int, bond_dim: int, J: float = 1.0, g: float = 1.0,
                    n_starts: int = 5) -> float:
    """Energy of best_mps: the lowest TFIM energy any MPS with this D can reach."""
    return best_mps(n_orb, bond_dim, J=J, g=g, n_starts=n_starts)[0]


# ----------------------------------------------------------------------------
# Single experiment
# ----------------------------------------------------------------------------
def run_experiment(n_orb: int, n_aux: int, n_layers: int, entangler: str = "LU",
                   J: float = 1.0, g: float = 1.0,
                   seed: int = 0, n_seeds: int = 1, maxiter: int = 2000,
                   hamiltonian: str = "tfim",
                   verbose: bool = True) -> dict:
    """
    Build the QCMPS ansatz for `n_orb` orbitals/sites, optimize it, and
    compare against the exact ground-state energy.

    hamiltonian: "tfim", "heisenberg_xxz" (any n_orb), "h2" (n_orb = 4) or
    "h4" (n_orb = 8). J and g are the model parameters, see get_hamiltonians.

    The optimization is repeated from `n_seeds` random starting points
    (seeds seed, seed+1, ...) and the lowest energy is kept, since a single
    start can get stuck in a local minimum (typically the product state).

    Returns a dict with the sizing info, the optimization result of the best
    seed and the error vs. exact diagonalization, so you can loop over this
    and collect results (e.g. into a DataFrame) without touching global state.
    "product_energy" is only computed for the TFIM and is None otherwise.
    """
    H_full, H_small = get_hamiltonians(hamiltonian, n_orb, n_aux, J=J, g=g)
    qc, theta = build_ansatz(n_orb, n_aux, n_layers, entangler)
    n_params = len(theta)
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
        "hamiltonian": hamiltonian,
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
        "product_energy": (product_state_energy(n_orb, J=J, g=g)
                           if hamiltonian == "tfim" else None),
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
        print(f"{hamiltonian}  {entangler}  N_orb={n_orb} N_aux={n_aux} "
              f"(D={result['bond_dim']}) N_layers={n_layers}  ->  "
              f"qubits={result['n_qubits']}, params={n_params}")
        if n_seeds > 1:
            print(f"  errors per seed: "
                  + "  ".join(f"{e:.1e}" for e in result["seed_errors"]))
            print(f"  best seed:      {best_seed}")
        print(f"  initial energy: {result['initial_energy']:.6f}")
        print(f"  VQE energy:     {result['vqe_energy']:.6f}")
        print(f"  exact energy:   {exact:.6f}")
        if result["product_energy"] is not None:
            print(f"  product state:  {result['product_energy']:.6f}")
        print(f"  error:          {result['error']:.2e}")
        print(f"  converged:      {result['converged']} after {result['n_iter']} "
              f"iterations ({result['message']})")

    return result


if __name__ == "__main__":
    # Quick test; the real sweeps are in qcmps_sweeps.py
    run_experiment(n_orb=4, n_aux=1, n_layers=2, hamiltonian="tfim", n_seeds=2)
