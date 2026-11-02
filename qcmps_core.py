"""
QCMPS ansatz + VQE with shot-based energies (Fan et al., arXiv:2301.06376, Fig. 4).

Everything about the model lives here: circuit, Hamiltonian dispatch, sampled
energy, reference energies and `run_experiment`. The loops over parameters
and the plots live in qcmps_sweeps.py, which imports this module.
The Hamiltonian builders (tfim, h2_hamiltonian, h4_hamiltonian, heisenberg_xxz)
stay in hamiltonians_to_test.py and the trapped-ion noise model in
qcmps_iontrap.py.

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

The circuit that is run is build_sequential_circuit: the hardware circuit,
1 + n_aux qubits, physical qubit measured and reset after every block.
build_ansatz is the same circuit with one fresh qubit per orbital and no reset
(aux = 0..n_aux-1, orbital k = n_aux + k); it is only used for drawing, for
counting gates and by qcmps_init.

Energy
------
Every energy is estimated from shots, like on hardware: make_sampled_energy_fn
runs the sequential circuit on qiskit-aer, one circuit per group of
qubit-wise commuting Pauli terms (the physical qubit is rotated to the
measured basis before each mid-circuit measurement). Pass noise_model
(qcmps_iontrap.ion_trap_noise_model()) to run it with noise. Shots give no
gradient, so only gradient-free optimizers are available.
The statevector simulation with the exact adjoint gradient is not in this
file any more: it is in qcmps_exact.py, which qcmps_init needs for its
classical fit of the circuit to a target state.

Optimizers
----------
Any gradient-free class of qiskit_algorithms.optimizers: COBYLA (default),
SPSA, NELDER_MEAD, POWELL, ...
"""

from itertools import permutations

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp

from hamiltonians_to_test import (
    MOLECULES,
    _pauli_chars,
    fermi_hubbard,
    heisenberg_xxz,
    j1j2_heisenberg,
    mixed_field_ising,
    molecule_hamiltonian,
    number_operator,
    tfim,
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
                             entangler: str = "LU", bases=None):
    """
    The real qubit-efficient circuit of the paper's Fig. 4: 1 + n_aux qubits,
    measure + reset the physical qubit q0 after every block. `x` = numeric
    parameters (or a ParameterVector, e.g. for drawing), same ordering as in
    build_ansatz. bases: measurement basis of every orbital, a string or list
    of "X" / "Y" / "Z" (default all "Z"); q0 is rotated to that basis just
    before its mid-circuit measurement.
    """
    q = QuantumRegister(1 + n_aux, "q")
    cr = ClassicalRegister(n_orb, "orb")
    qc = QuantumCircuit(q, cr)
    bases = bases or "Z" * n_orb

    per = params_per_block(1 + n_aux, n_layers, entangler)
    for k in range(n_orb):
        apply_block(qc, list(q), x[k * per:(k + 1) * per], n_layers, entangler)
        if bases[k] == "X":
            qc.h(q[0])
        elif bases[k] == "Y":
            qc.sdg(q[0])
            qc.h(q[0])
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
# name -> default model parameters. Spin chains and the Hubbard chain take any
# n_orb (Hubbard: even); molecules fix n_orb to their number of spin orbitals.
MODEL_DEFAULTS = {
    "tfim":              dict(J=1.0, g=1.0),
    "mixed_field_ising": dict(J=1.0, g=1.0, h=0.1),     # weak h: stays close to the critical TFIM
    "heisenberg_xxz":    dict(J=1.0, delta=1.0),
    "j1j2_heisenberg":   dict(J1=1.0, J2=0.3),          # J2 = 0.5 is the exactly solvable dimer point
    "fermi_hubbard":     dict(t=1.0, U=4.0),
    **{name: dict() for name in MOLECULES},
}
HAMILTONIANS = tuple(MODEL_DEFAULTS)
FIXED_N_ORB = {name: spec[1] for name, spec in MOLECULES.items()}
FERMIONIC = ("fermi_hubbard", *MOLECULES)


def _build(name, n_orb, num_qubits, offset, params):
    if name == "tfim":
        return tfim(n_orb, num_qubits, offset, **params)
    if name == "mixed_field_ising":
        return mixed_field_ising(n_orb, num_qubits, offset, **params)
    if name == "heisenberg_xxz":
        return heisenberg_xxz(n_orb, num_qubits, offset, **params)
    if name == "j1j2_heisenberg":
        return j1j2_heisenberg(n_orb, num_qubits, offset, **params)
    if name == "fermi_hubbard":
        return fermi_hubbard(n_orb, num_qubits, offset, **params)
    return molecule_hamiltonian(name, num_qubits, offset)


def get_model(name: str, n_orb: int, n_aux: int, params: dict | None = None,
              particle_penalty: float | None = None) -> dict:
    """
    Everything run_experiment needs about a model:
      H_small     : Hamiltonian on the n_orb orbital qubits (orbital i = qubit i),
                    plus mu (N - N_e)^2 for fermionic models when mu > 0
      H_full      : the same on the simulated register (orbital i = qubit n_aux + i)
      n_electrons : electrons of the target state (None for spin models)
      penalty     : mu actually used
    params override MODEL_DEFAULTS[name]. particle_penalty mu (fermionic only;
    default 2.0) keeps the VQE in the sector with the right number of
    electrons: without it the lowest state of the qubit Hamiltonian may have
    a different number of electrons. mu must exceed the energy gained by
    adding or removing one electron; mu = 0 disables it.
    """
    if name not in MODEL_DEFAULTS:
        raise ValueError(f"unknown hamiltonian {name!r}, use one of {HAMILTONIANS}")
    if name in FIXED_N_ORB and n_orb != FIXED_N_ORB[name]:
        raise ValueError(f"{name} has {FIXED_N_ORB[name]} spin orbitals, "
                         f"so n_orb must be {FIXED_N_ORB[name]} (got {n_orb})")
    params = {**MODEL_DEFAULTS[name], **(params or {})}

    n_electrons, mu = None, 0.0
    if name in FERMIONIC:
        n_electrons = MOLECULES[name][2] if name in MOLECULES else n_orb // 2
        mu = 2.0 if particle_penalty is None else particle_penalty

    def build(num_qubits, offset):
        H = _build(name, n_orb, num_qubits, offset, params)
        if mu > 0:
            shifted = number_operator(n_orb, num_qubits, offset) - n_electrons * \
                SparsePauliOp.from_sparse_list([("I", [offset], 1.0)], num_qubits)
            H = (H + mu * (shifted @ shifted)).simplify()
        return H

    return {"H_small": build(n_orb, 0), "H_full": build(n_aux + n_orb, n_aux),
            "n_electrons": n_electrons, "penalty": mu, "params": params}


def get_hamiltonians(name: str, n_orb: int, n_aux: int, J: float = 1.0, g: float = 1.0):
    """
    (H_full, H_small) for the chosen model, kept for older scripts. J, g are
    the TFIM coupling and field, or the XXZ coupling and anisotropy (delta = g).
    """
    params = {"tfim": dict(J=J, g=g), "heisenberg_xxz": dict(J=J, delta=g)}.get(name)
    model = get_model(name, n_orb, n_aux, params)
    return model["H_full"], model["H_small"]


def ground_energy(H, n_electrons: int | None = None) -> float:
    """
    Lowest eigenvalue of H (a SparsePauliOp on the orbital qubits). With
    n_electrons, only basis states with that many 1s are kept, i.e. the
    sector with that number of electrons (H conserves it for fermionic models).
    """
    M = H.to_matrix(sparse=True).tocsr()
    if n_electrons is not None:
        ones = np.array([bin(i).count("1") for i in range(M.shape[0])])
        keep = np.flatnonzero(ones == n_electrons)
        M = M[keep][:, keep]
    if M.shape[0] <= 2048:
        return float(np.linalg.eigvalsh(M.toarray())[0])
    from scipy.sparse.linalg import eigsh
    return float(eigsh(M, k=1, which="SA")[0][0])


# ----------------------------------------------------------------------------
# Sampled energy: the hardware circuit with measure + reset
# ----------------------------------------------------------------------------
def make_sampled_energy_fn(n_orb: int, n_aux: int, n_layers: int, entangler: str,
                           H_small, shots: int = 8192, seed: int | None = None,
                           noise_model=None, noise_basis=("u", "cx")):
    """
    Returns energy(x): <H_small> estimated from `shots` runs of the sequential
    circuit (1 + n_aux qubits, measure + reset after every block) on
    qiskit-aer, like on hardware. The Pauli terms are split into qubit-wise
    commuting groups; each group is one circuit, with every orbital measured
    in the basis its terms need. A new simulator seed is drawn at every call,
    so repeated calls give independent shot noise.

    noise_model: an Aer NoiseModel (e.g. qcmps_iontrap.ion_trap_noise_model()).
    The circuits are then compiled to `noise_basis` (u and cx, so every cu
    becomes 2 cx) because the noise is attached to gate names. None = the
    noiseless simulator, as before.
    """
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    sim = AerSimulator(noise_model=noise_model) if noise_model is not None else AerSimulator()

    def compile_(qc):
        if noise_model is None:
            return transpile(qc, sim)
        return transpile(qc, basis_gates=list(noise_basis), optimization_level=1)

    rng = np.random.default_rng(seed)
    theta = ParameterVector("t", n_orb * params_per_block(1 + n_aux, n_layers, entangler))

    groups = []   # (transpiled circuit, [(coeff, support qubits)])
    for group in H_small.group_commuting(qubit_wise=True):
        bases = ["Z"] * n_orb
        terms = []
        for pauli, coeff in zip(group.paulis, group.coeffs):
            chars = _pauli_chars(pauli)
            for i, c in enumerate(chars):
                if c != "I":
                    bases[i] = c
            terms.append((float(np.real(coeff)), [i for i, c in enumerate(chars) if c != "I"]))
        qc = build_sequential_circuit(n_orb, n_aux, n_layers, theta, entangler, bases)
        groups.append((compile_(qc), terms))

    def energy(x):
        bind = dict(zip(theta, x))
        circuits = [qc.assign_parameters(bind) for qc, _ in groups]
        result = sim.run(circuits, shots=shots,
                         seed_simulator=int(rng.integers(2 ** 31))).result()
        total = 0.0
        for k, (_, terms) in enumerate(groups):
            counts = result.get_counts(k)
            # bits[s, i] = outcome of orbital i in sample s (keys: orbital 0 rightmost)
            bits = np.array([[int(b) for b in key.replace(" ", "")[::-1]] for key in counts])
            weights = np.array(list(counts.values())) / shots
            for coeff, support in terms:
                parity = bits[:, support].sum(axis=1) % 2 if support else 0
                total += coeff * float(np.sum(weights * (1 - 2 * parity)))
        return total

    return energy


# ----------------------------------------------------------------------------
# Optimizers
# ----------------------------------------------------------------------------
def optimize(x0, energy, optimizer: str = "COBYLA",
             options: dict | None = None) -> dict:
    """
    Minimize the energy from x0 with a gradient-free optimizer.
    energy(x) -> float is a shot estimate, so it is noisy.
    optimizer: class name of qiskit_algorithms.optimizers ("COBYLA", "SPSA",
    "NELDER_MEAD", "POWELL", ...), built with `options` as keyword arguments
    (e.g. {"maxiter": 500}). Optimizers that need gradients are refused.
    Returns x, the energy of every evaluation ("history") and what the
    optimizer reports about convergence.
    """
    from qiskit_algorithms import optimizers as qopt

    opt = getattr(qopt, optimizer)(**dict(options or {}))
    if opt.get_support_level()["gradient"] != qopt.OptimizerSupportLevel.ignored:
        raise ValueError(f"{optimizer} uses gradients, which shots do not give; "
                         "use COBYLA, SPSA, NELDER_MEAD or POWELL")
    history = []

    def energy_logged(x):
        e = energy(x)
        history.append(e)
        return e

    res = opt.minimize(energy_logged, x0)
    return {"x": np.asarray(res.x), "history": history,
            "n_iter": None if res.nit is None else int(res.nit),
            "converged": None, "message": f"{optimizer}: {len(history)} evaluations"}


# ----------------------------------------------------------------------------
# Reference energies
# ----------------------------------------------------------------------------
# product_state_energy and best_mps are written for the transverse-field
# Ising chain H = -J sum Z Z - g sum X only; best_mps_energy_for works for any
# Hamiltonian.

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


def pauli_to_mpo(H, cutoff: float = 1e-12):
    """quimb MPO of a SparsePauliOp (site i = qubit i): sum of product MPOs, compressed."""
    import quimb.tensor as qtn

    paulis = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]),
              "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
    mpo = None
    for k, (pauli, coeff) in enumerate(zip(H.paulis, H.coeffs)):
        arrays = [paulis[c].astype(complex) for c in _pauli_chars(pauli)]
        arrays[0] = arrays[0] * coeff
        term = qtn.MPO_product_operator(arrays)
        mpo = term if mpo is None else mpo.add_MPO(term)
        if (k + 1) % 20 == 0:                  # keep the bond dimension small
            mpo.compress(cutoff=cutoff)
    mpo.compress(cutoff=cutoff)
    return mpo


_BEST_MPS_CACHE = {}


def best_mps_for(H_small, bond_dim: int, n_starts: int = 5):
    """
    Lowest-energy MPS with bond dimension `bond_dim` for any Hamiltonian on
    the orbital qubits (DMRG with quimb). Returns (energy, quimb MPS). The
    energy is the floor a QCMPS with D = bond_dim can reach. Cached, so the
    reference lines and the DMRG initialization share one calculation.
    For fermionic models pass H_small with the particle penalty (get_model
    does that), otherwise DMRG may land in a sector with another number of
    electrons. Not reliable for bond_dim = 1.

    Two-site DMRG alone stops above the optimum for small D, so every start
    is polished with one-site DMRG (variational at fixed D). Two kinds of
    start, best of all: n_starts random MPS with bond_dim, and n_starts runs
    converged at a larger bond dimension, then compressed to bond_dim.
    """
    import quimb.tensor as qtn

    n = H_small.num_qubits
    d_max = 2 ** (n // 2)
    bond_dim = min(bond_dim, d_max)            # larger D adds nothing for n sites
    key = (tuple(H_small.to_list()), bond_dim, n_starts)
    if key in _BEST_MPS_CACHE:
        return _BEST_MPS_CACHE[key]
    H = pauli_to_mpo(H_small)

    best = (np.inf, None)

    def run(cls, state, D, tol):
        """One DMRG run; the local eigenproblems are solved densely (at most
        4 D^2 = 1024 for D = 16), much more robust than the default iterative
        solver, which fails to converge on some molecular Hamiltonians."""
        kwargs = {"cutoffs": 1e-14} if cls is qtn.DMRG2 else {}
        dmrg = cls(H, bond_dims=[D], p0=state, **kwargs)
        dmrg.opts["local_eig_ham_dense"] = True
        dmrg.solve(tol=tol, max_sweeps=300, verbosity=0)
        return dmrg

    def keep(dmrg):
        nonlocal best
        e = float(np.real(dmrg.energy))
        if e < best[0]:
            best = (e, dmrg.state.copy())

    for s in range(n_starts):
        try:
            dmrg = run(qtn.DMRG2, qtn.MPS_rand_state(n, bond_dim, seed=s), bond_dim, 1e-12)
            keep(dmrg)
            keep(run(qtn.DMRG1, dmrg.state, bond_dim, 1e-13))      # one-site polish

            if bond_dim < d_max:               # from a larger D, compressed down
                big = min(2 * bond_dim, d_max)
                dmrg = run(qtn.DMRG2, qtn.MPS_rand_state(n, big, seed=1000 + s), big, 1e-12)
                state = dmrg.state.copy()
                state.compress(max_bond=bond_dim)
                keep(run(qtn.DMRG1, state, bond_dim, 1e-13))
        except Exception as err:               # a failed start is skipped, not fatal
            print(f"  (DMRG start {s} for D={bond_dim} failed: {type(err).__name__})")
    if best[1] is None:
        raise RuntimeError(f"every DMRG start failed for D={bond_dim}")
    _BEST_MPS_CACHE[key] = best
    return best


def best_mps_energy_for(H_small, bond_dim: int, n_starts: int = 5) -> float:
    """Energy of best_mps_for: the floor a QCMPS with D = bond_dim can reach."""
    return best_mps_for(H_small, bond_dim, n_starts)[0]


# ----------------------------------------------------------------------------
# Single experiment
# ----------------------------------------------------------------------------
def run_experiment(n_orb: int, n_aux: int, n_layers: int, entangler: str = "LU",
                   J: float = 1.0, g: float = 1.0,
                   seed: int = 0, n_seeds: int = 1, maxiter: int = 2000,
                   hamiltonian: str = "tfim",
                   verbose: bool = True,
                   model_params: dict | None = None,
                   optimizer: str = "COBYLA",
                   optimizer_options: dict | None = None,
                   shots: int = 8192,
                   particle_penalty: float | None = None,
                   init: str = "random",
                   init_params=None,
                   init_noise: float = 0.01,
                   noise_model=None,
                   noise_basis=("u", "cx"),
                   eval_repeats: int = 5) -> dict:
    """
    Build the QCMPS ansatz for `n_orb` orbitals/sites, optimize it with shots,
    and compare against the exact ground-state energy.

    hamiltonian: one of HAMILTONIANS (see hamiltonians_to_test.py). Molecules
    fix n_orb; fermi_hubbard needs an even n_orb. model_params override the
    model's defaults (MODEL_DEFAULTS); if not given, J and g are used as the
    TFIM coupling/field or the XXZ coupling/anisotropy, as before.

    Energies: every energy is a shot estimate (`shots` shots per measurement
    group) of the measure + reset circuit on qiskit-aer, so the optimizer is
    gradient-free: optimizer = "COBYLA" (default), "SPSA", "NELDER_MEAD",
    "POWELL", ... optimizer_options are its keyword arguments; if not given,
    {"maxiter": maxiter}. Each evaluation runs one circuit per measurement
    group, so thousands of evaluations are slow.

    noise_model (default None = noiseless shots): an Aer NoiseModel, e.g.
    qcmps_iontrap.ion_trap_noise_model(). The circuit is compiled to
    noise_basis first (u, cx: every cu = 2 cx). The optimization and all the
    reported energies then include the noise.

    The final angles of every seed are evaluated `eval_repeats` independent
    times; "vqe_energy" is the mean and "vqe_energy_stderr" its standard error
    (shot noise). The seed with the lowest vqe_energy is kept. "error" is
    vqe_energy - exact, so it contains the shot noise (and the noise-model
    error if there is one). The exact ground energy comes from diagonalization
    and is only the reference.

    Fermionic models: the energy optimized is <H + mu (N - N_e)^2> and the
    reference is the exact ground energy in the sector with N_e electrons
    (see get_model for particle_penalty = mu).

    The optimization is repeated from `n_seeds` starting points (seeds seed,
    seed+1, ...).

    init (optional, default "random"): where the optimization starts
      "random": random angles, scale 0.5 (one draw per seed)
      "dmrg"  : the circuit fitted to the best MPS with the same D (DMRG), see
                qcmps_init.dmrg_initial_params
      "grow"  : init_params must be given, e.g. the previous layer's result
                extended by qcmps_init.grow_params (qcmps_sweeps does that)
    With "dmrg" / "grow" every seed starts from the same point plus a small
    random kick of size init_noise, so the seeds still differ.

    Returns a dict with the sizing info, the optimization result of the best
    seed and the error vs. exact diagonalization, so you can loop over this
    and collect results (e.g. into a DataFrame) without touching global state.
    "product_energy" is only computed for the TFIM and is None otherwise.
    "history" is the energy at every evaluation of the best seed. With a
    noise_model the result also has the gate counts n_gates_2q / n_gates_1q.
    """
    if model_params is None:
        model_params = {"tfim": dict(J=J, g=g),
                        "heisenberg_xxz": dict(J=J, delta=g)}.get(hamiltonian)
    model = get_model(hamiltonian, n_orb, n_aux, model_params, particle_penalty)
    H_small, n_el = model["H_small"], model["n_electrons"]
    use_sector = n_el is not None and model["penalty"] > 0
    exact = ground_energy(H_small, n_el if use_sector else None)   # reference only

    n_params = n_orb * params_per_block(1 + n_aux, n_layers, entangler)
    options = optimizer_options if optimizer_options is not None else {"maxiter": maxiter}

    init_info = {}
    if init == "dmrg" and init_params is None:
        from qcmps_init import dmrg_initial_params
        init_params, init_info = dmrg_initial_params(H_small, n_orb, n_aux, n_layers,
                                                     entangler)
    elif init == "grow" and init_params is None:
        raise ValueError("init='grow' needs init_params (see qcmps_init.grow_params)")
    elif init not in ("random", "dmrg", "grow"):
        raise ValueError(f"init must be 'random', 'dmrg' or 'grow' (got {init!r})")
    if init_params is not None and len(init_params) != n_params:
        raise ValueError(f"init_params has {len(init_params)} values, the circuit {n_params}")

    def sampled_fn(H, s):
        return make_sampled_energy_fn(n_orb, n_aux, n_layers, entangler, H, shots=shots,
                                      seed=s, noise_model=noise_model,
                                      noise_basis=noise_basis)

    def measure(fn, x):
        """Mean and standard error of eval_repeats independent shot estimates."""
        vals = np.array([fn(x) for _ in range(max(1, eval_repeats))])
        stderr = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else None
        return float(vals.mean()), stderr

    runs = []
    for s in range(seed, seed + n_seeds):
        if init_params is None:
            x0 = np.random.default_rng(s).normal(scale=0.5, size=n_params)
        else:
            x0 = (np.asarray(init_params, dtype=float)
                  + np.random.default_rng(s).normal(scale=init_noise, size=n_params))
        fn = sampled_fn(H_small, s)
        out = optimize(x0, fn, optimizer, options)
        e_final, e_stderr = measure(fn, out["x"])
        runs.append((s, out, e_final, e_stderr, x0, fn))

    best_seed, out, e_final, e_stderr, x0_best, fn_best = min(runs, key=lambda r: r[2])
    e_initial = float(fn_best(x0_best))

    extra = {}
    if n_el is not None:                         # physical energy and electron count
        H_plain = _build(hamiltonian, n_orb, n_orb, 0, model["params"])
        extra["energy_without_penalty"] = measure(sampled_fn(H_plain, best_seed), out["x"])[0]
        extra["n_electrons_vqe"] = measure(
            sampled_fn(number_operator(n_orb, n_orb), best_seed), out["x"])[0]
    if noise_model is not None:
        from qcmps_iontrap import noisy_gate_counts
        counts = noisy_gate_counts(n_orb, n_aux, n_layers, entangler, noise_basis)
        extra.update(n_gates_2q=counts["n_2q"], n_gates_1q=counts["n_1q"])

    result = {
        "hamiltonian": hamiltonian,
        "model_params": model["params"],
        "n_orb": n_orb,
        "n_aux": n_aux,
        "n_layers": n_layers,
        "entangler": entangler,
        "optimizer": optimizer,
        "optimizer_options": options,
        "shots": shots,
        "noisy": noise_model is not None,
        "bond_dim": 2 ** n_aux,
        "n_qubits": n_orb + n_aux,
        "n_qubits_hardware": 1 + n_aux,
        "n_params": n_params,
        "initial_energy": e_initial,
        "vqe_energy": e_final,
        "vqe_energy_stderr": e_stderr,
        "exact_energy": exact,
        "n_electrons": n_el,
        "particle_penalty": model["penalty"],
        "init": init,
        **{f"init_{k}": v for k, v in init_info.items()},
        "product_energy": (product_state_energy(n_orb, **model["params"])
                           if hamiltonian == "tfim" else None),
        "error": e_final - exact,
        "converged": out["converged"],
        "n_iter": out["n_iter"],
        "n_evaluations": len(out["history"]),
        "message": out["message"],
        "seed": best_seed,
        "seed_errors": [e - exact for _, _, e, _, _, _ in runs],
        "history": out["history"],
        "params": out["x"],
        **extra,
    }

    if verbose:
        print(f"{hamiltonian}  {entangler}  {optimizer} (shots={shots}"
              f"{', noisy' if noise_model is not None else ''}, init {init})  N_orb={n_orb} "
              f"N_aux={n_aux} (D={result['bond_dim']}) N_layers={n_layers}  ->  "
              f"hardware qubits={1 + n_aux}, params={n_params}")
        if n_seeds > 1:
            print(f"  errors per seed: "
                  + "  ".join(f"{e:.1e}" for e in result["seed_errors"]))
            print(f"  best seed:      {best_seed}")
        print(f"  initial energy: {e_initial:.6f}")
        print(f"  VQE energy:     {e_final:.6f}"
              + (f" +- {e_stderr:.1e}" if e_stderr is not None else ""))
        print(f"  exact energy:   {exact:.6f}"
              + (f"   ({n_el} electrons)" if use_sector else ""))
        if result["product_energy"] is not None:
            print(f"  product state:  {result['product_energy']:.6f}")
        if n_el is not None:
            print(f"  <H> = {extra['energy_without_penalty']:.6f},  "
                  f"<N> = {extra['n_electrons_vqe']:.4f}")
        print(f"  error:          {result['error']:.2e}")
        if noise_model is not None:
            print(f"  compiled to:    {extra['n_gates_2q']} two-qubit "
                  f"+ {extra['n_gates_1q']} single-qubit gates")
        print(f"  iterations:     {result['n_iter']}, "
              f"{result['n_evaluations']} evaluations ({result['message']})")

    return result


if __name__ == "__main__":
    # Quick test; the real sweeps are in qcmps_sweeps.py
    from qcmps_iontrap import ion_trap_noise_model

    kwargs = {"n_orb": 7, "n_aux": 1, "n_layers": 1, "hamiltonian": "tfim",
              "n_seeds": 1, "maxiter": 100, "shots": 2048}
    run_experiment(**kwargs)                                        # no noise
    run_experiment(**kwargs, noise_model=ion_trap_noise_model())    # ion-trap noise