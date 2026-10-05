"""
Simple variational QCMPS ansatz (after Fan et al., arXiv:2301.06376) + a toy VQE.

Structure
---------
* One block per orbital (N blocks), each with its OWN parameters.
* A block acts on 1 "physical" qubit (the orbital) + n_aux auxiliary qubits.
  The aux register is shared by all blocks and carries the bond information.
  Bond dimension D = 2**n_aux; the paper's N_q = n_aux + 1.
* A block = single-qubit RY/RZ layer, then n_layers x [AU entangling layer
  + single-qubit RY/RZ layer].
  AU = a 3-parameter controlled-U on every qubit pair (all-to-all).

Energy evaluation
-----------------
The sequential circuit reuses one physical qubit (measure + reset). For an exact
energy on a simulator we use the equivalent version where each orbital gets its
own fresh physical qubit and nothing is reset (deferred-measurement principle).
Total qubits: N + n_aux. Operators act on the N orbital qubits only; the aux
register is never measured.

Qubit layout in the simulated circuit: aux = 0..n_aux-1, orbital k = n_aux + k.
"""

from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector, SparsePauliOp


# ----------------------------------------------------------------------------
# Ansatz
# ----------------------------------------------------------------------------
def params_per_block(n_q: int, n_layers: int) -> int:
    """n_q = qubits per block = 1 + n_aux."""
    n_pairs = n_q * (n_q - 1) // 2
    return 2 * n_q + n_layers * (3 * n_pairs + 2 * n_q)


def apply_block(qc: QuantumCircuit, qubits, params, n_layers: int):
    """Apply one AU block on `qubits`, consuming `params` in order."""
    """Maybe we could consider using LU because the super conducting computer that we are 
    going to use can only apply entangled gates to neighbouring qubits"""
    p = iter(params)
    for q in qubits:                       # initial single-qubit layer
        qc.ry(next(p), q)
        qc.rz(next(p), q)
    for _ in range(n_layers):
        for a, b in combinations(qubits, 2):   # AU: all pairs, 3-param CU
        #for a in range(len(qubits) - 1):   # LU: neighbouring pairs, 3-param CU
            #b = a + 1
            qc.cu(next(p), next(p), next(p), 0.0, a, b)
        for q in qubits:
            qc.ry(next(p), q)
            qc.rz(next(p), q)
    leftover = sum(1 for _ in p)
    assert leftover == 0, f"{leftover} unused parameters"


def build_ansatz(n_orb: int, n_aux: int, n_layers: int, barriers: bool = False):
    """
    Fresh-qubit-per-orbital version (no reset) for exact simulation.
    barriers=True inserts a labelled barrier before each block, only to make
    drawings readable; it does not change the state.
    """
    aux = QuantumRegister(n_aux, "aux")
    orb = QuantumRegister(n_orb, "orb")
    qc = QuantumCircuit(aux, orb)

    per = params_per_block(1 + n_aux, n_layers)
    theta = ParameterVector("t", n_orb * per)
    for k in range(n_orb):
        qubits = [orb[k]] + list(aux)
        if barriers:
            qc.barrier(label=f"block {k}")
        apply_block(qc, qubits, theta[k * per:(k + 1) * per], n_layers)
    return qc, theta


def draw_circuit(n_orb: int, n_aux: int, n_layers: int, params=None,
                 filename: str | None = None, fold: int = 120):
    """
    Print the ansatz as text and, if `filename` is given, save it as an image.

    params=None draws the symbolic circuit (t[0], t[1], ...); pass the
    optimized parameters (run_experiment(...)["params"]) to see the values.
    The image needs `pip install pylatexenc`; without it only the text is
    printed. Keep the sizes small: the drawing grows with every gate.
    """
    qc, theta = build_ansatz(n_orb, n_aux, n_layers, barriers=True)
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


def build_sequential_circuit(n_orb: int, n_aux: int, n_layers: int, x):
    """
    The real qubit-efficient circuit: 1 + n_aux qubits, measure + reset the
    physical qubit after every block. Z-basis sampling only. `x` = numeric
    parameters, same ordering as in build_ansatz.
    """
    q = QuantumRegister(1 + n_aux, "q")
    cr = ClassicalRegister(n_orb, "orb")
    qc = QuantumCircuit(q, cr)

    per = params_per_block(1 + n_aux, n_layers)
    for k in range(n_orb):
        apply_block(qc, list(q), x[k * per:(k + 1) * per], n_layers)
        qc.measure(q[0], cr[k])
        if k < n_orb - 1:
            qc.reset(q[0])
    return qc


# ----------------------------------------------------------------------------
# Toy Hamiltonian + VQE
# ----------------------------------------------------------------------------
def tfim(n_orb: int, num_qubits: int, offset: int = 0, J: float = 1.0, g: float = 1.0):
    """H = -J sum Z_i Z_{i+1} - g sum X_i, orbital i sitting on qubit offset+i."""
    terms = [("ZZ", [offset + i, offset + i + 1], -J) for i in range(n_orb - 1)]
    terms += [("X", [offset + i], -g) for i in range(n_orb)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=num_qubits)


def make_energy_fn(qc, theta, H):
    def energy(x):
        bound = qc.assign_parameters(dict(zip(theta, x)))
        return float(np.real(Statevector(bound).expectation_value(H)))
    return energy


# ----------------------------------------------------------------------------
# Analytic gradient (adjoint method)
# ----------------------------------------------------------------------------
# Exact dE/dtheta for every parameter at the cost of ~3 statevector passes,
# instead of ~n_params passes for finite differences. Only supports the gates
# the ansatzes use: ry, rz, u, cu.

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
    Same energy as make_energy_fn, plus the exact gradient.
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
# Single experiment, parameterized by problem size
# ----------------------------------------------------------------------------

def run_experiment(n_orb: int, n_aux: int, n_layers: int,
                    J: float = 1.0, g: float = 1.0,
                    seed: int = 0, n_seeds: int = 1, maxiter: int = 2000,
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
    qc, theta = build_ansatz(n_orb, n_aux, n_layers)
    n_params = len(theta)

    H_full = tfim(n_orb, num_qubits=qc.num_qubits, offset=n_aux, J=J, g=g)
    H_small = tfim(n_orb, num_qubits=n_orb, J=J, g=g)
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
        print(f"N_orb={n_orb} N_aux={n_aux} (D={result['bond_dim']}) "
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


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------

INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]   # categorical slots 1-3


def _style(ax, xlabel, ylabel, title):
    ax.set_yscale("log")
    ax.set_xlabel(xlabel, color=INK_MUTED)
    ax.set_ylabel(ylabel, color=INK_MUTED)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, length=0)


def _error_panel(ax, results, x_key, xlabel, title):
    xs = [r[x_key] for r in results]
    for x, r in zip(xs, results):             # every seed, to show local minima
        ax.scatter([x] * len(r["seed_errors"]), r["seed_errors"], s=28,
                   color="none", edgecolor=INK_MUTED, linewidth=1, zorder=2)
    ax.plot(xs, [r["error"] for r in results], color=SERIES[0],
            linewidth=2, marker="o", markersize=7, zorder=3)
    ax.set_xticks(xs)
    _style(ax, xlabel, "energy error (VQE − exact)", title)


def plot_results(bond_sweep, size_sweep, path="vqe_results.png"):
    """
    One figure, three panels:
      1. error vs bond dimension D (fixed n_orb)
      2. error vs number of orbitals (fixed D)
      3. convergence (error per iteration) of the best seed in the D sweep
    Grey circles are the individual seeds.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), facecolor="#fcfcfb")
    for ax in axes:
        ax.set_facecolor("#fcfcfb")

    n_orb = bond_sweep[0]["n_orb"]
    _error_panel(axes[0], bond_sweep, "bond_dim", "bond dimension D",
                 f"Error vs D  (N_orb = {n_orb})")
    D = size_sweep[0]["bond_dim"]
    _error_panel(axes[1], size_sweep, "n_orb", "number of orbitals N_orb",
                 f"Error vs size  (D = {D})")

    ax = axes[2]
    for color, r in zip(SERIES, bond_sweep):
        err = np.array(r["history"]) - r["exact_energy"]
        ax.plot(np.arange(len(err)), err, color=color, linewidth=2,
                label=f"D = {r['bond_dim']}")
        ax.annotate(f"D = {r['bond_dim']}", (len(err) - 1, err[-1]),
                    xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    _style(ax, "iteration", "energy error (VQE − exact)",
           f"Convergence of the best seed  (N_orb = {n_orb})")
    ax.legend(frameon=False, labelcolor=INK)

    fig.legend(handles=[
        Line2D([], [], color=SERIES[0], linewidth=2, marker="o", markersize=7,
               label="best seed"),
        Line2D([], [], color="none", marker="o", markersize=6,
               markeredgecolor=INK_MUTED, label="each seed"),
    ], loc="upper center", ncol=2, frameon=False, labelcolor=INK,
        bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_layer_sweep(results, best_mps_error=None, path="vqe_layers.png"):
    """
    Error vs number of layers, one line per bond dimension D (all `results`
    for the same n_orb). Hollow circles are the individual seeds.
    best_mps_error = {D: best possible MPS error} (e.g. from best_mps_energy)
    is drawn as a dashed line in the colour of that D: the floor the circuit
    could reach with enough layers. A best MPS that is exact (error ~ 0) has
    no line, since 0 does not fit on a log axis.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    floor = 1e-12   # keep values that are numerically ~0 on the log axis
    dims = sorted({r["bond_dim"] for r in results})
    best_mps_error = best_mps_error or {}

    # end labels in one column right of the last layer, stacked top to bottom
    # at least `gap` decades apart so close values don't overlap
    gap = 0.3
    ends = {D: max(max((r for r in results if r["bond_dim"] == D),
                       key=lambda r: r["n_layers"])["error"], floor)
            for D in dims}
    label_y, prev = {}, np.inf
    for D in sorted(dims, key=lambda D: -ends[D]):
        prev = min(np.log10(ends[D]), prev - gap)
        label_y[D] = 10 ** prev

    fig, ax = plt.subplots(figsize=(8, 5.4), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    handles = []
    for i, (color, D) in enumerate(zip(SERIES, dims)):
        rs = sorted((r for r in results if r["bond_dim"] == D),
                    key=lambda r: r["n_layers"])
        xs = np.array([r["n_layers"] for r in rs]) + 0.08 * (i - 1)  # small offset per D
        for x, r in zip(xs, rs):
            ax.scatter([x] * len(r["seed_errors"]),
                       np.maximum(r["seed_errors"], floor), s=28,
                       color="none", edgecolor=color, linewidth=1, zorder=2)
        best = np.maximum([r["error"] for r in rs], floor)
        ax.plot(xs, best, color=color, linewidth=2, marker="o", markersize=7,
                zorder=3)
        ax.text(max(r["n_layers"] for r in results) + 0.2, label_y[D],
                f"D = {D}", va="center", fontsize=9, color=INK)
        label = f"D = {D}"
        ref = best_mps_error.get(D)
        if ref is not None and ref > floor:
            ax.hlines(ref, min(r["n_layers"] for r in results) - 0.4,
                      max(r["n_layers"] for r in results) + 0.15,
                      color=color, linewidth=1.5, linestyle="--", zorder=1)
        elif ref is not None:
            label += "  (best MPS is exact)"
        handles.append(Line2D([], [], color=color, linewidth=2, marker="o",
                              markersize=7, label=label))

    handles += [
        Line2D([], [], color="none", marker="o", markersize=6,
               markeredgecolor=INK_MUTED, label="each seed"),
        Line2D([], [], color=INK_MUTED, linewidth=1.5, linestyle="--",
               label="best possible MPS with that D (DMRG)"),
    ]
    layers = sorted({r["n_layers"] for r in results})
    ax.set_xticks(layers)
    ax.set_xlim(layers[0] - 0.4, layers[-1] + 0.6)
    entangler = results[0].get("entangler")
    _style(ax, "number of layers N_layers", "energy error (VQE − exact)",
           f"Error vs number of layers  (N_orb = {results[0]['n_orb']}"
           + (f", {entangler})" if entangler else ")"))
    ax.legend(handles=handles, frameon=False, labelcolor=INK, fontsize=9,
              loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    N_SEEDS = 5

    # Small instance of the ansatz used in the sweeps, to see its structure
    print("--- Ansatz structure (N_orb=2, N_aux=1, N_layers=2) ---")
    draw_circuit(n_orb=2, n_aux=1, n_layers=1, filename="ansatz_circuit.png")
    print()

    '''
    # Single run, same as before
    run_experiment(n_orb=4, n_aux=1, n_layers=1)

    print("\n--- Sweep over bond dimension (n_aux) at fixed problem size ---")
    bond_sweep = []
    for n_aux in [1, 2, 3]:
        bond_sweep.append(run_experiment(n_orb=6, n_aux=n_aux, n_layers=2,
                                         n_seeds=N_SEEDS))
        print()

    print("--- Sweep over problem size (n_orb) at fixed bond dimension ---")
    size_sweep = []
    for n_orb in [2, 4, 6]:
        size_sweep.append(run_experiment(n_orb=n_orb, n_aux=1, n_layers=2,
                                         n_seeds=N_SEEDS))
        print()

    print(f"plots saved to {plot_results(bond_sweep, size_sweep)}")
'''