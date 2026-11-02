"""
Exact statevector energy and gradient of the ansatz (adjoint method).

Moved out of qcmps_core.py, which now only works with shots. It is still
needed by qcmps_init, whose classical fit of the circuit to a target state
uses make_energy_and_grad_fn. In qcmps_init change the import to
    from qcmps_core import apply_block, best_mps_for, build_ansatz, params_per_block
    from qcmps_exact import make_energy_and_grad_fn
"""

import numpy as np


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


def make_energy_and_grad_fn(qc, theta, H, psi0=None, n_spectator: int = 0):
    """
    Returns f(x) -> (E, dE/dx) for scipy.optimize.minimize(..., jac=True);
    f.energy(x) gives the energy alone (one forward pass, no gradient).
    H: a SparsePauliOp, or directly a (dense or sparse) matrix in qiskit
    qubit order. psi0: initial statevector (qiskit order); default |0...0>.
    n_spectator: H acts only on the qubits above the first n_spectator ones
    and is given on those qubits alone (e.g. the orbital Hamiltonian, with
    the n_aux aux qubits as spectators), i.e. the full operator is H x I.
    Much less memory than building H on the whole register.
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

    def apply_H(psi):
        # rows = the qubits H acts on (high bits), columns = spectators (low bits)
        return (H_mat @ psi.reshape(-1, 2 ** n_spectator)).reshape([2] * n)

    def values(x):
        return [[x[i] if i >= 0 else c for i, c in zip(idx, const)]
                for _, _, idx, const in program]

    def forward(vals):
        psi = psi_init
        for (name, axes, _, _), v in zip(program, vals):
            psi = _apply(_gate(name, v), psi, axes)
        return psi

    def energy(x):
        psi = forward(values(x))
        return float(np.real(np.vdot(psi, apply_H(psi))))

    def energy_and_grad(x):
        vals = values(x)
        psi = forward(vals)
        lam = apply_H(psi)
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

    energy_and_grad.energy = energy
    return energy_and_grad
