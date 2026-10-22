"""
Hamiltonians used to test the QCMPS-VQE on small systems.

Every builder returns a qiskit SparsePauliOp on `num_qubits` qubits with
site / spin orbital i on qubit `offset + i`. The same function therefore gives
the Hamiltonian on the orbital qubits alone (offset = 0, used for the exact
reference) and on the whole simulated register (offset = n_aux).

Spin chains (any number of sites n, open boundaries, Pauli matrices):
  tfim               -J sum Z_i Z_{i+1} - g sum X_i                  integrable
  mixed_field_ising  -J sum Z_i Z_{i+1} - g sum X_i - h sum Z_i      not integrable
  heisenberg_xxz      J sum (X X + Y Y + delta Z Z)_{i,i+1}
  j1j2_heisenberg     J1 sum (XX+YY+ZZ)_{i,i+1} + J2 sum (XX+YY+ZZ)_{i,i+2}
                      next-nearest-neighbour, frustrated for J2 > 0
Fermionic models (Jordan-Wigner, one qubit per spin orbital):
  fermi_hubbard       1D Hubbard chain, n/2 sites, half filling
  molecules           h2, h2_stretched, h4, h6 (STO-3G); h2_631g, h2o_631g
                      (6-31G, the systems of MQS's qpubench TN-VQE campaign)

Spin-orbital order of the fermionic models: interleaved by default
(alpha_0, beta_0, alpha_1, beta_1, ...), so both spin orbitals of a spatial
orbital are neighbours in the chain, which is the usual choice for an MPS.
qiskit-nature's own order is blocked (all alpha, then all beta); pass
interleave=False for it. The order changes the qubit layout, not the spectrum.

The fermionic Hamiltonians act on the whole Fock space (any number of
electrons). Their ground state must be taken in the sector with the right
number of electrons, given by fermionic_info / number_operator.
"""

from functools import lru_cache

import numpy as np
from qiskit.quantum_info import SparsePauliOp
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.operators import FermionicOp


# ----------------------------------------------------------------------------
# Spin chains
# ----------------------------------------------------------------------------
def tfim(n_orb: int, num_qubits: int, offset: int = 0, J: float = 1.0, g: float = 1.0):
    """H = -J sum Z_i Z_{i+1} - g sum X_i, orbital i sitting on qubit offset+i."""
    terms = [("ZZ", [offset + i, offset + i + 1], -J) for i in range(n_orb - 1)]
    terms += [("X", [offset + i], -g) for i in range(n_orb)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=num_qubits)


def mixed_field_ising(n_orb: int, num_qubits: int, offset: int = 0,
                      J: float = 1.0, g: float = 1.0, h: float = 0.1):
    """TFIM plus a longitudinal field h: H = -J sum ZZ - g sum X - h sum Z."""
    terms = [("ZZ", [offset + i, offset + i + 1], -J) for i in range(n_orb - 1)]
    terms += [("X", [offset + i], -g) for i in range(n_orb)]
    terms += [("Z", [offset + i], -h) for i in range(n_orb)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=num_qubits)


def heisenberg_xxz(n_orb, num_qubits, offset=0, J=1.0, delta=1.0):
    terms = []
    for i in range(n_orb - 1):
        a, b = offset + i, offset + i + 1
        terms += [("XX", [a, b], J), ("YY", [a, b], J), ("ZZ", [a, b], J * delta)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=num_qubits)


def j1j2_heisenberg(n_orb: int, num_qubits: int, offset: int = 0,
                    J1: float = 1.0, J2: float = 0.3):
    """
    Heisenberg chain with nearest (J1) and next-nearest (J2) couplings.
    Avoid J2 / J1 = 0.5 (Majumdar-Ghosh point): the ground state is then an
    exact product of singlets, which an MPS with D = 2 represents exactly.
    """
    terms = []
    for dist, J in ((1, J1), (2, J2)):
        for i in range(n_orb - dist):
            a, b = offset + i, offset + i + dist
            terms += [("XX", [a, b], J), ("YY", [a, b], J), ("ZZ", [a, b], J)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=num_qubits)


# ----------------------------------------------------------------------------
# Fermionic models: helpers
# ----------------------------------------------------------------------------
def _pauli_chars(pauli):
    """'I', 'X', 'Y' or 'Z' for every qubit (index = qubit) of a qiskit Pauli."""
    return ["Y" if x and z else "X" if x else "Z" if z else "I"
            for x, z in zip(pauli.x, pauli.z)]


def _embed(op: SparsePauliOp, num_qubits: int, offset: int, constant: float = 0.0):
    """Put `op` (qubit i -> qubit offset + i) on a `num_qubits` register, plus a constant."""
    terms = []
    for pauli, coeff in zip(op.paulis, op.coeffs):
        chars = _pauli_chars(pauli)
        idx = [offset + i for i, c in enumerate(chars) if c != "I"]
        label = "".join(c for c in chars if c != "I")
        if not idx:                                    # identity term
            label, idx = "I", [offset]
        terms.append((label, idx, float(np.real(coeff))))
    if constant:
        terms.append(("I", [offset], float(constant)))
    return SparsePauliOp.from_sparse_list(terms, num_qubits=num_qubits).simplify()


def _jordan_wigner(fop: FermionicOp, num_qubits: int, offset: int, constant: float = 0.0):
    return _embed(JordanWignerMapper().map(fop), num_qubits, offset, constant)


def _interleave(fop: FermionicOp, n_spin_orbitals: int) -> FermionicOp:
    """Blocked order (alpha_0..alpha_{n-1}, beta_0..) -> (alpha_0, beta_0, alpha_1, ...)."""
    n_spatial = n_spin_orbitals // 2
    new_index = [2 * p if p < n_spatial else 2 * (p - n_spatial) + 1
                 for p in range(n_spin_orbitals)]
    terms = {}
    for label, coeff in fop.items():
        key = " ".join(f"{t[0]}_{new_index[int(t[2:])]}" for t in label.split())
        terms[key] = terms.get(key, 0.0) + coeff
    return FermionicOp(terms, num_spin_orbitals=n_spin_orbitals)


def number_operator(n_orb: int, num_qubits: int, offset: int = 0):
    """Electron number N = sum_i (I - Z_i) / 2 over the spin-orbital qubits."""
    terms = [("I", [offset], n_orb / 2)]
    terms += [("Z", [offset + i], -0.5) for i in range(n_orb)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=num_qubits).simplify()


# ----------------------------------------------------------------------------
# Fermi-Hubbard chain
# ----------------------------------------------------------------------------
def fermi_hubbard(n_orb: int, num_qubits: int, offset: int = 0,
                  t: float = 1.0, U: float = 4.0):
    """
    1D Hubbard chain with n_orb / 2 sites (n_orb spin orbitals, interleaved):
        H = -t sum_{i,s} (c+_{i,s} c_{i+1,s} + h.c.) + U sum_i (n_up - 1/2)(n_dn - 1/2)
    The particle-hole symmetric form puts the ground state at half filling
    (n_orb / 2 electrons).
    """
    if n_orb % 2:
        raise ValueError(f"fermi_hubbard needs an even number of spin orbitals (got {n_orb})")
    n_sites = n_orb // 2
    terms = {}

    def add(label, value):
        terms[label] = terms.get(label, 0.0) + value

    for i in range(n_sites - 1):
        for s in (0, 1):
            a, b = 2 * i + s, 2 * (i + 1) + s
            add(f"+_{a} -_{b}", -t)
            add(f"+_{b} -_{a}", -t)
    for i in range(n_sites):
        up, dn = 2 * i, 2 * i + 1
        add(f"+_{up} -_{up} +_{dn} -_{dn}", U)
        add(f"+_{up} -_{up}", -U / 2)
        add(f"+_{dn} -_{dn}", -U / 2)
    fop = FermionicOp(terms, num_spin_orbitals=n_orb)
    return _jordan_wigner(fop, num_qubits, offset, constant=n_sites * U / 4)


# ----------------------------------------------------------------------------
# Molecules (PySCF, STO-3G)
# ----------------------------------------------------------------------------
def _chain(n_atoms: int, d: float) -> str:
    return "; ".join(f"H 0 0 {i * d}" for i in range(n_atoms))


_WATER = "O 0 0 0; H 0 0.75695 0.58588; H 0 -0.75695 0.58588"

MOLECULES = {   # name: (geometry [angstrom], spin orbitals, electrons, basis, active space)
    # spin orbitals / electrons are those of the active space when there is one;
    # active space = (active electrons, active spatial orbitals), None = all orbitals
    "h2":           ("H 0 0 0; H 0 0 0.735", 4, 2, "sto3g", None),
    "h2_stretched": ("H 0 0 0; H 0 0 2.0", 4, 2, "sto3g", None),   # strongly correlated
    "h4":           (_chain(4, 2.0), 8, 4, "sto3g", None),
    "h6":           (_chain(6, 2.0), 12, 6, "sto3g", None),
    # the systems of MQS's qpubench campaign (data/benchmarks/ibm_tn-vqe_qesem),
    # same geometry, basis and active space, Jordan-Wigner -> 8 qubits each
    "h2_631g":      ("H 0 0 0; H 0 0 0.74144", 8, 2, "6-31g", None),
    "h2o_631g":     (_WATER, 8, 4, "6-31g", (4, 4)),                 # valence CAS(4e, 4o)
}


@lru_cache(maxsize=None)
def _molecular_data(atom: str, basis: str = "sto3g", active=None):
    """
    (electronic FermionicOp, spin orbitals, electrons, constant energy); cached.
    active = (electrons, spatial orbitals) keeps only that active space
    (qiskit-nature ActiveSpaceTransformer, orbitals around the Fermi level);
    the constant then includes the energy of the frozen core.
    """
    problem = PySCFDriver(atom=atom, basis=basis).run()
    if active is not None:
        from qiskit_nature.second_q.transformers import ActiveSpaceTransformer
        problem = ActiveSpaceTransformer(num_electrons=active[0],
                                         num_spatial_orbitals=active[1]).transform(problem)
    constant = float(sum(np.real(v) for v in problem.hamiltonian.constants.values()))
    return (problem.hamiltonian.second_q_op(), problem.num_spin_orbitals,
            int(sum(problem.num_particles)), constant)


def molecule_from_atom(atom: str, num_qubits: int | None = None, offset: int = 0,
                       interleave: bool = True, basis: str = "sto3g", active=None):
    """Qubit Hamiltonian (Jordan-Wigner, + constant energies) of any PySCF geometry."""
    fop, n_so, _, constant = _molecular_data(atom, basis, active)
    if interleave:
        fop = _interleave(fop, n_so)
    return _jordan_wigner(fop, num_qubits or n_so, offset, constant=constant)


def molecule_hamiltonian(name: str, num_qubits: int | None = None, offset: int = 0,
                         interleave: bool = True):
    """Qubit Hamiltonian of one of the MOLECULES."""
    atom, _, _, basis, active = MOLECULES[name]
    return molecule_from_atom(atom, num_qubits, offset, interleave, basis, active)


def h2_hamiltonian(bond_length: float = 0.735, num_qubits: int = 4, offset: int = 0,
                   interleave: bool = True):
    return molecule_from_atom(f"H 0 0 0; H 0 0 {bond_length}", num_qubits, offset, interleave)


def h4_hamiltonian(distance: float = 2.0, num_qubits: int = 8, offset: int = 0,
                   interleave: bool = True):
    return molecule_from_atom(_chain(4, distance), num_qubits, offset, interleave)
