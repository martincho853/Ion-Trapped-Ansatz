import numpy as np

def ghz(n):
    psi = np.zeros(2**n, dtype=complex)
    psi[0] = psi[-1] = 1 / np.sqrt(2)
    return psi

def w_state(n):
    psi = np.zeros(2**n, dtype=complex)
    for i in range(n):
        psi[1 << i] = 1 / np.sqrt(n)
    return psi

def random_state(n, seed=0):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return psi / np.linalg.norm(psi)

def tfim_ground_state(n, g=1.0):
    """Ground state of H = -sum Z_i Z_{i+1} - g sum X_i (open chain)."""
    X = np.array([[0, 1], [1, 0]]); Z = np.diag([1.0, -1.0]); I = np.eye(2)

    def op(o, i):
        out = np.array([[1.0]])
        for j in range(n):
            out = np.kron(out, o if j == i else I)
        return out

    H = sum(-op(Z, i) @ op(Z, i + 1) for i in range(n - 1))
    H = H + sum(-g * op(X, i) for i in range(n))
    _, vecs = np.linalg.eigh(H)
    return vecs[:, 0].astype(complex)