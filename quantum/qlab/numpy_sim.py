"""Pure-NumPy statevector / unitary simulator with fully explicit linear algebra.

Every gate is written as a sum of Kronecker products of 2x2 matrices:

    G = sum_k  c_k * (A_k^(0) (x) A_k^(1) (x) ... (x) A_k^(n-1))

e.g. CNOT(c, t) = |0><0|_c (x) I_t  +  |1><1|_c (x) X_t

and the full 2**n x 2**n operator is built with np.kron. That is the most
transparent form (you can print every matrix), but it costs O(4**n) memory per
gate, so `method="kron"` is meant for n <= ~12. `method="tensor"` applies the same
2x2 factors by reshaping the statevector into an n-axis tensor and uses
O(2**n) memory, which reaches ~25-28 qubits on a laptop (16 bytes per amplitude:
28 qubits = 4 GiB).

Convention: qubit 0 is the most significant bit, |q0 q1 ... q_{n-1}>.
"""
from __future__ import annotations

from functools import reduce

import numpy as np

from .ir import Circuit, Gate

# ---------------------------------------------------------------- 2x2 building blocks
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S = np.diag([1, 1j]).astype(complex)
T = np.diag([1, np.exp(1j * np.pi / 4)]).astype(complex)
SX = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex) / 2
P0 = np.array([[1, 0], [0, 0]], dtype=complex)  # |0><0|
P1 = np.array([[0, 0], [0, 1]], dtype=complex)  # |1><1|


def rx(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(theta: float) -> np.ndarray:
    return np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2)]).astype(complex)


def phase(theta: float) -> np.ndarray:
    return np.diag([1, np.exp(1j * theta)]).astype(complex)


SINGLE = {"i": I2, "x": X, "y": Y, "z": Z, "h": H, "s": S, "sdg": S.conj().T,
          "t": T, "tdg": T.conj().T, "sx": SX}
ROT = {"rx": rx, "ry": ry, "rz": rz, "p": phase}


# ---------------------------------------------------------------- gates as Kronecker-sum terms
Term = tuple[complex, dict[int, np.ndarray]]  # coefficient, {qubit: 2x2 factor}


def gate_terms(g: Gate) -> list[Term]:
    """Decompose a gate into a sum of tensor-product terms (identity elsewhere)."""
    q = g.qubits
    if g.name in SINGLE:
        return [(1, {q[0]: SINGLE[g.name]})]
    if g.name in ROT:
        return [(1, {q[0]: ROT[g.name](g.params[0])})]
    if g.name == "cx":
        return [(1, {q[0]: P0}), (1, {q[0]: P1, q[1]: X})]
    if g.name == "cz":
        return [(1, {q[0]: P0}), (1, {q[0]: P1, q[1]: Z})]
    if g.name == "swap":  # SWAP = (II + XX + YY + ZZ) / 2
        return [(0.5, {}), (0.5, {q[0]: X, q[1]: X}),
                (0.5, {q[0]: Y, q[1]: Y}), (0.5, {q[0]: Z, q[1]: Z})]
    if g.name in ("ccx", "ccz"):
        target_op = X if g.name == "ccx" else Z
        return [(1, {q[0]: P0}), (1, {q[0]: P1, q[1]: P0}),
                (1, {q[0]: P1, q[1]: P1, q[2]: target_op})]
    if g.name == "cswap":
        c, a, b = q
        return [(1, {c: P0})] + [(coef, {c: P1, **f}) for coef, f in
                                  gate_terms(Gate("swap", (a, b)))]
    raise ValueError(f"no matrix for gate {g.name!r}")


def gate_matrix(g: Gate, n: int) -> np.ndarray:
    """Full 2**n x 2**n operator for one gate, built explicitly with np.kron."""
    out = np.zeros((2**n, 2**n), dtype=complex)
    for coef, factors in gate_terms(g):
        out += coef * reduce(np.kron, [factors.get(k, I2) for k in range(n)])
    return out


# ---------------------------------------------------------------- simulation
def basis_state(index: int, n: int) -> np.ndarray:
    psi = np.zeros(2**n, dtype=complex)
    psi[index] = 1
    return psi


def _apply_tensor(psi: np.ndarray, g: Gate, n: int) -> np.ndarray:
    """Apply a gate by acting on the n-axis tensor view (O(2**n) memory)."""
    psi_t = psi.reshape([2] * n)
    out = np.zeros_like(psi_t)
    for coef, factors in gate_terms(g):
        term = psi_t
        for k, m in factors.items():
            # contract the 2x2 factor with axis k, then move the new axis back to k
            term = np.moveaxis(np.tensordot(m, term, axes=([1], [k])), 0, k)
        out = out + coef * term
    return out.reshape(-1)


def statevector(circ: Circuit, initial: np.ndarray | int = 0, method: str = "tensor") -> np.ndarray:
    n = circ.n_qubits
    psi = basis_state(initial, n) if isinstance(initial, (int, np.integer)) else np.asarray(initial, complex)
    for g in circ.gates:
        psi = gate_matrix(g, n) @ psi if method == "kron" else _apply_tensor(psi, g, n)
    return psi


def unitary(circ: Circuit, method: str = "kron") -> np.ndarray:
    """Full circuit unitary U = G_m ... G_2 G_1 (later gates multiply on the left)."""
    n = circ.n_qubits
    if method == "kron":
        U = np.eye(2**n, dtype=complex)
        for g in circ.gates:
            U = gate_matrix(g, n) @ U
        return U
    # column-by-column with the tensor method (lower peak memory per gate)
    return np.column_stack([statevector(circ, basis_state(i, n)) for i in range(2**n)])


def probabilities(psi: np.ndarray) -> np.ndarray:
    return np.abs(psi) ** 2


def sample_counts(psi: np.ndarray, shots: int, seed: int | None = None) -> dict[str, int]:
    """Born-rule sampling of computational-basis outcomes (bitstrings q0 q1 ...)."""
    n = int(np.log2(len(psi)))
    p = probabilities(psi)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(psi), size=shots, p=p / p.sum())
    vals, cnt = np.unique(idx, return_counts=True)
    return {format(int(v), f"0{n}b"): int(c) for v, c in zip(vals, cnt)}


def memory_estimate_bytes(n_qubits: int, kind: str = "statevector") -> int:
    """complex128 = 16 bytes per entry."""
    return 16 * (2**n_qubits if kind == "statevector" else 4**n_qubits)
