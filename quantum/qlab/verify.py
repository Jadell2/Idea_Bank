"""Deterministic correctness checks. Nothing is 'assumed to work'."""
from __future__ import annotations

import numpy as np

ATOL = 1e-9


def global_phase(a: np.ndarray, b: np.ndarray) -> complex | None:
    """Return phase φ with a ≈ φ·b (|φ|=1), or None if no such phase exists."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    k = int(np.argmax(np.abs(b)))
    if abs(b[k]) < ATOL:
        return None
    ph = a[k] / b[k]
    if abs(abs(ph) - 1) > 1e-7:
        return None
    return ph if np.allclose(a, ph * b, atol=1e-7) else None


def equal_up_to_global_phase(a: np.ndarray, b: np.ndarray) -> bool:
    return global_phase(a, b) is not None


def is_unitary(U: np.ndarray) -> bool:
    return np.allclose(U.conj().T @ U, np.eye(U.shape[0]), atol=1e-8)


def permutation_unitary(f, n_bits: int) -> np.ndarray:
    """Unitary of a reversible classical map f: int -> int on n_bits bits."""
    dim = 2**n_bits
    U = np.zeros((dim, dim), dtype=complex)
    outs = set()
    for x in range(dim):
        y = f(x)
        outs.add(y)
        U[y, x] = 1
    if len(outs) != dim:
        raise ValueError("f is not a bijection, so it is not a unitary")
    return U


def state_fidelity(a: np.ndarray, b: np.ndarray) -> float:
    return float(abs(np.vdot(a, b)) ** 2)
