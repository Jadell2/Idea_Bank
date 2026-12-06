"""Plain-language circuit specs for the closed-loop optimizer.

A spec states WHAT the circuit must do (input -> output behaviour), never which
gates to use. The checker compares any candidate against `target_columns`.

Wires 0..n_io-1 are the logical I/O register. A candidate may declare more
qubits than n_io (up to max_qubits); the extra wires are ancillas that start in
|0> and MUST be returned to |0> (clean ancillas), otherwise the candidate fails.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

CLIFFORD_T = {"h", "s", "sdg", "t", "tdg", "x", "y", "z", "cx", "cz"}
REVERSIBLE = {"x", "cx", "ccx", "swap"}


@dataclass
class Spec:
    name: str
    description: str               # plain-language behaviour, shown to the proposer
    n_io: int
    max_qubits: int
    allowed_gates: set[str]
    kind: str                      # "map": basis input -> output column; "state": prep from |0..0>
    target: Callable[[int], np.ndarray]  # io-input index -> expected io output vector
    fixed_zero_inputs: tuple[int, ...] = ()  # io wires guaranteed |0> on input
    phase_mode: str = "global"     # "global" | "relative" (per-input phase allowed; basis-vector targets only)
    metric: str = "qubits_x_gates"
    tiebreak: tuple[str, ...] = ("gates", "cx_count", "depth")
    gate_weights: dict[str, float] = field(default_factory=dict)
    baseline: dict | None = None   # a known-correct textbook circuit (JSON form)

    def allowed_inputs(self) -> list[int]:
        if self.kind == "state":
            return [0]
        n = self.n_io
        return [x for x in range(2**n)
                if all(not (x >> (n - 1 - w)) & 1 for w in self.fixed_zero_inputs)]


# ------------------------------------------------------------------ helpers
def _basis(index: int, n: int) -> np.ndarray:
    v = np.zeros(2**n, dtype=complex)
    v[index] = 1
    return v


def _bits(x: int, n: int) -> list[int]:
    return [(x >> (n - 1 - k)) & 1 for k in range(n)]


def _from_bits(bits: list[int]) -> int:
    out = 0
    for b in bits:
        out = (out << 1) | b
    return out


def classical(fn: Callable[[list[int]], list[int]], n: int) -> Callable[[int], np.ndarray]:
    return lambda x: _basis(_from_bits(fn(_bits(x, n))), n)


# ------------------------------------------------------------------ specs
def _toffoli(b):  # a, b, t -> a, b, t xor (a and b)
    return [b[0], b[1], b[2] ^ (b[0] & b[1])]


def _full_adder(b):  # a, b, cin, 0 -> a, b, sum, carry
    a, bb, c, _ = b
    return [a, bb, a ^ bb ^ c, (a & bb) | (a & c) | (bb & c)]


def _ghz(n):
    def target(_x):
        v = np.zeros(2**n, dtype=complex)
        v[0] = v[-1] = 1 / np.sqrt(2)
        return v
    return target


SPECS: dict[str, Spec] = {}


def register(spec: Spec) -> Spec:
    SPECS[spec.name] = spec
    return spec


register(Spec(
    name="toffoli",
    description=(
        "Implement the Toffoli (CCX) gate exactly on wires (a=0, b=1, t=2): "
        "|a,b,t> -> |a, b, t XOR (a AND b)>, exact up to ONE global phase, using only "
        "Clifford+T gates (no ccx). Ancillas allowed but must be returned clean."
    ),
    n_io=3, max_qubits=4, allowed_gates=CLIFFORD_T, kind="map",
    target=classical(_toffoli, 3), metric="qubits_x_gates",
    tiebreak=("t_count", "cx_count", "depth"),
    baseline={"n_qubits": 3, "gates": [
        ["h", 2], ["cx", 1, 2], ["tdg", 2], ["cx", 0, 2], ["t", 2], ["cx", 1, 2],
        ["tdg", 2], ["cx", 0, 2], ["t", 1], ["t", 2], ["h", 2], ["cx", 0, 1],
        ["t", 0], ["tdg", 1], ["cx", 0, 1]]},
))

register(Spec(
    name="toffoli_relphase",
    description=(
        "Implement a RELATIVE-PHASE Toffoli on wires (a=0, b=1, t=2): every basis input "
        "|a,b,t> must map to e^{i phi(a,b,t)} |a, b, t XOR (a AND b)> for some phases phi. "
        "Useful when the gate is later uncomputed (e.g. inside multi-controlled gates). "
        "Allowed: Clifford+T plus ry rotations."
    ),
    n_io=3, max_qubits=3, allowed_gates=CLIFFORD_T | {"ry"}, kind="map",
    target=classical(_toffoli, 3), phase_mode="relative", metric="qubits_x_gates",
    tiebreak=("cx_count", "t_count", "depth"),
    baseline=None,  # filled below: the exact Toffoli is also a valid relative-phase one
))
SPECS["toffoli_relphase"].baseline = SPECS["toffoli"].baseline

register(Spec(
    name="full_adder",
    description=(
        "Reversible 1-bit full adder on wires (a=0, b=1, cin=2, cout=3); cout always starts "
        "at |0>. Map |a, b, cin, 0> -> |a, b, a XOR b XOR cin, MAJ(a,b,cin)>: a and b must be "
        "restored, wire 2 holds the sum, wire 3 the carry. Allowed gates: x, cx, ccx, swap. "
        "Cost weights each ccx as 15 (its Clifford+T size), other gates as 1."
    ),
    n_io=4, max_qubits=5, allowed_gates=REVERSIBLE, kind="map",
    target=classical(_full_adder, 4), fixed_zero_inputs=(3,), metric="weighted_cost",
    gate_weights={"ccx": 15.0}, tiebreak=("gates", "depth"),
    baseline={"n_qubits": 4, "gates": [
        ["ccx", 0, 1, 3], ["ccx", 0, 2, 3], ["ccx", 1, 2, 3], ["cx", 0, 2], ["cx", 1, 2]]},
))

register(Spec(
    name="ghz8",
    description=(
        "Prepare the 8-qubit GHZ state (|00000000> + |11111111>)/sqrt(2) from |00000000>, "
        "exact up to global phase, with minimum circuit DEPTH. Allowed: h, x, cx."
    ),
    n_io=8, max_qubits=8, allowed_gates={"h", "x", "cx"}, kind="state",
    target=_ghz(8), metric="depth", tiebreak=("gates",),
    baseline={"n_qubits": 8, "gates": [["h", 0]] + [["cx", k, k + 1] for k in range(7)]},
))


def _c3x(b):  # c0, c1, c2, t -> c0, c1, c2, t xor (c0 and c1 and c2)
    return [b[0], b[1], b[2], b[3] ^ (b[0] & b[1] & b[2])]


def _toffoli_ct(c0: int, c1: int, t: int) -> list[list]:
    """Textbook exact Toffoli in Clifford+T (15 gates, 7 T, 6 CX)."""
    return [["h", t], ["cx", c1, t], ["tdg", t], ["cx", c0, t], ["t", t], ["cx", c1, t],
            ["tdg", t], ["cx", c0, t], ["t", c1], ["t", t], ["h", t], ["cx", c0, c1],
            ["t", c0], ["tdg", c1], ["cx", c0, c1]]


register(Spec(
    name="c3x",
    description=(
        "Implement a 3-controlled NOT exactly on wires (c0=0, c1=1, c2=2, t=3): "
        "|c0,c1,c2,t> -> |c0, c1, c2, t XOR (c0 AND c1 AND c2)>, exact up to ONE global "
        "phase, using only Clifford+T gates. One ancilla (wire 4) may be used; it starts "
        "in |0> and must end in |0>."
    ),
    n_io=4, max_qubits=5, allowed_gates=CLIFFORD_T, kind="map",
    target=classical(_c3x, 4), metric="qubits_x_gates",
    tiebreak=("t_count", "cx_count", "depth"),
    # compute c0.c1 into the ancilla, Toffoli(anc, c2 -> t), uncompute: 3 exact Toffolis
    baseline={"n_qubits": 5, "gates": _toffoli_ct(0, 1, 4) + _toffoli_ct(4, 2, 3) + _toffoli_ct(0, 1, 4)},
))


# ------------------------------------------------------------------ toy "mining" hash
def toyhash(x: int) -> int:
    """4-bit toy hash: a 2-round Feistel network (bijective, NOT secure).

    Nonce bits x0 x1 | x2 x3 = L | R.  F(a, b) = (a AND b, a XOR b).
      round 1: L ^= F(R)
      round 2: R ^= F(L) ^ 11
      hash   = R || L   (the 'leading bits' a miner cares about are R)
    """
    l0, l1, r0, r1 = (x >> 3) & 1, (x >> 2) & 1, (x >> 1) & 1, x & 1
    l0, l1 = l0 ^ (r0 & r1), l1 ^ (r0 ^ r1)
    r0, r1 = r0 ^ (l0 & l1) ^ 1, r1 ^ (l0 ^ l1) ^ 1
    return (r0 << 3) | (r1 << 2) | (l0 << 1) | l1


def is_winning_nonce(x: int, zero_bits: int = 2) -> bool:
    """Mining rule: the hash must start with `zero_bits` zero bits."""
    return toyhash(x) >> (4 - zero_bits) == 0


def _phase_oracle(pred, n):
    def target(x):
        v = np.zeros(2**n, dtype=complex)
        v[x] = -1 if pred(x) else 1
        return v
    return target


register(Spec(
    name="toyhash_oracle",
    description=(
        "Grover phase oracle for toy proof-of-work on a 4-qubit nonce register (wires 0-3): "
        "|x> -> -|x> if toyhash(x) starts with two zero bits, else |x>, exact up to one global "
        "phase. toyhash is a 2-round Feistel network on L = x0 x1, R = x2 x3 with "
        "F(a, b) = (a AND b, a XOR b): round 1 L ^= F(R); round 2 R ^= F(L) ^ 11; the leading "
        "hash bits are R. Ancillas (wires 4-8) may be used if returned to |0>. Multi-controlled "
        "gates (ccx, ccz) cost 15 each, everything else 1."
    ),
    n_io=4, max_qubits=9, allowed_gates={"x", "h", "z", "cx", "cz", "ccx", "ccz", "swap"}, kind="map",
    target=_phase_oracle(is_winning_nonce, 4), metric="weighted_cost",
    gate_weights={"ccx": 15.0, "ccz": 15.0}, tiebreak=("gates", "depth"),
    # textbook: copy the nonce into a hash register, run both rounds there, kick a
    # phase off a |-> flag qubit, then uncompute everything (9 qubits)
    baseline={"n_qubits": 9, "gates": (
        [["cx", 0, 4], ["cx", 1, 5], ["cx", 2, 6], ["cx", 3, 7],            # copy nonce
         ["ccx", 6, 7, 4], ["cx", 6, 5], ["cx", 7, 5],                      # round 1
         ["ccx", 4, 5, 6], ["cx", 4, 7], ["cx", 5, 7], ["x", 6], ["x", 7],  # round 2
         ["x", 8], ["h", 8],                                                # flag = |->
         ["x", 6], ["x", 7], ["ccx", 6, 7, 8], ["x", 6], ["x", 7],          # R == 00 -> phase
         ["h", 8], ["x", 8],
         ["x", 7], ["x", 6], ["cx", 5, 7], ["cx", 4, 7], ["ccx", 4, 5, 6],  # undo round 2
         ["cx", 7, 5], ["cx", 6, 5], ["ccx", 6, 7, 4],                      # undo round 1
         ["cx", 3, 7], ["cx", 2, 6], ["cx", 1, 5], ["cx", 0, 4]])},         # uncopy
))
