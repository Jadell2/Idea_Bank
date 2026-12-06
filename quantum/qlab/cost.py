"""Resource metrics for a circuit. Lower is better for every metric."""
from __future__ import annotations

from .ir import Circuit

T_LIKE = {"t", "tdg"}
TWO_Q = {"cx", "cz", "swap"}


def depth(circ: Circuit) -> int:
    level = [0] * circ.n_qubits
    for g in circ.gates:
        d = max(level[q] for q in g.qubits) + 1
        for q in g.qubits:
            level[q] = d
    return max(level, default=0)


def metrics(circ: Circuit) -> dict[str, int]:
    names = [g.name for g in circ.gates]
    gates = len(names)
    used = len({q for g in circ.gates for q in g.qubits}) or 0
    return {
        "qubits": circ.n_qubits,
        "qubits_used": used,
        "gates": gates,
        "depth": depth(circ),
        "cx_count": sum(n in TWO_Q for n in names),
        "t_count": sum(n in T_LIKE for n in names),
        "multi_controlled": sum(n in {"ccx", "ccz", "cswap"} for n in names),
        "qubits_x_gates": circ.n_qubits * gates,
    }
