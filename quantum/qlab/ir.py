"""Framework-neutral circuit IR.

A circuit is an ordered list of gates on `n_qubits` wires. It serialises to JSON
so an LLM (or a human) can propose candidates as plain data:

    {"n_qubits": 3,
     "gates": [["h", 2], ["cx", 1, 2], ["tdg", 2], ["rz", 0.5, 0]]}

Each gate is [name, *params, *qubits]. Parameterised gates (rx, ry, rz, p) take
exactly one angle in radians before their qubit indices.

Qubit-order convention (used everywhere in qlab): qubit 0 is the MOST significant
bit of a basis-state index, i.e. |q0 q1 ... q_{n-1}>. This matches Cirq and
PennyLane. Qiskit is little-endian; the converters account for that.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

# name -> number of qubits it acts on
GATE_ARITY = {
    "i": 1, "x": 1, "y": 1, "z": 1, "h": 1,
    "s": 1, "sdg": 1, "t": 1, "tdg": 1, "sx": 1,
    "rx": 1, "ry": 1, "rz": 1, "p": 1,
    "cx": 2, "cz": 2, "swap": 2,
    "ccx": 3, "ccz": 3, "cswap": 3,
}
PARAM_GATES = {"rx", "ry", "rz", "p"}


@dataclass(frozen=True)
class Gate:
    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()

    def to_list(self) -> list:
        return [self.name, *self.params, *self.qubits]


@dataclass
class Circuit:
    n_qubits: int
    gates: list[Gate] = field(default_factory=list)

    # ---- construction -------------------------------------------------
    def add(self, name: str, *args) -> "Circuit":
        name = name.lower()
        if name not in GATE_ARITY:
            raise ValueError(f"unknown gate {name!r}; allowed: {sorted(GATE_ARITY)}")
        n_par = 1 if name in PARAM_GATES else 0
        params = tuple(float(a) for a in args[:n_par])
        qubits = tuple(int(a) for a in args[n_par:])
        if len(params) != n_par or len(qubits) != GATE_ARITY[name]:
            raise ValueError(
                f"gate {name!r} needs {n_par} param(s) and {GATE_ARITY[name]} qubit(s), got {list(args)}"
            )
        if len(set(qubits)) != len(qubits):
            raise ValueError(f"gate {name!r} repeats a qubit: {qubits}")
        for q in qubits:
            if not 0 <= q < self.n_qubits:
                raise ValueError(f"qubit {q} out of range for {self.n_qubits}-qubit circuit")
        self.gates.append(Gate(name, qubits, params))
        return self

    # ---- (de)serialisation ------------------------------------------------
    @classmethod
    def from_dict(cls, d: dict) -> "Circuit":
        if not isinstance(d, dict) or "n_qubits" not in d or "gates" not in d:
            raise ValueError('circuit JSON must be an object with "n_qubits" and "gates"')
        c = cls(int(d["n_qubits"]))
        for g in d["gates"]:
            if not isinstance(g, list) or not g or not isinstance(g[0], str):
                raise ValueError(f"each gate must be a list like [\"cx\", 0, 1]; got {g!r}")
            c.add(g[0], *g[1:])
        return c

    @classmethod
    def from_json(cls, text: str) -> "Circuit":
        return cls.from_dict(json.loads(text))

    def to_dict(self) -> dict:
        return {"n_qubits": self.n_qubits, "gates": [g.to_list() for g in self.gates]}

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    def __len__(self) -> int:
        return len(self.gates)

    # ---- framework converters -----------------------------------------
    def to_qiskit(self):
        from qiskit import QuantumCircuit

        n = self.n_qubits
        qc = QuantumCircuit(n)
        # Qiskit is little-endian (its qubit n-1 is the MSB of a basis index), so map
        # qlab qubit k -> qiskit qubit n-1-k. Then Operator(qc).data and
        # Statevector(qc).data match qlab's numpy_sim ordering directly.
        m = lambda qs: [n - 1 - q for q in qs]  # noqa: E731
        for g in self.gates:
            qs = m(g.qubits)
            if g.name == "ccz":
                qc.h(qs[2]); qc.ccx(*qs); qc.h(qs[2])  # noqa: E702
            elif g.name == "i":
                qc.id(*qs)
            else:
                getattr(qc, g.name)(*g.params, *qs)
        return qc

    def to_cirq(self):
        import cirq

        q = cirq.LineQubit.range(self.n_qubits)
        table = {
            "i": cirq.I, "x": cirq.X, "y": cirq.Y, "z": cirq.Z, "h": cirq.H,
            "s": cirq.S, "sdg": cirq.S**-1, "t": cirq.T, "tdg": cirq.T**-1,
            "sx": cirq.X**0.5, "cx": cirq.CNOT, "cz": cirq.CZ, "swap": cirq.SWAP,
            "ccx": cirq.CCX, "ccz": cirq.CCZ, "cswap": cirq.CSWAP,
        }
        ops = []
        for g in self.gates:
            qs = [q[i] for i in g.qubits]
            if g.name in ("rx", "ry", "rz"):
                ops.append(getattr(cirq, g.name)(g.params[0]).on(*qs))
            elif g.name == "p":
                ops.append(cirq.ZPowGate(exponent=g.params[0] / 3.141592653589793).on(*qs))
            else:
                ops.append(table[g.name].on(*qs))
        return cirq.Circuit(ops), q

    def pennylane_ops(self):
        """Return a callable that applies the circuit inside a PennyLane QNode."""
        import pennylane as qml

        table = {
            "i": qml.Identity, "x": qml.PauliX, "y": qml.PauliY, "z": qml.PauliZ,
            "h": qml.Hadamard, "s": qml.S, "t": qml.T, "sx": qml.SX,
            "cx": qml.CNOT, "cz": qml.CZ, "swap": qml.SWAP,
            "ccx": qml.Toffoli, "cswap": qml.CSWAP, "ccz": qml.CCZ,
            "rx": qml.RX, "ry": qml.RY, "rz": qml.RZ, "p": qml.PhaseShift,
        }

        def apply():
            for g in self.gates:
                if g.name == "sdg":
                    qml.adjoint(qml.S)(wires=g.qubits[0])
                elif g.name == "tdg":
                    qml.adjoint(qml.T)(wires=g.qubits[0])
                else:
                    table[g.name](*g.params, wires=list(g.qubits))

        return apply
