"""Bell state |Phi+> = (|00> + |11>)/sqrt(2), written natively in four frameworks
and checked against the analytic target.

Circuit: 2 qubits, start |00>, H on q0, CNOT(q0 -> q1). 2 gates, depth 2 (minimal:
one gate cannot entangle from a product state AND create superposition).

Physics: H puts q0 in (|0>+|1>)/sqrt(2); CNOT copies the computational-basis value
onto q1, so the joint state cannot be factored -- that's entanglement. Measuring
gives 00 or 11 with probability 1/2 each, never 01/10.

Convention: amplitudes are listed for |q0 q1>, q0 = most significant bit.
"""
import numpy as np

TARGET = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)


def check(name, psi):
    psi = np.asarray(psi, dtype=complex).ravel()
    # exact up to global phase: |<target|psi>| == 1
    ok = np.isclose(abs(np.vdot(TARGET, psi)), 1.0, atol=1e-9)
    print(f"{name:10s} amplitudes={np.round(psi, 4)}  {'OK' if ok else 'MISMATCH'}")
    assert ok, f"{name} does not produce |Phi+>"


# ---------------------------------------------------------------- 1. pure NumPy
def numpy_bell():
    I = np.eye(2)
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    X = np.array([[0, 1], [1, 0]])
    P0, P1 = np.diag([1, 0]), np.diag([0, 1])
    H_on_q0 = np.kron(H, I)                       # H (x) I
    CNOT = np.kron(P0, I) + np.kron(P1, X)        # |0><0| (x) I + |1><1| (x) X
    psi0 = np.kron([1, 0], [1, 0]).astype(complex)  # |0> (x) |0>
    return CNOT @ H_on_q0 @ psi0


# ---------------------------------------------------------------- 2. Qiskit (+ Aer shots)
def qiskit_bell():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    # Qiskit is little-endian (qubit 0 = least significant bit); reverse to |q0 q1>.
    sv = Statevector(qc).reverse_qargs().data

    from qiskit_aer import AerSimulator
    from qiskit import transpile

    meas = qc.copy()
    meas.measure_all()
    sim = AerSimulator(seed_simulator=7)
    counts = sim.run(transpile(meas, sim), shots=4000).result().get_counts()
    assert set(counts) <= {"00", "11"}, counts
    assert abs(counts.get("00", 0) / 4000 - 0.5) < 0.05, counts
    print(f"{'qiskit-aer':10s} 4000 shots -> {counts}")
    return sv


# ---------------------------------------------------------------- 3. Cirq
def cirq_bell():
    import cirq

    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.H(q0), cirq.CNOT(q0, q1)])
    return cirq.Simulator().simulate(circuit, qubit_order=[q0, q1]).final_state_vector


# ---------------------------------------------------------------- 4. PennyLane
def pennylane_bell():
    import pennylane as qml

    dev = qml.device("default.qubit", wires=2)

    @qml.qnode(dev)
    def circuit():
        qml.Hadamard(wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.state()

    return circuit()


if __name__ == "__main__":
    check("numpy", numpy_bell())
    check("qiskit", qiskit_bell())
    check("cirq", cirq_bell())
    check("pennylane", pennylane_bell())
    print("All four frameworks agree with the analytic |Phi+>.")
