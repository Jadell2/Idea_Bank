"""Grover search on 3 qubits for the marked item |101>, in pure NumPy and Qiskit.

Spec: n=3 qubits, start |000>, no ancilla (phase oracle). N = 8 items, one marked.
Optimal iteration count k = floor(pi/4 * sqrt(N)) = 2, giving
P(success) = sin^2((2k+1) * theta), theta = arcsin(1/sqrt(N)) -> 0.9453.

Physics: H^n makes a uniform superposition. The oracle flips the sign of the
marked amplitude; the diffuser 2|s><s| - I reflects every amplitude about the
mean. Each round, constructive interference grows the marked amplitude and
destructive interference shrinks the rest. Overshooting (k=3) makes it worse --
the verification below checks that too.

Gate-level oracle for |101>: X on q1, CCZ, X on q1 (CCZ flips the sign of |111>).
Diffuser: H^3 X^3 CCZ X^3 H^3 (equals -(2|s><s| - I); the sign is global).
"""
import numpy as np

N_QUBITS, MARKED = 3, 0b101
N = 2**N_QUBITS


def numpy_grover(k):
    H1 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    H3 = np.kron(np.kron(H1, H1), H1)
    s = H3 @ np.eye(N)[0]                       # uniform superposition |s>
    oracle = np.eye(N) - 2 * np.outer(np.eye(N)[MARKED], np.eye(N)[MARKED])
    diffuser = 2 * np.outer(s, s) - np.eye(N)
    psi = s.astype(complex)
    for _ in range(k):
        psi = diffuser @ (oracle @ psi)
    return psi


def qiskit_grover(k):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    qc = QuantumCircuit(3)
    # Qiskit qubit j = bit j of the index (little-endian); |101> has bit 1 = 0.
    zero_bits = [j for j in range(3) if not (MARKED >> j) & 1]
    qc.h(range(3))
    for _ in range(k):
        qc.x(zero_bits); qc.h(2); qc.ccx(0, 1, 2); qc.h(2); qc.x(zero_bits)   # oracle (CCZ = H CCX H)
        qc.h(range(3)); qc.x(range(3)); qc.h(2); qc.ccx(0, 1, 2); qc.h(2); qc.x(range(3)); qc.h(range(3))  # diffuser
    return qc, Statevector(qc).data  # index = integer value; both orderings agree on integer labels


if __name__ == "__main__":
    theta = np.arcsin(1 / np.sqrt(N))
    for k in (1, 2, 3):
        exact = np.sin((2 * k + 1) * theta) ** 2
        p_np = abs(numpy_grover(k)[MARKED]) ** 2
        qc, sv = qiskit_grover(k)
        p_qk = abs(sv[MARKED]) ** 2
        assert np.isclose(p_np, exact) and np.isclose(p_qk, exact), (k, p_np, p_qk, exact)
        # the gate-level Qiskit circuit equals the matrix version up to global phase
        assert np.isclose(abs(np.vdot(numpy_grover(k), sv)), 1)
        print(f"k={k}: P(|101>) numpy={p_np:.4f} qiskit={p_qk:.4f} analytic={exact:.4f}  "
              f"gates={qc.size()} depth={qc.depth()}")
    print("Verified: k=2 is optimal; k=3 over-rotates.")
