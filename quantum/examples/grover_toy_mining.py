"""Quantum 'mining' of a toy hash with Grover search, verified three ways.

Puzzle (like proof-of-work): find a 4-bit nonce x whose toyhash(x) starts with
two zero bits. toyhash is a 2-round Feistel network (see optimize/specs.py); it
is a teaching toy, not a secure hash. 4 of the 16 nonces win, so M/N = 1/4.

  classical: try nonces at random -> on average (N+1)/(M+1) = 3.4 hash evaluations
  Grover:    theta = arcsin(sqrt(M/N)) = 30 deg; after k=1 iteration
             P(win) = sin^2(3*theta) = 1, so one oracle call finds a winner every time

The oracle is the best verified circuit from the optimizer
(optimize/candidates/toyhash_oracle/04_scrambled_polynomial.json): 8 gates,
1 CCZ, no ancillas.

Physics: H^4 spreads amplitude evenly over all 16 nonces. The oracle flips the
sign of the 4 winners. The diffuser reflects every amplitude about the mean;
for M/N = 1/4 the losers' amplitudes cancel exactly (destructive interference)
and all probability lands on winners (constructive interference).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from optimize.checker import check  # noqa: E402
from optimize.specs import SPECS, is_winning_nonce, toyhash  # noqa: E402
from qlab import Circuit, numpy_sim  # noqa: E402

N, n = 16, 4
winners = [x for x in range(N) if is_winning_nonce(x)]
M = len(winners)

# ---- 0. the oracle must pass the exact checker before we trust it
oracle_json = json.loads((ROOT / "optimize/candidates/toyhash_oracle/04_scrambled_polynomial.json")
                         .read_text(encoding="utf-8"))
assert check(SPECS["toyhash_oracle"], oracle_json)["passed"]
oracle = Circuit.from_dict(oracle_json)

# ---- 1. pure NumPy: explicit matrices
H4 = numpy_sim.unitary(Circuit(4).add("h", 0).add("h", 1).add("h", 2).add("h", 3))
O = numpy_sim.unitary(oracle)
s = H4[:, 0]                                   # uniform superposition |s>
D = 2 * np.outer(s, s.conj()) - np.eye(N)      # diffuser: reflect about |s>
theta = np.arcsin(np.sqrt(M / N))
k = int(np.floor(np.pi / (4 * theta)))         # optimal iteration count
psi = s.copy()
for _ in range(k):
    psi = D @ (O @ psi)
p_np = sum(abs(psi[x]) ** 2 for x in winners)
p_exact = np.sin((2 * k + 1) * theta) ** 2
assert np.isclose(p_np, p_exact), (p_np, p_exact)

# ---- 2. Qiskit, gate level, with Aer shots
from qiskit import QuantumCircuit, transpile  # noqa: E402
from qiskit.circuit.library import ZGate  # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402

qc = QuantumCircuit(n)
qc.h(range(n))
for _ in range(k):
    qc.compose(oracle.to_qiskit(), inplace=True)
    qc.h(range(n)); qc.x(range(n))                             # diffuser = H X (C3Z) X H
    qc.append(ZGate().control(3), [0, 1, 2, 3])
    qc.x(range(n)); qc.h(range(n))
sv = Statevector(qc).data  # qlab's converter makes basis index = nonce value (MSB-first)
p_qk = sum(abs(sv[x]) ** 2 for x in winners)
assert np.isclose(p_qk, p_exact)

meas = qc.copy(); meas.measure_all()
sim = AerSimulator(seed_simulator=11)
counts = sim.run(transpile(meas, sim), shots=2000).result().get_counts()
# Qiskit prints qubit n-1 first; qlab's converter puts nonce bit x0 on Qiskit qubit n-1,
# so the printed bitstring already reads x0 x1 x2 x3 (MSB-first)
nonces = dict(counts)
assert all(is_winning_nonce(int(b, 2)) for b in nonces), nonces

# ---- report
print("Toy proof-of-work: find a 4-bit nonce whose hash starts with 00")
print(f"winning nonces: {[f'{x:04b} -> hash {toyhash(x):04b}' for x in winners]}  (M={M} of N={N})")
print(f"classical random search: {(N + 1) / (M + 1):.1f} hash evaluations on average")
print(f"Grover: k={k} oracle call(s); P(win) numpy={p_np:.4f} qiskit={p_qk:.4f} analytic={p_exact:.4f}")
print(f"2000 Aer shots, nonce -> count: {dict(sorted(nonces.items()))}  (every shot a winner)")
print()
print("How it scales with difficulty d (leading zero bits, so M/N = 2^-d):")
print(f"{'d':>4} {'classical hashes':>18} {'Grover oracle calls':>21}")
for d in (8, 16, 32, 64, 80):
    print(f"{d:>4} {2.0**d:>18.3g} {np.pi / 4 * 2 ** (d / 2):>21.3g}")
print("Grover's gain is only quadratic (square root). Each oracle call runs the whole hash")
print("reversibly on error-corrected qubits, far slower than one ASIC hash. See README.")
