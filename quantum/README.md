# Quantum circuit lab: simulate, verify, optimize

A small toolkit for writing quantum circuits with an LLM's help **and proving they are correct**. Everything runs on classical hardware (CPU), with no quantum speedup. The LLM works with symbols, code and circuit descriptions, and an exact simulator decides whether a circuit actually works.

```
quantum/
├── SYSTEM_PROMPT.md            role prompt for Claude (also used by the optimizer loop)
├── qlab/                       framework-neutral circuit IR + pure-NumPy simulator
│   ├── ir.py                   JSON circuit format, converters to Qiskit / Cirq / PennyLane
│   ├── numpy_sim.py            explicit np.kron simulator + O(2^n) tensor simulator
│   ├── verify.py               global-phase equality, unitarity, permutation unitaries
│   └── cost.py                 gate count, depth, CX count, T count, qubits × gates
├── examples/
│   ├── bell_four_frameworks.py Bell state natively in NumPy, Qiskit(+Aer shots), Cirq, PennyLane
│   ├── grover_3q.py            Grover search, NumPy matrices vs Qiskit gates, analytic check
│   ├── grover_toy_mining.py    quantum "mining" of a toy hash with Grover (NumPy + Qiskit + Aer)
│   └── export_for_hardware.py  verified circuit → transpiled + OpenQASM 3 for real backends
├── optimize/                   closed-loop circuit optimization
│   ├── specs.py                plain-language specs (behaviour, not gates)
│   ├── checker.py              deterministic verifier + scorer (CLI)
│   ├── loop.py                 propose → verify → score → feed back
│   └── candidates/             saved candidates for the offline replay demo
└── tests/                      43 tests (cross-framework agreement, checker, loop)
```

## Setup

Run every command from inside the `quantum` folder: `optimize` and `qlab` are found relative to it.

macOS / Linux:

```bash
git clone https://github.com/jadell2/idea_bank.git
cd idea_bank/quantum
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests          # 43 passed
python examples/bell_four_frameworks.py
python examples/grover_3q.py
```

Windows PowerShell 5.1 has no `&&`, so put each command on its own line (or join them with `;`):

```powershell
git clone https://github.com/jadell2/idea_bank.git
cd idea_bank\quantum
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
python -m pytest -q tests
python -m optimize.loop --spec full_adder --proposer replay
```

## 1. Simulate locally

`qlab` uses one convention everywhere: **qubit 0 is the most significant bit**, `|q0 q1 … q_{n-1}>` (same as Cirq, PennyLane and textbooks). Qiskit is little-endian, and the converters handle that, so `Operator(circ.to_qiskit()).data == numpy_sim.unitary(circ)`.

```python
from qlab import Circuit, numpy_sim, verify
c = Circuit(3).add("h", 0).add("cx", 0, 1).add("ccx", 0, 1, 2)
psi = numpy_sim.statevector(c)              # 2^n amplitudes
U   = numpy_sim.unitary(c)                  # built gate-by-gate from np.kron terms
numpy_sim.sample_counts(psi, shots=1000)    # Born-rule sampling
qc  = c.to_qiskit(); cc, qubits = c.to_cirq(); apply = c.pennylane_ops()
```

Each gate is written as a sum of Kronecker products, for example `CNOT = |0><0| ⊗ I + |1><1| ⊗ X`, so you can print every matrix.

**Memory limits.** A statevector holds 2^n complex128 amplitudes (16 bytes each): 20 qubits take 16 MiB, 28 take 4 GiB and 30 take 16 GiB. A full unitary holds 4^n entries, so `method="kron"` is meant for about 12 qubits or fewer. `method="tensor"` applies gates to an n-axis view of the state and needs only O(2^n) memory.

## 2. Closed-loop circuit optimization

The pattern:

1. **Spec in plain language** (`optimize/specs.py`). Say what the circuit must compute, not which gates to use.
2. **External checker** (`optimize/checker.py`). Simulate every allowed input exactly. A candidate passes only if every output matches, up to one global phase (or a per-input phase when the spec allows relative phase). Ancilla qubits must start and end in `|0>`.
3. **Cost score**. Each spec sets a metric (qubits × gates, depth, T count, or weighted cost) plus tie-breakers. Lower is better.
4. **Iterate**. The checker's report (failing inputs with expected and actual states, metrics, best circuit so far) goes back to the proposer. Only a circuit that passes can become the new best.

```bash
python -m optimize.checker --spec toffoli baseline          # verify + score a circuit
python -m optimize.loop --spec full_adder --proposer replay # offline demo, no API
python -m optimize.loop --spec toffoli_relphase --proposer claude --rounds 6   # live
```

Specs included:

| spec | what it must do | textbook | best saved candidate |
|---|---|---|---|
| `toffoli` | exact CCX from Clifford+T | 15 gates, 7 T, 6 CX (score 45) | same; a short "hallucinated" version and a dirty-ancilla version are both **rejected** |
| `toffoli_relphase` | CCX up to per-input phases | 45 | Margolus gate: 7 gates, 3 CX (score 21) |
| `full_adder` | `|a,b,c,0> → |a,b,a⊕b⊕c,MAJ>`; ccx weighted 15 | 3 Toffolis (188) | 1 Toffoli, using MAJ = (a⊕c)(b⊕c)⊕c (88) |
| `ghz8` | 8-qubit GHZ state, minimum depth | linear chain, depth 8 | binary-tree fan-out, depth 4 |
| `toyhash_oracle` | Grover phase oracle: flip the sign of nonces whose toy hash starts with `00`; ccx/ccz weighted 15 | copy nonce, hash out of place, phase kickback, uncompute: 9 qubits, 33 gates (927) | 2 CNOTs change variables, then the win condition is a polynomial with one cubic term: 4 qubits, 8 gates, 1 CCZ (88) |
| `c3x` | exact 3-controlled NOT, Clifford+T, 1 clean ancilla | 3 exact Toffolis: 45 gates, 21 T (225) | relative-phase compute/uncompute around one exact Toffoli: 33 gates, 15 T (165) |

Notes from the `c3x` session (Claude as the proposer, in chat): making all three Toffolis relative-phase fails the checker, because the middle one leaves phases on the output. Commutation-aware cancellation and deleting any one or two gates both found nothing to remove. The ancilla is required: every Clifford+T circuit on 4 qubits has determinant 1, while C3X has determinant -1, and no Clifford+T global phase fixes that. An exhaustive search showed the compute step (AND into a fresh |0> ancilla) needs more than 7 gates; the 8-gate case was not finished.

To add a task, register a `Spec` in `optimize/specs.py` with a target function and a verified baseline. The checker and the loop work unchanged.

**Live mode** sends the spec and every checker report to Claude (`claude-opus-5-5`, adaptive thinking, `--effort high` by default, server-side refusal fallback enabled). Each round is one API call, and it costs tokens. Credentials: `ant auth login` (or set `ANTHROPIC_API_KEY`). On Windows `ant` has no installer, so the simplest route is a key from platform.claude.com → API keys, set for the current PowerShell session with `$env:ANTHROPIC_API_KEY = "sk-ant-..."`. Logs for each round go to `runs/<spec>-<time>/`.

## Crypto example: quantum "mining" a toy hash

`python examples/grover_toy_mining.py` runs a proof-of-work puzzle in miniature: find a 4-bit nonce whose hash starts with two zero bits. The hash is a 2-round Feistel network, a teaching toy and not secure. 4 of the 16 nonces win.

- **Classical:** random guessing needs 3.4 hash evaluations on average.
- **Grover:** one oracle call finds a winner with probability 1. NumPy, the Qiskit statevector, the analytic formula and 2000 Aer shots all agree.
- **Oracle optimization** (`toyhash_oracle` spec, `optimize/candidates/toyhash_oracle/`):
  1. Textbook (927): copy the nonce out, hash it, kick back a phase, uncompute.
  2. In place (276): Feistel rounds are reversible, so the hash runs on the nonce wires themselves, and the constants cancel against the `== 00` test.
  3. Phase polynomial (200): skip the hash and apply the win condition as Z, CZ and CCZ gates, one per term of its GF(2) polynomial.
  4. Change of variables (88): after 2 CNOTs the polynomial has a single cubic term. One CCZ is the minimum, because the polynomial has degree 3 and a linear change of variables can't lower the degree.

**Reality check for real cryptocurrencies.**
- Grover's speedup is only quadratic: a difficulty of 2^d hashes needs about 2^(d/2) oracle calls.
- Each call runs the full hash (for Bitcoin, double SHA-256) as a reversible circuit on error-corrected qubits, and those operations are far slower than an ASIC hash.
- So the trick in step 3 does not scale: it only works because this toy hash's win condition is a low-degree polynomial, and a real hash's is not.
- The more serious quantum risk to cryptocurrencies is Shor's algorithm against the elliptic-curve signatures that protect wallets, not mining. Moving to post-quantum signatures addresses that.

## 3. Sending circuits to real backends

`examples/export_for_hardware.py` takes a verified circuit and:

1. checks that the Qiskit circuit equals the NumPy reference;
2. transpiles it to a hardware basis (`rz, sx, x, cx`) and re-checks that the unitary is unchanged;
3. prints OpenQASM 3.

IBM Quantum, Amazon Braket and most other platforms accept OpenQASM 3. Submitting jobs needs your own account. Real devices are noisy, so verify their output statistically against the simulator's probabilities.

## Reality check

- An LLM does not evaluate exponential quantum state spaces. It manipulates math, code and circuit descriptions. The simulator is the source of truth.
- An optimization only counts if it stays exact, or within an error tolerance you state. Here that means up to global phase, or relative phase where the spec allows it.
- Simulating classically costs memory that grows exponentially in qubit count. That is exactly why this approach does not give a quantum speedup.
