"""Take a verified qlab circuit and export it for real backends / cloud SDKs.

OpenQASM 3 text is accepted by IBM Quantum (Qiskit Runtime), Amazon Braket
(braket.circuits.Circuit.from_ir / OpenQASM programs) and most other platforms.
Nothing is submitted here -- running on hardware needs your own account and
credentials, and real devices add noise, so re-verify results statistically.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from qiskit import qasm3, transpile  # noqa: E402
from qiskit.quantum_info import Operator  # noqa: E402

from qlab import Circuit, numpy_sim  # noqa: E402

path = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    Path(__file__).resolve().parents[1] / "optimize/candidates/full_adder/03_one_toffoli.json")
circ = Circuit.from_dict(json.loads(path.read_text(encoding="utf-8")))
qc = circ.to_qiskit()

# 1. the Qiskit circuit is the same unitary as the NumPy reference
assert np.allclose(Operator(qc).data, numpy_sim.unitary(circ), atol=1e-9)

# 2. lower to a typical hardware basis and re-check equivalence after transpilation
hw = transpile(qc, basis_gates=["rz", "sx", "x", "cx"], optimization_level=1, seed_transpiler=1)
assert Operator(hw).equiv(Operator(qc)), "transpiled circuit changed the unitary"
print(f"logical: {qc.size()} gates, depth {qc.depth()} | hardware basis: {hw.size()} gates, "
      f"depth {hw.depth()}, {hw.count_ops().get('cx', 0)} CX")
print(qasm3.dumps(qc))
