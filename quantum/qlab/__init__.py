"""qlab: a tiny, transparent quantum-circuit lab.

Everything here runs on classical hardware. The NumPy simulator stores the full
statevector (2**n complex amplitudes) or unitary (4**n entries), so memory grows
exponentially with qubit count -- see README for limits.
"""
from .ir import Gate, Circuit, GATE_ARITY, PARAM_GATES
from . import numpy_sim, verify, cost

__all__ = ["Gate", "Circuit", "GATE_ARITY", "PARAM_GATES", "numpy_sim", "verify", "cost"]
