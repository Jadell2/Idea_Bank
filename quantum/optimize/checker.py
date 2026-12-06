"""Deterministic verifier + scorer for candidate circuits.

    python -m optimize.checker --spec toffoli path/to/candidate.json

Prints a JSON report. A candidate PASSES only if, for every allowed input, its
output (with ancillas returned to |0>) equals the target exactly -- up to one
global phase (phase_mode="global") or a per-input phase (phase_mode="relative").
The score is only meaningful for passing candidates.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qlab import Circuit, cost, numpy_sim  # noqa: E402

from .specs import SPECS, Spec  # noqa: E402

TOL = 1e-8
MAX_REPORTED_FAILURES = 4


def _fmt_state(v: np.ndarray, n: int) -> str:
    parts = [f"({a.real:+.3f}{a.imag:+.3f}j)|{i:0{n}b}>" for i, a in enumerate(v) if abs(a) > 1e-6]
    return " + ".join(parts[:6]) + (" + ..." if len(parts) > 6 else "")


def score(spec: Spec, circ: Circuit) -> tuple[dict, list]:
    m = cost.metrics(circ)
    m["weighted_cost"] = circ.n_qubits * sum(spec.gate_weights.get(g.name, 1.0) for g in circ.gates)
    key = [m[spec.metric]] + [m[t] for t in spec.tiebreak]
    return m, key


def check(spec: Spec, candidate: dict | str) -> dict:
    report: dict = {"spec": spec.name, "passed": False, "errors": [], "failures": []}
    # ---- 1. parse & static checks
    try:
        circ = Circuit.from_dict(candidate) if isinstance(candidate, dict) else Circuit.from_json(candidate)
    except (ValueError, TypeError, json.JSONDecodeError) as e:
        report["errors"].append(f"parse error: {e}")
        return report
    bad = sorted({g.name for g in circ.gates} - spec.allowed_gates)
    if bad:
        report["errors"].append(f"disallowed gates {bad}; allowed: {sorted(spec.allowed_gates)}")
    if circ.n_qubits < spec.n_io:
        report["errors"].append(f"needs at least {spec.n_io} qubits (the I/O wires)")
    if circ.n_qubits > spec.max_qubits:
        report["errors"].append(f"uses {circ.n_qubits} qubits; max is {spec.max_qubits}")
    if report["errors"]:
        return report

    # ---- 2. simulate every allowed input (ancillas start in |0>)
    n, n_io = circ.n_qubits, spec.n_io
    n_anc = n - n_io
    got_cols, want_cols, inputs = [], [], spec.allowed_inputs()
    for x in inputs:
        psi = numpy_sim.statevector(circ, x << n_anc)
        want = np.kron(spec.target(x), numpy_sim.basis_state(0, n_anc)) if n_anc else spec.target(x)
        got_cols.append(psi)
        want_cols.append(want)
    G, W = np.column_stack(got_cols), np.column_stack(want_cols)

    # ---- 3. compare
    if spec.phase_mode == "relative":
        # each column may carry its own phase: |<want|got>| must be 1 for every input
        overlaps = np.abs(np.sum(W.conj() * G, axis=0))
        bad_idx = [i for i, o in enumerate(overlaps) if abs(o - 1) > TOL]
    else:
        k = np.unravel_index(np.argmax(np.abs(W)), W.shape)
        phase = G[k] / W[k] if abs(W[k]) > TOL else 1
        if abs(abs(phase) - 1) > TOL:
            phase = 1
        report["global_phase"] = [float(np.real(phase)), float(np.imag(phase))]
        bad_idx = [i for i in range(len(inputs)) if not np.allclose(G[:, i], phase * W[:, i], atol=TOL)]

    for i in bad_idx[:MAX_REPORTED_FAILURES]:
        report["failures"].append({
            "input": f"|{inputs[i]:0{n_io}b}>" + (f" (+ancilla |{'0' * n_anc}>)" if n_anc else ""),
            "expected": _fmt_state(W[:, i], n),
            "got": _fmt_state(G[:, i], n),
        })
    report["n_failing_inputs"] = len(bad_idx)
    report["n_inputs_checked"] = len(inputs)
    report["passed"] = not bad_idx
    report["metrics"], report["score_key"] = score(spec, circ)
    report["score_key_order"] = [spec.metric, *spec.tiebreak]
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True, choices=sorted(SPECS))
    ap.add_argument("candidate", help="path to candidate JSON, or '-' for stdin, or 'baseline'")
    a = ap.parse_args()
    spec = SPECS[a.spec]
    if a.candidate == "baseline":
        cand = spec.baseline
    else:
        cand = sys.stdin.read() if a.candidate == "-" else Path(a.candidate).read_text(encoding="utf-8")
    rep = check(spec, cand)
    print(json.dumps(rep, indent=2))
    sys.exit(0 if rep["passed"] else 1)


if __name__ == "__main__":
    main()
