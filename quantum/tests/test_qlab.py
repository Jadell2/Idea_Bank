import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qlab import Circuit, numpy_sim, verify  # noqa: E402
from qlab.ir import GATE_ARITY, PARAM_GATES  # noqa: E402
from optimize import loop  # noqa: E402
from optimize.checker import check  # noqa: E402
from optimize.specs import SPECS  # noqa: E402


def random_circuit(n, n_gates, seed):
    rng = np.random.default_rng(seed)
    names = [g for g in GATE_ARITY if GATE_ARITY[g] <= n]
    c = Circuit(n)
    for _ in range(n_gates):
        g = str(rng.choice(names))
        qs = [int(q) for q in rng.permutation(n)[: GATE_ARITY[g]]]
        params = [float(rng.uniform(-np.pi, np.pi))] if g in PARAM_GATES else []
        c.add(g, *params, *qs)
    return c


@pytest.mark.parametrize("seed", range(5))
def test_numpy_kron_and_tensor_agree_and_are_unitary(seed):
    c = random_circuit(4, 30, seed)
    U = numpy_sim.unitary(c, method="kron")
    assert verify.is_unitary(U)
    assert np.allclose(U, numpy_sim.unitary(c, method="tensor"))


@pytest.mark.parametrize("seed", range(5))
def test_all_four_frameworks_agree(seed):
    c = random_circuit(3, 25, seed)
    U = numpy_sim.unitary(c)
    from qiskit.quantum_info import Operator
    import cirq
    import pennylane as qml

    assert np.allclose(Operator(c.to_qiskit()).data, U, atol=1e-9)
    assert np.allclose(cirq.unitary(c.to_cirq()[0]), U, atol=1e-9)
    assert np.allclose(qml.matrix(c.pennylane_ops(), wire_order=list(range(3)))(), U, atol=1e-9)


def test_textbook_identities():
    swap3 = Circuit(2).add("cx", 0, 1).add("cx", 1, 0).add("cx", 0, 1)
    assert verify.equal_up_to_global_phase(numpy_sim.unitary(swap3), numpy_sim.unitary(Circuit(2).add("swap", 0, 1)))
    hzh = Circuit(1).add("h", 0).add("z", 0).add("h", 0)
    assert np.allclose(numpy_sim.unitary(hzh), numpy_sim.X)
    # global phase only: rz(pi) = -i Z
    assert verify.equal_up_to_global_phase(numpy_sim.rz(np.pi), numpy_sim.Z)
    assert not np.allclose(numpy_sim.rz(np.pi), numpy_sim.Z)


@pytest.mark.parametrize("name", sorted(SPECS))
def test_baselines_verify(name):
    assert check(SPECS[name], SPECS[name].baseline)["passed"]


@pytest.mark.parametrize("path", sorted((ROOT / "optimize/candidates").glob("*/*.json")), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_saved_candidates_match_their_notes(path):
    cand = json.loads(path.read_text(encoding="utf-8"))
    expect_pass = "should FAIL" not in cand.get("note", "")
    assert check(SPECS[path.parent.name], cand)["passed"] is expect_pass


def test_relative_phase_toffolis_are_not_exact_toffolis():
    for f in ("02_four_t.json", "03_margolus.json"):
        cand = json.loads((ROOT / "optimize/candidates/toffoli_relphase" / f).read_text(encoding="utf-8"))
        assert check(SPECS["toffoli_relphase"], cand)["passed"]
        cand_ct = {"n_qubits": 3, "gates": [g for g in cand["gates"]]}
        rep = check(SPECS["toffoli"], cand_ct)
        assert not rep["passed"]


@pytest.mark.parametrize("cand, msg", [
    ({"n_qubits": 3, "gates": [["ccx", 0, 1, 2]]}, "disallowed"),
    ({"n_qubits": 9, "gates": [["h", 0]]}, "max is"),
    ({"n_qubits": 3, "gates": [["cx", 0, 0]]}, "repeats"),
    ({"gates": []}, "n_qubits"),
    ("not json", "parse error"),
])
def test_checker_rejects_malformed(cand, msg):
    rep = check(SPECS["toffoli"], cand)
    assert not rep["passed"] and msg in " ".join(rep["errors"])


def test_replay_loop_finds_best(tmp_path):
    spec = SPECS["full_adder"]
    best = loop.run(spec, loop.ReplayProposer(spec), rounds=10, out_dir=tmp_path, quiet=True)
    assert best["metrics"]["multi_controlled"] == 1 and best["score_key"][0] == 88.0
    assert (tmp_path / "best.json").exists()


def test_claude_proposer_plumbing_with_fake_client(monkeypatch):
    """Exercise the Claude loop end to end without network: a fake client returns
    a wrong circuit first, then the correct one after seeing checker feedback."""
    replies = iter([
        "Try this:\n```json\n{\"n_qubits\": 8, \"gates\": [[\"h\", 0], [\"cx\", 0, 1]]}\n```",
        "Fixed:\n```json\n" + (ROOT / "optimize/candidates/ghz8/02_log_depth.json").read_text(encoding="utf-8") + "```",
    ])
    seen = []

    class FakeStream:
        def __init__(self, **kw):
            seen.append([m["role"] for m in kw["messages"]])
            self.text = next(replies)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_final_message(self):
            return SimpleNamespace(stop_reason="end_turn",
                                   content=[SimpleNamespace(type="text", text=self.text)])

    p = loop.ClaudeProposer.__new__(loop.ClaudeProposer)
    p.spec, p.model, p.effort, p.system, p.messages = SPECS["ghz8"], "m", "high", "sys", []
    p.client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=FakeStream)))
    best = loop.run(SPECS["ghz8"], p, rounds=2, out_dir=None, quiet=True)
    assert best["round"] == 2 and best["metrics"]["depth"] == 4
    assert seen == [["user"], ["user", "assistant", "user"]]
    feedback = p.messages[2]["content"]
    assert "Checker report" in feedback and '"passed": false' in feedback
