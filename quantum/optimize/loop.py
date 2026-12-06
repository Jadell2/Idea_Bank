"""Closed-loop circuit optimisation: propose -> verify -> score -> feed back.

    # offline, deterministic demo (replays optimize/candidates/<spec>/*.json):
    python -m optimize.loop --spec full_adder --proposer replay

    # live, with Claude proposing circuits (needs Anthropic credentials):
    python -m optimize.loop --spec toffoli_relphase --proposer claude --rounds 6

Every round the proposer sees: the plain-language spec, the allowed gates, the
cost metric, the best verified circuit so far, and the checker's full report on
its previous attempt (pass/fail, failing inputs with expected vs actual states,
metrics). Only candidates that PASS the checker can become the new best, so the
loop cannot be fooled by a circuit that merely looks right.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from .checker import check  # noqa: E402
from .specs import SPECS, Spec  # noqa: E402

HERE = Path(__file__).resolve().parent
JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


# ---------------------------------------------------------------- proposers
class ReplayProposer:
    """Replays saved candidate files in order -- no API calls, fully reproducible."""

    def __init__(self, spec: Spec, directory: Path | None = None):
        d = directory or HERE / "candidates" / spec.name
        self.files = sorted(d.glob("*.json"))
        if not self.files:
            raise SystemExit(f"no candidate files in {d}")

    def propose(self, feedback: str | None) -> tuple[str, str]:
        if not self.files:
            raise StopIteration
        f = self.files.pop(0)
        return f.read_text(encoding="utf-8"), f"(replayed {f.name})"


class ClaudeProposer:
    """Asks Claude for a circuit each round, keeping the whole exchange as history."""

    def __init__(self, spec: Spec, model: str, effort: str):
        import anthropic  # imported lazily so the offline demo needs no SDK

        self.client = anthropic.Anthropic()  # ANTHROPIC_API_KEY or `ant auth login` profile
        self.spec, self.model, self.effort = spec, model, effort
        self.system = (HERE.parent / "SYSTEM_PROMPT.md").read_text(encoding="utf-8")
        self.messages: list[dict] = []

    def _first_message(self) -> str:
        s = self.spec
        base = ""
        if s.baseline:
            rep = check(s, s.baseline)
            base = (f"\nA verified baseline circuit (score key {rep['score_key']}):\n"
                    f"```json\n{json.dumps(s.baseline)}\n```\n")
        return (
            f"Task `{s.name}`: {s.description}\n\n"
            f"Circuit format: JSON object {{\"n_qubits\": N, \"gates\": [[name, *angles, *qubits], ...]}}. "
            f"Qubit 0 is the most significant bit of a basis label |q0 q1 ...>. "
            f"Angles are in radians (only rx/ry/rz/p take one).\n"
            f"Allowed gates: {sorted(s.allowed_gates)}. I/O wires: 0..{s.n_io - 1}; "
            f"you may use up to {s.max_qubits} qubits (extra wires are ancillas that start "
            f"in |0> and must end in |0>).\n"
            f"Score (lower is better, compared lexicographically): "
            f"{[s.metric, *s.tiebreak]}"
            + (f"; gate weights {s.gate_weights}" if s.gate_weights else "") + ".\n"
            f"{base}\n"
            "An exact simulator checks every allowed input after each attempt and reports "
            "back. Think about the algebra first, then reply with a short explanation and "
            "exactly one ```json block holding your candidate."
        )

    def propose(self, feedback: str | None) -> tuple[str, str]:
        import anthropic

        self.messages.append({"role": "user", "content": feedback or self._first_message()})
        try:
            with self.client.beta.messages.stream(
                model=self.model,
                max_tokens=64000,
                system=self.system,
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",  # re-run on a fallback model if the request is declined
                messages=self.messages,
            ) as stream:
                msg = stream.get_final_message()
        except anthropic.AuthenticationError:
            raise SystemExit("No valid Anthropic credentials: run `ant auth login` or set ANTHROPIC_API_KEY.")
        except anthropic.RateLimitError:
            raise SystemExit("Rate limited after SDK retries; try again later.")
        except anthropic.APIStatusError as e:
            raise SystemExit(f"API error {e.status_code}: {e.message}")
        except anthropic.APIConnectionError:
            raise SystemExit("Could not reach the Anthropic API (network).")

        if msg.stop_reason == "refusal":
            raise SystemExit(f"Request declined: {getattr(msg, 'stop_details', None)}")
        # keep history append-only and pass blocks back unchanged (incl. thinking blocks)
        self.messages.append({"role": "assistant", "content": msg.content})
        text = "\n".join(b.text for b in msg.content if b.type == "text")
        found = JSON_BLOCK.findall(text)
        return (found[-1] if found else text), text


# ---------------------------------------------------------------- loop
def feedback_message(rep: dict, best: dict | None) -> str:
    lines = ["Checker report on your last candidate:", "```json", json.dumps(rep, indent=1), "```"]
    if best:
        lines.append(f"Best VERIFIED circuit so far (score key {best['score_key']}):")
        lines.append(f"```json\n{json.dumps(best['circuit'])}\n```")
    lines.append(
        "If it failed, diagnose the failing inputs and fix it. If it passed, try to beat "
        "the best score with a genuinely different construction. Reply with one ```json block."
    )
    return "\n".join(lines)


def run(spec: Spec, proposer, rounds: int, out_dir: Path | None, quiet: bool = False) -> dict | None:
    best = None
    if spec.baseline:
        rep = check(spec, spec.baseline)
        assert rep["passed"], f"baseline for {spec.name} does not verify: {rep}"
        best = {"round": 0, "score_key": rep["score_key"], "circuit": spec.baseline, "metrics": rep["metrics"]}
        if not quiet:
            print(f"[baseline] score={rep['score_key']}  {rep['metrics']}")
    feedback = None
    for r in range(1, rounds + 1):
        try:
            cand_text, raw = proposer.propose(feedback)
        except StopIteration:
            break
        try:
            cand = json.loads(cand_text)
        except json.JSONDecodeError as e:
            cand = cand_text
            rep = {"spec": spec.name, "passed": False, "errors": [f"no parseable JSON circuit: {e}"], "failures": []}
        else:
            rep = check(spec, cand)
        improved = rep["passed"] and (best is None or rep["score_key"] < best["score_key"])
        if improved:
            circ = {k: v for k, v in cand.items() if k in ("n_qubits", "gates")}
            best = {"round": r, "score_key": rep["score_key"], "circuit": circ, "metrics": rep["metrics"]}
        if not quiet:
            status = "PASS" if rep["passed"] else "FAIL"
            detail = rep.get("score_key") if rep["passed"] else (rep["errors"] or f"{rep.get('n_failing_inputs')} failing inputs")
            print(f"[round {r}] {status} {detail}{'  <- new best' if improved else ''}  {raw[:80]!r}")
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"round_{r:02d}.json").write_text(json.dumps(
                {"candidate": cand, "report": rep, "proposer_text": raw}, indent=1, default=str), encoding="utf-8")
        feedback = feedback_message(rep, best)
    if out_dir and best:
        (out_dir / "best.json").write_text(json.dumps(best, indent=1), encoding="utf-8")
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True, choices=sorted(SPECS))
    ap.add_argument("--proposer", choices=["replay", "claude"], default="replay")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--replay-dir", type=Path)
    ap.add_argument("--out", type=Path, help="directory for per-round logs (default runs/<spec>-<time>)")
    a = ap.parse_args()
    spec = SPECS[a.spec]
    proposer = (ReplayProposer(spec, a.replay_dir) if a.proposer == "replay"
                else ClaudeProposer(spec, a.model, a.effort))
    out = a.out or HERE.parent / "runs" / f"{spec.name}-{time.strftime('%Y%m%d-%H%M%S')}"
    best = run(spec, proposer, a.rounds, out)
    if best:
        print(f"\nBEST (round {best['round']}): score={best['score_key']}\n{json.dumps(best['circuit'])}")
        print(f"logs: {out}")


if __name__ == "__main__":
    main()
