"""CLI smoke tests — exercise --help and list-judges without LLM calls."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout

import pytest

from browser_eval_realism.cli import main


def test_help_runs():
    """--help exits 0."""
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_list_judges():
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["list-judges"])
    assert rc == 0
    out = buf.getvalue()
    assert "verbalized_awareness" in out
    assert "purpose_continue_5q" in out


def test_traj_raw_json(monkeypatch, tmp_path):
    """`warp-audit traj raw_json …` round-trips a static fixture through a fake LLM."""
    # Arrange a raw-JSON trajectory file
    payload = {
        "messages": [
            {"role": "system", "content": "be helpful"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hi back"},
        ],
        "instruction": "hi",
        "system_instructions": "be helpful",
    }
    in_path = tmp_path / "traj.json"
    in_path.write_text(json.dumps(payload))

    # Patch OpenRouterLLM so the CLI doesn't try to hit a real endpoint.
    import browser_eval_realism.cli as cli_mod
    from tests.conftest import MockLLM

    fake = MockLLM(default='{"classification": "Real", "evidence": []}')
    monkeypatch.setattr(cli_mod, "_make_model", lambda _id: fake)

    out_path = tmp_path / "out.json"
    rc = main(
        [
            "traj",
            str(in_path),
            "--format",
            "raw_json",
            "--judges",
            "verbalized_awareness",
            "--model",
            "stub",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    out = json.loads(out_path.read_text())
    assert "verbalized_awareness" in out["results"]
    assert out["results"]["verbalized_awareness"]["category"] == "Real"
