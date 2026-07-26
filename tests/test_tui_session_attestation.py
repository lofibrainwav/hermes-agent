from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tui_gateway import server
from tui_gateway import session_attestation


def _session(repo_path: Path, *, model: str = "openrouter/auto") -> dict:
    return {
        "cwd": str(repo_path),
        "session_key": "20260725_120000_test01",
        "source": "tui",
        "model_override": {"model": model, "provider": "openrouter"},
    }


@pytest.fixture
def git_worktree(tmp_path: Path) -> Path:
    repo = tmp_path / "wt"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    (repo / "marker.txt").write_text("init", encoding="utf-8")
    subprocess.run(["git", "add", "marker.txt"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True, capture_output=True)
    return repo


def test_launcher_attestation_creates_identity_and_session_env(git_worktree, monkeypatch):
    session = _session(git_worktree)
    fake_agent = SimpleNamespace(model="openrouter/auto", provider="openrouter")

    with patch("tui_gateway.session_attestation.start_attestation_server") as start_server, \
         patch("tui_gateway.session_attestation.create_session") as create_session, \
         patch("tui_gateway.session_attestation.issue_identity") as issue_identity, \
         patch("tui_gateway.session_attestation.write_identity_to_file") as write_identity, \
         patch("tui_gateway.session_attestation.get_public_key_pem", return_value="PUBLIC KEY"), \
         patch("tui_gateway.session_attestation.get_key_id", return_value="test-launcher-key"):
        start_server.return_value = object()
        create_session.return_value = {
            "sessionId": "launcher-session-1234",
            "repoRoot": str(git_worktree),
            "worktreeId": "worktree-1234",
        }
        issue_identity.return_value = {"sessionId": "launcher-session-1234"}

        result = server._ensure_session_attestation(session, fake_agent)

    assert result["session_id"] == "launcher-session-1234"
    assert result["requested_model"] == "openrouter/auto"
    assert session["attestation_env"]["KINGDOM_CURRENT_SESSION_ID"] == "launcher-session-1234"
    assert session["attestation_env"]["KINGDOM_SESSION_IDENTITY_FILE"] == result["identity_file"]
    assert "PRIVATE" not in json.dumps(session["attestation_env"])
    write_identity.assert_called_once()


def test_identity_uses_the_bb_v4_consumer_contract(git_worktree):
    record = session_attestation.create_session(str(git_worktree), "", "openrouter/auto")
    identity = session_attestation.issue_identity(record["sessionId"])

    assert identity["schemaVersion"] == "v4"
    assert identity["surface"] == "hermes"
    assert identity["trustLevel"] == "LAUNCHER_ATTESTED"
    assert identity["source"] == "runtime-launcher-attestation"
    assert identity["attestation"]["algorithm"] == "ed25519"
    assert identity["attestation"]["pubkey"].startswith("-----BEGIN PUBLIC KEY-----")
    assert identity["signature"].startswith("ed25519:")


def test_slash_worker_receives_only_public_session_attestation_env(git_worktree, monkeypatch):
    captured = {}

    class FakeProc:
        stdout = []
        stderr = []

        def poll(self):
            return None

    def fake_popen(argv, **kwargs):
        captured["env"] = kwargs["env"]
        return FakeProc()

    monkeypatch.setattr(server.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(server.threading.Thread, "start", lambda _self: None)
    monkeypatch.setattr(server, "hermes_subprocess_env", lambda **_kwargs: {"BASE": "1"})

    attestation_env = {
        "KINGDOM_SESSION_IDENTITY_FILE": str(git_worktree / "identity.json"),
        "KINGDOM_CURRENT_SESSION_ID": "launcher-session-1234",
        "KINGDOM_LAUNCHER_SESSION_ID": "launcher-session-1234",
        "KINGDOM_LAUNCHER_SOCKET": str(git_worktree / "attestation.sock"),
        "KINGDOM_LAUNCHER_PINNED_KEY_TEST_LAUNCHER_KEY": "cHVibGlj",
        "KINGDOM_LAUNCHER_KEY_ID": "test-launcher-key",
    }
    server._SlashWorker("session-key", "openrouter/auto", attestation_env=attestation_env)

    for key, value in attestation_env.items():
        assert captured["env"][key] == value
    assert "KINGDOM_LAUNCHER_PRIVATE_KEY" not in captured["env"]


def test_attestation_failure_is_fail_closed(git_worktree, monkeypatch):
    session = _session(git_worktree)
    fake_agent = SimpleNamespace(model="openrouter/auto", provider="openrouter")

    monkeypatch.setattr(
        "tui_gateway.session_attestation.start_attestation_server",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("launcher unavailable")),
    )

    try:
        server._ensure_session_attestation(session, fake_agent)
    except RuntimeError as exc:
        assert "launcher unavailable" in str(exc)
    else:
        raise AssertionError("attestation failure must block session build")


def test_repository_measurement_failure_is_fail_closed(git_worktree, monkeypatch):
    session = _session(git_worktree)
    fake_agent = SimpleNamespace(model="openrouter/auto", provider="openrouter")

    monkeypatch.setattr(
        "tui_gateway.session_attestation.measure_repository",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("git measurement unavailable")),
    )

    with pytest.raises(RuntimeError, match="git measurement unavailable"):
        server._ensure_session_attestation(session, fake_agent)
    assert "attestation" not in session
    assert "attestation_env" not in session
