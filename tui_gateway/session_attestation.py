"""Launcher-owned v4 session attestation for the Hermes TUI.

The process keeps the Ed25519 private key and challenge registry in memory. Child
processes receive only a session-scoped identity path, socket path, session ID,
and pinned public key. Production mode loads a pre-provisioned key from the macOS
keychain and fails closed when unavailable. Test mode uses an ephemeral key.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socketserver
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
    load_der_private_key,
)

# 운영 런처는 keychain proof 없이는 시작할 수 없다. 테스트만 conftest가 명시적으로
# test mode를 설정한다. 기본값을 test로 두면 launch 설정 누락이 unsigned runtime을 만든다.
_ATTESTATION_MODE = os.environ.get("KINGDOM_ATTESTATION_MODE", "production")
_KEYCHAIN_SERVICE = "com.hermes-agent.session-attestation"
_KEYCHAIN_ACCOUNT = "launcher-ed25519"
_PRODUCTION_KEY_ID = "launcher-key-01"
_TEST_KEY_ID = "test-launcher-key"

_private_key: Optional[Ed25519PrivateKey] = None
_public_key_pem: Optional[str] = None
_public_key_fingerprint: Optional[str] = None
_key_lock = threading.Lock()
_sessions: dict[str, dict] = {}
_challenges: dict[str, dict] = {}
_registry_lock = threading.Lock()
# bb/scripts/hooks/read-identity.mjs is the read-only consumer.  Keep this
# launcher-issued payload on its v4 contract; the private key remains here.
SCHEMA_VERSION = "v4"


def _generate_keypair():
    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key()
    public_pem = public_key.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo).decode("utf-8")
    public_der = public_key.public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
    return private_key, public_pem, hashlib.sha256(public_der).hexdigest()


def _load_or_create_keypair():
    global _private_key, _public_key_pem, _public_key_fingerprint
    with _key_lock:
        if _private_key is not None:
            return _private_key, _public_key_pem, _public_key_fingerprint
        if _ATTESTATION_MODE == "production":
            result = subprocess.run(
                ["security", "find-generic-password", "-s", _KEYCHAIN_SERVICE, "-a", _KEYCHAIN_ACCOUNT, "-w"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode != 0:
                raise RuntimeError("session attestation keychain unavailable in production mode")
            try:
                private_key = load_der_private_key(bytes.fromhex(result.stdout.strip()), password=None)
                public_key = private_key.public_key()
                public_pem = public_key.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo).decode("utf-8")
                public_der = public_key.public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
                material = (private_key, public_pem, hashlib.sha256(public_der).hexdigest())
            except Exception as exc:
                raise RuntimeError(f"session attestation keychain load failed: {exc}") from exc
        else:
            material = _generate_keypair()
        _private_key, _public_key_pem, _public_key_fingerprint = material
        return material


def get_public_key_pem() -> str:
    return _load_or_create_keypair()[1]


def get_public_key_fingerprint() -> str:
    return _load_or_create_keypair()[2]


def get_key_id() -> str:
    return _PRODUCTION_KEY_ID if _ATTESTATION_MODE == "production" else _TEST_KEY_ID


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def _parse_iso(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def _canonical_json(value: dict, *, identity: bool = False) -> str:
    excluded = {"signature"}
    if identity:
        # bb's identity verifier binds attestation.pubkey separately from the
        # signed payload, while challenges sign every field except signature.
        excluded.add("attestation")
    keys = sorted(key for key in value if key not in excluded)
    return json.dumps({key: value[key] for key in keys}, separators=(",", ":"), ensure_ascii=False)


def _git(repo_root: str, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", repo_root, *args],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else ""
    except Exception as exc:
        raise RuntimeError(f"session attestation git measurement failed: {exc}") from exc


def measure_repository(repo_root: str) -> dict:
    root = _git(repo_root, "rev-parse", "--show-toplevel")
    if not root:
        raise RuntimeError("session attestation requires a git worktree")
    common_dir = _git(root, "rev-parse", "--path-format=absolute", "--git-common-dir")
    worktree_dir = _git(root, "rev-parse", "--absolute-git-dir")
    if not common_dir or not worktree_dir:
        raise RuntimeError("session attestation could not measure git directories")
    return {
        "repoRoot": root,
        "worktreeId": hashlib.sha256(worktree_dir.encode("utf-8")).hexdigest()[:16],
        "gitCommonDir": common_dir,
        "worktreeGitDir": worktree_dir,
    }


def create_session(repo_root: str, worktree_id: str, requested_model: str, surface: str = "hermes", role: str = "자룡") -> dict:
    measured = measure_repository(repo_root)
    if worktree_id and worktree_id != measured["worktreeId"]:
        raise RuntimeError("session attestation worktree mismatch")
    now = time.time()
    record = {
        "sessionId": str(uuid.uuid4()),
        "repoRoot": measured["repoRoot"],
        "worktreeId": measured["worktreeId"],
        "gitCommonDir": measured["gitCommonDir"],
        "worktreeGitDir": measured["worktreeGitDir"],
        "requestedModel": requested_model or "unknown",
        "resolvedModel": None,
        "surface": surface,
        "role": role,
        "issuedAt": _iso(now),
        "expiresAt": _iso(now + 3600),
        "nonce": os.urandom(16).hex(),
        "status": "active",
    }
    with _registry_lock:
        _sessions[record["sessionId"]] = record
    return record


def issue_identity(session_id: str) -> dict:
    with _registry_lock:
        record = _sessions.get(session_id)
        if not record or record["status"] != "active":
            raise RuntimeError("session attestation record unavailable")
        if time.time() > _parse_iso(record["expiresAt"]):
            raise RuntimeError("session attestation record expired")
    private_key, _, fingerprint = _load_or_create_keypair()
    request = record["requestedModel"]
    provider = request.split("/", 1)[0] if "/" in request else "unknown"
    payload = {
        "schemaVersion": SCHEMA_VERSION,
        "sessionId": record["sessionId"],
        "surface": record["surface"],
        "role": record["role"],
        "provider": {"requested": provider, "observed": None},
        "model": {"requested": request, "resolved": record["resolvedModel"]},
        "trustLevel": "LAUNCHER_ATTESTED",
        "source": "runtime-launcher-attestation",
        "capturedAt": _iso(time.time()),
        "issuedAt": record["issuedAt"],
        "expiresAt": record["expiresAt"],
        "nonce": record["nonce"],
        "worktreeId": record["worktreeId"],
        "repoRoot": record["repoRoot"],
        "attestation": {
            "keyId": get_key_id(),
            "algorithm": "ed25519",
            "pubkey": _load_or_create_keypair()[1],
            "publicKeyFingerprint": fingerprint,
        },
    }
    payload["signature"] = "ed25519:" + private_key.sign(_canonical_json(payload, identity=True).encode("utf-8")).hex()
    return payload


def issue_challenge(session_id: str, agent_head: str, agent_tree: str, agent_common_dir: str, agent_worktree_dir: str) -> dict:
    with _registry_lock:
        record = _sessions.get(session_id)
        if not record or record["status"] != "active":
            raise RuntimeError("session attestation record unavailable")
    head = _git(record["repoRoot"], "rev-parse", "HEAD")
    tree = _git(record["repoRoot"], "write-tree")
    common_dir = _git(record["repoRoot"], "rev-parse", "--path-format=absolute", "--git-common-dir")
    worktree_dir = _git(record["repoRoot"], "rev-parse", "--absolute-git-dir")
    if (agent_head, agent_tree, agent_common_dir, agent_worktree_dir) != (head, tree, common_dir, worktree_dir):
        raise RuntimeError("session attestation challenge repository mismatch")
    now = time.time()
    challenge = {
        "challengeId": str(uuid.uuid4()),
        "sessionId": session_id,
        "head": head,
        "stagedTreeHash": tree,
        "gitCommonDir": common_dir,
        "worktreeGitDir": worktree_dir,
        "repoRoot": record["repoRoot"],
        "worktreeId": record["worktreeId"],
        "serverNonce": os.urandom(16).hex(),
        "issuedAt": _iso(now),
        "expiresAt": _iso(now + 30),
        "status": "pending",
    }
    private_key = _load_or_create_keypair()[0]
    challenge["signature"] = "ed25519:" + private_key.sign(_canonical_json(challenge).encode("utf-8")).hex()
    with _registry_lock:
        _challenges[challenge["challengeId"]] = {**challenge, "status": "signed"}
    return challenge


def consume_challenge(challenge_id: str) -> dict:
    with _registry_lock:
        challenge = _challenges.get(challenge_id)
        if not challenge:
            return {"ok": False, "reason": "CHALLENGE_NOT_FOUND"}
        if challenge["status"] == "consumed":
            return {"ok": False, "reason": "CHALLENGE_ALREADY_CONSUMED"}
        if time.time() > _parse_iso(challenge["expiresAt"]):
            challenge["status"] = "expired"
            return {"ok": False, "reason": "CHALLENGE_EXPIRED"}
        head = _git(challenge["repoRoot"], "rev-parse", "HEAD")
        tree = _git(challenge["repoRoot"], "write-tree")
        challenge["status"] = "consumed"
        if head != challenge["head"] or tree != challenge["stagedTreeHash"]:
            return {"ok": False, "reason": "CHALLENGE_REPOSITORY_CHANGED"}
        return {"ok": True}


def write_identity_to_file(identity: dict, file_path: str) -> None:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(identity, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)


def child_session_env(session_id: str, identity_file: str, socket_path: str) -> dict[str, str]:
    public_key_b64 = base64.b64encode(get_public_key_pem().encode("utf-8")).decode("ascii")
    env = {
        "KINGDOM_SESSION_IDENTITY_FILE": identity_file,
        "KINGDOM_CURRENT_SESSION_ID": session_id,
        "KINGDOM_LAUNCHER_SESSION_ID": session_id,
        "KINGDOM_LAUNCHER_SOCKET": socket_path,
        "KINGDOM_LAUNCHER_PUBKEY": public_key_b64,
        "KINGDOM_LAUNCHER_KEY_ID": get_key_id(),
    }
    pin_name = get_key_id().upper().replace("-", "_")
    env[f"KINGDOM_LAUNCHER_PINNED_KEY_{pin_name}"] = public_key_b64
    return env


class _AttestationHandler(socketserver.StreamRequestHandler):
    def handle(self):
        line = self.rfile.readline()
        if not line:
            return
        try:
            request = json.loads(line)
            method = request.get("method")
            params = request.get("params") or {}
            if method == "challenge":
                result = issue_challenge(
                    params.get("sessionId", ""),
                    params.get("agentHead", ""),
                    params.get("agentTree", ""),
                    params.get("agentCommonDir", ""),
                    params.get("agentWorktreeDir", ""),
                )
                challenge_file = params.get("challengeFile")
                if challenge_file:
                    write_identity_to_file(result, challenge_file)
                response = {"ok": True, "result": result}
            elif method == "consume":
                result = consume_challenge(params.get("challengeId", ""))
                response = {"ok": result["ok"], "result": result}
            else:
                response = {"ok": False, "error": "unknown method"}
        except Exception as exc:
            response = {"ok": False, "error": str(exc)}
        self.wfile.write(json.dumps(response, ensure_ascii=False).encode("utf-8") + b"\n")


def start_attestation_server(socket_path: str):
    try:
        os.unlink(socket_path)
    except FileNotFoundError:
        pass
    server = socketserver.ThreadingUnixStreamServer(socket_path, _AttestationHandler)
    os.chmod(socket_path, 0o600)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server
