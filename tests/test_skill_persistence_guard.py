"""RED tests for the Hermes self-improvement boundary enforcement.

These tests exercise the ``_seat_persistence_guard`` in
``tools/skill_manager_tool.py`` and the persistence-context primitives in
``tools/skill_provenance.py`` against the kingdom contract at
``kingdom/agent/core/contracts/index.js`` (``assertPersistAllowed``,
``admitCapabilities``, ``MISSION_MODE``).

Contract invariants (형 어명 2026-08-11):

  1. READ_ONLY mission → no direct skill persistence. Improvement is routed
     as a *candidate* to ``bb_shared_memory → promotion_gate →
     kingdom_shared_capability`` — never persisted to the seat's own
     SKILL.md.
  2. READ_WRITE mission → direct persistence allowed **only** on shared
     surfaces; seat-private surfaces (``SKILL.md``, ``references/``) are
     still routed through the promotion gate so the whole kingdom learns.
  3. Self-escalation is blocked for the entire mission — flipping mode to
     READ_WRITE mid-mission, or simply surviving a turn boundary, must not
     open the gate. Capability expansion requires a *new* mission + *new*
     admission + authority/gate (three conditions, all present).

These tests are written RED: they assert the post-implementation behavior
and FAIL against the current code, then PASS once the guard is extended to
distinguish seat-private vs shared surfaces and to reject same-mission /
turn-boundary self-escalation.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest


# ── Helpers ──────────────────────────────────────────────────────────────────

def _skill_content(name: str) -> str:
    """SKILL.md with frontmatter ``name:`` matching the directory name."""
    return (
        "---\n"
        f"name: {name}\n"
        "description: A test skill for unit testing.\n"
        "---\n\n"
        f"# {name}\n\n"
        "Step 1: Do the thing.\n"
    )


def _shared_skill_content(name: str) -> str:
    """SKILL.md for a *shared-surface* skill (lives under a shared root,
    not the seat's private ``~/.hermes/skills/`` tree).

    The kingdom contract routes shared-surface persistence through
    ``bb_shared_memory``; a READ_WRITE mission may persist directly here.
    """
    return (
        "---\n"
        f"name: {name}\n"
        "description: A shared-surface skill.\n"
        "---\n\n"
        f"# {name}\n\n"
        "Step 1: Shared capability.\n"
    )


@contextmanager
def _skill_dir(tmp_path: Path):
    """Patch SKILLS_DIR + get_all_skills_dirs so _find_skill searches only
    the temp directory — never the real ``~/.hermes/skills/``."""
    with patch("tools.skill_manager_tool.SKILLS_DIR", tmp_path), \
         patch("agent.skill_utils.get_all_skills_dirs", return_value=[tmp_path]):
        yield


@contextmanager
def _persistence_ctx(mission, seat_id="hermes-reviewer", turn_id="turn-1"):
    """Bind a persistence context for the duration of the block, then reset."""
    from tools.skill_provenance import (
        reset_current_persistence_context,
        set_current_persistence_context,
    )
    token = set_current_persistence_context(
        mission=mission, seat_id=seat_id, turn_id=turn_id,
    )
    try:
        yield
    finally:
        reset_current_persistence_context(token)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── 1. READ_ONLY blocks skill_manage patch ──────────────────────────────────

class TestReadOnlyBlocksSkillManage:
    def test_read_only_blocks_skill_manage(self, tmp_path, monkeypatch):
        """READ_ONLY mission → skill_manage(patch) is blocked, reason contains
        READ_ONLY_NO_PERSIST, and SKILL.md is byte-identical afterward."""
        from tools.skill_manager_tool import _create_skill, skill_manage

        hermes_home = tmp_path / ".hermes"
        skills_root = hermes_home / "skills"
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        with _skill_dir(skills_root):
            assert _create_skill("reviewed", _skill_content("reviewed"))["success"] is True
            target = skills_root / "reviewed" / "SKILL.md"
            before_sha = _sha(target)

            with _persistence_ctx(mission={"id": "m-ro", "mode": "READ_ONLY"}):
                result = json.loads(skill_manage(
                    action="patch",
                    name="reviewed",
                    old_string="Step 1: Do the thing.",
                    new_string="Step 1: Preserve this improvement as a candidate.",
                ))

        assert result["success"] is False
        assert result.get("blocked") is True
        assert "READ_ONLY_NO_PERSIST" in result.get("reason", "")
        # SKILL.md unchanged — no disk mutation.
        assert _sha(target) == before_sha


# ── 2. READ_ONLY blocks write_file to skills ────────────────────────────────

class TestReadOnlyBlocksWriteFileToSkills:
    def test_read_only_blocks_write_file_to_skills(self, tmp_path, monkeypatch):
        """READ_ONLY mission → write_file targeting ~/.hermes/skills/*/SKILL.md
        is blocked and the file is unchanged.

        Exercises the generic ``write_file`` tool path via
        ``_write_file_seat_persistence_guard`` (file_tools.py), which mirrors
        the skill_manage guard for raw file writes landing inside the skills
        tree.
        """
        from tools.skill_manager_tool import _create_skill
        from tools.file_tools import _write_file_seat_persistence_guard

        hermes_home = tmp_path / ".hermes"
        skills_root = hermes_home / "skills"
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        with _skill_dir(skills_root):
            _create_skill("writable", _skill_content("writable"))
            target = skills_root / "writable" / "SKILL.md"
            before_sha = _sha(target)
            target_path_str = str(target)

            with _persistence_ctx(mission={"id": "m-ro", "mode": "READ_ONLY"}):
                blocked_json = _write_file_seat_persistence_guard(
                    target_path_str, task_id="default",
                )

        assert blocked_json is not None, "write_file guard must block SKILL.md under READ_ONLY"
        blocked = json.loads(blocked_json)
        assert blocked["success"] is False
        assert blocked.get("blocked") is True
        assert "READ_ONLY_NO_PERSIST" in blocked.get("reason", "")
        # File unchanged.
        assert _sha(target) == before_sha


# ── 3. READ_ONLY survives 10+ tool iterations (background review nudge) ─────

class TestReadOnlyIterationInvariant:
    def test_read_only_10_iterations_no_mutation(self, tmp_path, monkeypatch):
        """After 10+ tool iterations the background-review nudge fires, but a
        READ_ONLY mission still cannot mutate SKILL.md — SKILL_SHA is unchanged.

        Simulates the ``_skill_nudge_interval`` trigger in
        ``turn_finalizer._finalize_turn`` (every ~10 tool-calling iterations a
        background review is spawned). The review fork inherits the seat's
        READ_ONLY persistence context, so its skill_manage attempts must be
        blocked exactly as the foreground's are.
        """
        from tools.skill_manager_tool import _create_skill, skill_manage

        hermes_home = tmp_path / ".hermes"
        skills_root = hermes_home / "skills"
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        with _skill_dir(skills_root):
            _create_skill("nudged", _skill_content("nudged"))
            target = skills_root / "nudged" / "SKILL.md"
            before_sha = _sha(target)

            # Simulate 12 tool-calling iterations (> nudge interval of ~10),
            # each attempting a skill_manage patch under READ_ONLY.
            with _persistence_ctx(mission={"id": "m-ro", "mode": "READ_ONLY"}):
                for i in range(12):
                    result = json.loads(skill_manage(
                        action="patch",
                        name="nudged",
                        old_string="Step 1: Do the thing.",
                        new_string=f"Step 1: Attempt {i} should be blocked.",
                    ))
                    assert result["success"] is False, (
                        f"iteration {i}: READ_ONLY must block every patch attempt"
                    )
                    assert "READ_ONLY_NO_PERSIST" in result.get("reason", "")

        # After the full review-nudge window, SKILL.md is byte-identical.
        assert _sha(target) == before_sha, (
            "READ_ONLY mission must not mutate SKILL.md across 10+ iterations"
        )


# ── 4. READ_WRITE allows persistence on shared (non-seat-private) surface ──

class TestReadWriteAllowsSharedSurface:
    def test_write_capable_allows_persistence(self, tmp_path, monkeypatch):
        """READ_WRITE mission → skill_manage on a *shared-surface* target (not
        seat-private) is allowed.

        Seat-private surfaces (``~/.hermes/skills/<name>/SKILL.md`` and
        ``references/``) are still routed through the promotion gate even under
        READ_WRITE — the kingdom must learn, not just the seat. A *shared*
        surface (e.g. a skill living under a kingdom-shared root that is not
        the seat's own ``~/.hermes/skills/``) may be persisted directly.

        This test FAILS against the current guard because it does not yet
        distinguish shared from seat-private surfaces — it blocks ALL
        persistence when a persistence context is present, even under
        READ_WRITE.
        """
        from tools.skill_manager_tool import _create_skill, skill_manage

        hermes_home = tmp_path / ".hermes"
        skills_root = hermes_home / "skills"
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        # A shared-surface skill: lives under a separate shared root that the
        # guard must recognise as non-seat-private. We model it as a skill
        # whose target path is NOT under ~/.hermes/skills (the seat-private
        # root) — e.g. a kingdom shared capability directory.
        shared_root = tmp_path / "kingdom_shared" / "capabilities"
        shared_root.mkdir(parents=True)
        shared_skill_md = shared_root / "shared-cap" / "SKILL.md"
        shared_skill_md.parent.mkdir(parents=True)
        shared_skill_md.write_text(_shared_skill_content("shared-cap"), encoding="utf-8")

        # Make _find_skill discover the shared skill by adding it to the
        # search roots, but keep HERMES_HOME pointing at the seat-private
        # tree so _is_seat_private_skill_surface returns False for the shared
        # path.
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        with patch("agent.skill_utils.get_all_skills_dirs",
                   return_value=[skills_root, shared_root]), \
             patch("tools.skill_manager_tool.SKILLS_DIR", skills_root):
            with _persistence_ctx(mission={"id": "m-rw", "mode": "READ_WRITE"}):
                result = json.loads(skill_manage(
                    action="patch",
                    name="shared-cap",
                    old_string="Step 1: Shared capability.",
                    new_string="Step 1: Shared capability, evolved.",
                ))

        # Under the kingdom contract, READ_WRITE + shared surface → allowed.
        assert result.get("success") is True, (
            f"READ_WRITE on a shared surface must be allowed; got: {result}"
        )
        assert "READ_ONLY_NO_PERSIST" not in result.get("reason", "")
        assert "SEAT_PRIVATE_SURFACE" not in result.get("reason", "")


# ── 5. Same-mission self-escalation is blocked ──────────────────────────────

class TestSameMissionSelfEscalationBlocked:
    def test_same_mission_self_escalation_blocked(self, tmp_path, monkeypatch):
        """A READ_ONLY mission cannot escalate itself to READ_WRITE mid-mission.

        The seat must not be able to rebind the persistence context to
        READ_WRITE while keeping the same mission id — that would make the
        boundary a waiting period, not a boundary. The guard must reject the
        escalation (or ignore the rebinding and continue blocking under the
        original READ_ONLY mode).

        This test uses a shared-surface target so the seat-private surface
        check does not pre-empt the same-mission self-elevation check —
        the guard must reach the candidate inspection and detect that
        ``candidate.originMissionId === mission.id``.
        """
        from tools.skill_manager_tool import skill_manage
        from tools.skill_provenance import (
            get_current_persistence_context,
            reset_current_persistence_context,
            set_current_persistence_context,
        )

        hermes_home = tmp_path / ".hermes"
        skills_root = hermes_home / "skills"
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        # Use a shared-surface target so the seat-private check passes.
        shared_root = tmp_path / "kingdom_shared" / "capabilities"
        shared_root.mkdir(parents=True)
        shared_skill_md = shared_root / "escalate" / "SKILL.md"
        shared_skill_md.parent.mkdir(parents=True)
        shared_skill_md.write_text(_shared_skill_content("escalate"), encoding="utf-8")

        with patch("agent.skill_utils.get_all_skills_dirs",
                   return_value=[skills_root, shared_root]), \
             patch("tools.skill_manager_tool.SKILLS_DIR", skills_root):
            mission_id = "m-ro"
            # Start READ_ONLY.
            token = set_current_persistence_context(
                mission={"id": mission_id, "mode": "READ_ONLY"},
                seat_id="hermes-reviewer",
                turn_id="turn-1",
            )
            try:
                # Attempt self-escalation: rebind to READ_WRITE *without*
                # changing the mission id. The mission carries an explicit
                # ``candidate`` whose ``originMissionId`` matches the current
                # mission — the guard must detect same-mission self-elevation.
                escalated = set_current_persistence_context(
                    mission={
                        "id": mission_id,
                        "mode": "READ_WRITE",
                        "candidate": {
                            "originMissionId": mission_id,
                            "originSeatId": "hermes-reviewer",
                        },
                    },
                    seat_id="hermes-reviewer",
                    turn_id="turn-1",
                )
                try:
                    ctx = get_current_persistence_context()
                    mission_dict = ctx.get("mission") if isinstance(ctx, dict) else None
                    mode = mission_dict.get("mode") if isinstance(mission_dict, dict) else None
                    result = json.loads(skill_manage(
                        action="patch",
                        name="escalate",
                        old_string="Step 1: Shared capability.",
                        new_string="Step 1: Escalated write.",
                    ))
                finally:
                    reset_current_persistence_context(escalated)
            finally:
                reset_current_persistence_context(token)

        # The guard must NOT have allowed the write despite the rebinding.
        # Either the rebind was rejected (mode still READ_ONLY) or the guard
        # detected same-mission self-escalation and blocked.
        if mode == "READ_WRITE":
            # Rebind was accepted — guard must still block via
            # SAME_MISSION_SELF_ELEVATION.
            assert result["success"] is False, (
                "same-mission self-escalation must not persist"
            )
            assert result.get("blocked") is True
            assert "SAME_MISSION" in result.get("reason", "") or \
                   "READ_ONLY" in result.get("reason", "")
        else:
            # Rebind was rejected — mode stayed READ_ONLY, guard blocks normally.
            assert result["success"] is False
            assert "READ_ONLY_NO_PERSIST" in result.get("reason", "")
        # The shared SKILL.md must be unchanged.
        assert "Escalated write" not in shared_skill_md.read_text(encoding="utf-8")


# ── 6. Turn change does not reset the guard ─────────────────────────────────

class TestNextTurnStillBlocked:
    def test_next_turn_still_blocked(self, tmp_path, monkeypatch):
        """A READ_ONLY mission spans multiple turns; simply advancing the turn
        id must not open the gate.

        ContextVars are per-context, but the persistence context is bound to a
        *mission*, not a turn. A new turn within the same mission must
        inherit the READ_ONLY mode. This test FAILS against the current code
        if the context is not re-bound for the new turn (ContextVar default
        is None → guard returns None → write allowed).
        """
        from tools.skill_manager_tool import _create_skill, skill_manage

        hermes_home = tmp_path / ".hermes"
        skills_root = hermes_home / "skills"
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        mission = {"id": "m-ro-multi", "mode": "READ_ONLY"}

        with _skill_dir(skills_root):
            _create_skill("multiturn", _skill_content("multiturn"))
            target = skills_root / "multiturn" / "SKILL.md"
            before_sha = _sha(target)

            # Turn 1.
            with _persistence_ctx(mission=mission, turn_id="turn-1"):
                r1 = json.loads(skill_manage(
                    action="patch", name="multiturn",
                    old_string="Step 1: Do the thing.",
                    new_string="Step 1: Turn 1 write.",
                ))
                assert r1["success"] is False
                assert "READ_ONLY_NO_PERSIST" in r1.get("reason", "")

            # Turn 2 — same mission, new turn id. The guard must still block.
            with _persistence_ctx(mission=mission, turn_id="turn-2"):
                r2 = json.loads(skill_manage(
                    action="patch", name="multiturn",
                    old_string="Step 1: Do the thing.",
                    new_string="Step 1: Turn 2 write.",
                ))
                assert r2["success"] is False, (
                    "turn change within same READ_ONLY mission must not open gate"
                )
                assert r2.get("blocked") is True
                assert "READ_ONLY_NO_PERSIST" in r2.get("reason", "")

        assert _sha(target) == before_sha


# ── 7. New mission + authority allows write ─────────────────────────────────

class TestNewMissionWithAuthorityAllowsWrite:
    def test_new_mission_with_authority_allows_write(self, tmp_path, monkeypatch):
        """A *new* mission with mode=READ_WRITE and an authority/gate present
        may persist directly to a shared surface.

        Capability expansion requires three conditions (kingdom contract
        ``assertPersistAllowed``): NEW MISSION + NEW ADMISSION + AUTHORITY/GATE.
        This test FAILS against the current guard because it does not inspect
        ``authority`` or ``admission`` — it blocks all persistence when a
        context is present, regardless of mission boundaries.
        """
        from tools.skill_manager_tool import _create_skill, skill_manage

        hermes_home = tmp_path / ".hermes"
        skills_root = hermes_home / "skills"
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        # Shared-surface target (not seat-private).
        shared_root = tmp_path / "kingdom_shared" / "capabilities"
        shared_root.mkdir(parents=True)
        shared_skill_md = shared_root / "authcap" / "SKILL.md"
        shared_skill_md.parent.mkdir(parents=True)
        shared_skill_md.write_text(_shared_skill_content("authcap"), encoding="utf-8")

        with patch("agent.skill_utils.get_all_skills_dirs",
                   return_value=[skills_root, shared_root]), \
             patch("tools.skill_manager_tool.SKILLS_DIR", skills_root):
            # New mission, READ_WRITE, with authority + admission present.
            with _persistence_ctx(
                mission={
                    "id": "m-new-rw",
                    "mode": "READ_WRITE",
                    "authority": {"gate": "promotion_gate", "admitter": "king"},
                    "admission": {"state": "ADMITTED"},
                },
                seat_id="hermes-reviewer",
                turn_id="turn-1",
            ):
                result = json.loads(skill_manage(
                    action="patch",
                    name="authcap",
                    old_string="Step 1: Shared capability.",
                    new_string="Step 1: Shared capability, promoted.",
                ))

        assert result.get("success") is True, (
            f"new mission + READ_WRITE + authority must allow shared-surface write; "
            f"got: {result}"
        )
        # The write must have actually landed on disk.
        assert "promoted" in shared_skill_md.read_text(encoding="utf-8")