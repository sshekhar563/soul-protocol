# tests/test_consent/test_consent_third_review.py — Regression tests for the
#   third #326 review.
# Created: 2026-12-23 — Edit-then-prune can't un-revoke a pass (the signed
#   revoke is copied back onto the pass at load), reseal lines don't pile up
#   over repeated prune-then-save rounds, the reseal reason fits keyless
#   revokes too, and passes that were never revoked stay active.
# Updated: 2026-12-29 (#326 fourth review) — an owner reason starting with
#   "resealed" is not mistaken for a reseal line.

from __future__ import annotations

import json
from pathlib import Path

import pytest

from soul_protocol.runtime.consent.service import RESEAL_REASON
from soul_protocol.runtime.exceptions import ConsentDeniedError
from soul_protocol.runtime.soul import Soul


async def _soul() -> Soul:
    soul = await Soul.birth("Third")
    await soul.remember("User has a knee injury", domain="health")
    return soul


async def _refused(coro) -> str:
    with pytest.raises(ConsentDeniedError) as info:
        await coro
    return info.value.reason


def _unrevoke_in_file(soul_dir: Path) -> None:
    consent_file = soul_dir / "consent" / "consent.json"
    data = json.loads(consent_file.read_text())
    for p in data["passes"]:
        p["revoked_at"] = None
        p["revoke_reason"] = ""
    data["events"] = [e for e in data["events"] if e["kind"] != "revoke"]
    consent_file.write_text(json.dumps(data))


async def test_edit_file_then_prune_does_not_unrevoke(tmp_path):
    """The reviewer's repro: edit the file first, prune the chain second."""
    soul_dir = tmp_path / "s"
    soul = await _soul()
    revoked, token = soul.consent.grant("fit", ["health"], duration="1d")
    _, other = soul.consent.grant("coach", ["health"], duration="1d")
    soul.consent.revoke(revoked.id)
    await soul.save_local(soul_dir)

    _unrevoke_in_file(soul_dir)

    reloaded = await Soul.awaken(str(soul_dir))
    reloaded.trust_chain_manager.max_entries = 10
    for _ in range(25):
        await reloaded.consent.session(other).recall("knee")
    assert not reloaded.consent.chain_revoked(reloaded.consent.get(revoked.id))  # pruned

    assert await _refused(reloaded.consent.session(token).recall("knee")) == "revoked"
    assert revoked.id not in [p.id for p in reloaded.consent.passes()]

    # And it survives another save and load.
    await reloaded.save_local(soul_dir)
    again = await Soul.awaken(str(soul_dir))
    assert await _refused(again.consent.session(token).recall("knee")) == "revoked"


async def test_restore_sets_revoked_at_from_the_chain(tmp_path):
    soul_dir = tmp_path / "s"
    soul = await _soul()
    consent_pass, _ = soul.consent.grant("fit", ["health"], duration="1d")
    soul.consent.revoke(consent_pass.id)
    revoked_at = consent_pass.revoked_at
    await soul.save_local(soul_dir)
    _unrevoke_in_file(soul_dir)

    reloaded = await Soul.awaken(str(soul_dir))
    restored = reloaded.consent.get(consent_pass.id)
    assert restored.revoked_at == revoked_at
    assert reloaded.consent.status(restored) == "revoked"


async def test_never_revoked_pass_stays_active_after_load(tmp_path):
    soul = await _soul()
    consent_pass, token = soul.consent.grant("fit", ["health"], duration="1d")
    await soul.save_local(tmp_path / "s")

    reloaded = await Soul.awaken(str(tmp_path / "s"))
    assert reloaded.consent.get(consent_pass.id).revoked_at is None
    assert await reloaded.consent.session(token).recall("knee")


async def test_reseal_lines_do_not_pile_up(tmp_path):
    """Five prune-then-save rounds leave the original revoke plus one reseal."""
    soul_dir = tmp_path / "s"
    soul = await _soul()
    soul.trust_chain_manager.max_entries = 10
    revoked, _ = soul.consent.grant("fit", ["health"], duration="1d")
    _, other = soul.consent.grant("coach", ["health"], duration="1d")
    soul.consent.revoke(revoked.id)

    for _ in range(5):
        for _ in range(25):
            await soul.consent.session(other).recall("knee")
        await soul.save_local(soul_dir)

    lines = soul.consent.registry.events(pass_id=revoked.id, kind="revoke")
    assert len(lines) == 2
    reseal, original = lines  # newest first
    assert reseal.reason == RESEAL_REASON
    assert not original.reason.startswith("resealed")
    assert soul.consent.chain_revoked(revoked)
    assert soul.consent.verify()["ok"] is True


def test_reseal_reason_fits_keyless_revokes():
    assert "pruning" not in RESEAL_REASON
    assert RESEAL_REASON.startswith("resealed")


async def test_owner_reason_starting_with_resealed_is_kept(tmp_path):
    """An owner's own revoke line is never dropped as a stale reseal, even if
    its reason starts with "resealed" (#326 fourth review)."""
    soul = await _soul()
    soul.trust_chain_manager.max_entries = 10
    revoked, _ = soul.consent.grant("fit", ["health"], duration="1d")
    _, other = soul.consent.grant("coach", ["health"], duration="1d")
    soul.consent.revoke(revoked.id, reason="resealed by owner note")

    for _ in range(3):
        for _ in range(25):
            await soul.consent.session(other).recall("knee")
        await soul.save_local(tmp_path / "s")

    reasons = [e.reason for e in soul.consent.registry.events(pass_id=revoked.id, kind="revoke")]
    assert reasons == [RESEAL_REASON, "resealed by owner note"]
