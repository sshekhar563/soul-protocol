# tests/test_consent/test_consent_second_review.py — Regression tests for the
#   second #326 review.
# Created: 2026-12-20 — No public clock (`now`) on the consent API, revoke
#   resealed after chain pruning, keyless revokes reported as unsigned, the
#   per-pass log cap, revoke across two loaded instances (documents the
#   one-writer limit), expired-token floods, `consent list` status after the
#   file is edited, and `soul consent grant` on a keyless .soul through the CLI.

from __future__ import annotations

import asyncio
import inspect
import json
from datetime import timedelta
from pathlib import Path

import pytest
from click.testing import CliRunner

from soul_protocol.cli.main import cli
from soul_protocol.runtime.consent import ConsentManager
from soul_protocol.runtime.consent.service import ConsentSession
from soul_protocol.runtime.exceptions import ConsentDeniedError
from soul_protocol.runtime.soul import Soul


async def _soul() -> Soul:
    soul = await Soul.birth("Second")
    await soul.remember("User has a knee injury", domain="health")
    await soul.remember("User salary is 80000 rupees", domain="finance")
    return soul


async def _refused(coro) -> str:
    with pytest.raises(ConsentDeniedError) as info:
        await coro
    return info.value.reason


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


# ---------- The clock is private ----------


@pytest.mark.parametrize(
    "method",
    [
        ConsentManager.grant,
        ConsentManager.revoke,
        ConsentSession.current_pass,
        ConsentSession.recall,
        ConsentSession.remember,
    ],
)
def test_consent_api_takes_no_caller_clock(method):
    assert "now" not in inspect.signature(method).parameters


async def test_expired_pass_cannot_be_read_by_picking_an_earlier_time():
    soul = await _soul()
    consent_pass, token = soul.consent.grant("fit", ["health"], duration="1h")
    soul.consent._clock = lambda: consent_pass.expires_at + timedelta(seconds=1)
    session = soul.consent.session(token)
    assert await _refused(session.recall("knee")) == "expired"
    with pytest.raises(TypeError):
        await session.recall("knee", now=consent_pass.issued_at)  # type: ignore[call-arg]


async def test_revoke_keeps_the_chain_valid():
    soul = await _soul()
    consent_pass, _ = soul.consent.grant("fit", ["health"], duration="1d")
    soul.consent.revoke(consent_pass.id)
    assert soul.verify_chain() == (True, None)


async def test_expired_token_flood_adds_one_chain_entry():
    soul = await _soul()
    soul.consent.registry.max_events = 50
    consent_pass, token = soul.consent.grant("fit", ["health"], duration="1h")
    await soul.consent.session(token).recall("knee")
    soul.consent._clock = lambda: consent_pass.expires_at + timedelta(minutes=1)
    chain_before = soul.trust_chain.length

    for _ in range(1100):
        assert await _refused(soul.consent.session(token).recall("knee")) == "expired"

    assert soul.trust_chain.length == chain_before + 1
    assert [e.kind for e in soul.consent.events()] == ["denied", "read", "grant"]
    report = soul.consent.verify()
    assert report["ok"] is True
    assert report["pending_denials"] == 1099


# ---------- Chain pruning can't be used to un-revoke ----------


async def _pruned_revoked_soul(soul_dir: Path) -> str:
    """Revoke a pass, push its consent.revoke out of a tiny chain, then save."""
    soul = await _soul()
    soul.trust_chain_manager.max_entries = 10
    revoked, token = soul.consent.grant("fit", ["health"], duration="1d")
    soul.consent.revoke(revoked.id)
    _, other = soul.consent.grant("coach", ["health"], duration="1d")
    for _ in range(25):
        await soul.consent.session(other).recall("knee")
    assert not soul.consent.chain_revoked(revoked)  # the signed revoke was pruned
    await soul.save_local(soul_dir)
    return token


def _unrevoke_in_file(soul_dir: Path) -> None:
    consent_file = soul_dir / "consent" / "consent.json"
    data = json.loads(consent_file.read_text())
    for p in data["passes"]:
        p["revoked_at"] = None
        p["revoke_reason"] = ""
    data["events"] = [e for e in data["events"] if e["kind"] != "revoke"]
    consent_file.write_text(json.dumps(data))


async def test_prune_then_edit_file_does_not_unrevoke(tmp_path):
    soul_dir = tmp_path / "s"
    token = await _pruned_revoked_soul(soul_dir)
    _unrevoke_in_file(soul_dir)

    reloaded = await Soul.awaken(str(soul_dir))
    assert await _refused(reloaded.consent.session(token).recall("knee")) == "revoked"


def test_list_shows_chain_revoked_pass_as_revoked(tmp_path):
    async def build() -> None:
        soul = await _soul()
        consent_pass, _ = soul.consent.grant("fit", ["health"], duration="1d")
        soul.consent.revoke(consent_pass.id)
        await soul.save_local(tmp_path / "s")

    _run(build())
    _unrevoke_in_file(tmp_path / "s")

    result = CliRunner().invoke(cli, ["consent", "list", str(tmp_path / "s"), "--all", "--json"])
    assert result.exit_code == 0, result.output
    views = json.loads(result.output)["passes"]
    assert [v["status"] for v in views] == ["revoked"]
    # And it is not listed as active.
    active = CliRunner().invoke(cli, ["consent", "list", str(tmp_path / "s"), "--json"])
    assert json.loads(active.output)["passes"] == []


# ---------- Keyless souls ----------


async def test_keyless_revoke_is_unsigned_not_unverified(tmp_path):
    soul = await _soul()
    consent_pass, _ = soul.consent.grant("fit", ["health"], duration="1d")
    path = tmp_path / "shared.soul"
    await soul.export(path, include_keys=False)

    keyless = await Soul.awaken(str(path))
    assert not keyless.can_sign
    keyless.consent.revoke(consent_pass.id)
    report = keyless.consent.verify()
    assert report["unsigned"] == 1
    assert report["unverified"] == 0
    assert report["ok"] is True


async def test_unsigned_grant_line_still_fails_verify():
    """Only revokes and refusals may be unsigned; an unsigned grant is an edit."""
    soul = await _soul()
    soul.consent.grant("fit", ["health"], duration="1d")
    soul.consent.registry.events(kind="grant")[0].chain_seq = None
    report = soul.consent.verify()
    assert report["unverified"] == 1
    assert report["ok"] is False


def test_cli_keyless_zip_revoke_then_verify_passes(tmp_path):
    async def build() -> tuple[Path, str]:
        soul = await _soul()
        consent_pass, _ = soul.consent.grant("fit", ["health"], duration="1d")
        path = tmp_path / "shared.soul"
        await soul.export(path, include_keys=False)
        return path, consent_pass.id

    path, pass_id = _run(build())
    runner = CliRunner()
    revoke = runner.invoke(cli, ["consent", "revoke", str(path), pass_id])
    assert revoke.exit_code == 0, revoke.output
    verify = runner.invoke(cli, ["consent", "log", str(path), "--verify"])
    assert verify.exit_code == 0, verify.output
    assert "never signed" in verify.output


def test_cli_grant_on_keyless_zip_is_refused(tmp_path):
    async def build() -> Path:
        soul = await _soul()
        path = tmp_path / "shared.soul"
        await soul.export(path, include_keys=False)
        return path

    path = _run(build())
    result = CliRunner().invoke(
        cli, ["consent", "grant", str(path), "--app", "fit", "--domain", "health", "--for", "1d"]
    )
    assert result.exit_code != 0
    assert "private key" in result.output


# ---------- Per-pass log cap ----------


async def test_one_busy_app_does_not_push_out_another_apps_lines():
    soul = await _soul()
    soul.consent.registry.max_events = 50
    _, quiet = soul.consent.grant("quiet", ["health"], duration="1d")
    _, busy = soul.consent.grant("busy", ["health"], duration="1d")
    await soul.consent.session(quiet).recall("knee")
    for _ in range(80):
        await soul.consent.session(busy).recall("knee")

    assert [e.kind for e in soul.consent.events(app_id="quiet")] == ["read", "grant"]
    busy_reads = [e for e in soul.consent.events(app_id="busy") if e.kind == "read"]
    assert len(busy_reads) <= int(50 * 1.1)
    assert soul.consent.verify()["ok"] is True


# ---------- Revoke across two loaded instances ----------


async def test_revoke_reaches_instances_loaded_after_it(tmp_path):
    soul = await _soul()
    consent_pass, token = soul.consent.grant("fit", ["health"], duration="1d")
    soul_dir = tmp_path / "s"
    await soul.save_local(soul_dir)

    already_loaded = await Soul.awaken(str(soul_dir))
    revoker = await Soul.awaken(str(soul_dir))
    revoker.consent.revoke(consent_pass.id)
    await revoker.save_local(soul_dir)

    loaded_after = await Soul.awaken(str(soul_dir))
    assert await _refused(loaded_after.consent.session(token).recall("knee")) == "revoked"

    # Known limit (docs/consent-passes.md, Limits): an instance loaded before
    # the revoke keeps its own copy and still serves the pass. Reloading
    # before each check and save is the follow-up fix; flip this then.
    assert await already_loaded.consent.session(token).recall("knee")
