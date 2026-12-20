# tests/test_mcp/test_zip_save_keys.py — MCP saves of .soul zips and the private key.
# Created: 2026-11-25 — A zip that had keys/private.key keeps it after an MCP
#   save (so the soul can still sign); a zip without one stays without one.
# Updated: 2026-12-20 (#332 review) — Tests go through the MCP tools with
#   Client(mcp) (soul_save and shutdown auto-save) instead of the private
#   helper. Adds the "no keyed file at the destination" cases (born soul, new
#   path — still saved without the key, and the registry follows the new path),
#   saving over an encrypted archive (no plaintext key written), and the
#   stderr warning when the existing zip can't be read.

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("fastmcp", reason="fastmcp required for MCP server tests")

from fastmcp import Client  # noqa: E402

import soul_protocol.mcp.server as server_module  # noqa: E402
from soul_protocol.mcp.server import mcp  # noqa: E402
from soul_protocol.runtime.soul import Soul  # noqa: E402
from soul_protocol.runtime.types import Interaction  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_registry(tmp_path, monkeypatch):
    """Fresh registry, no real SOUL_DIR/SOUL_PATH, fake home."""
    server_module._registry.clear()
    monkeypatch.delenv("SOUL_DIR", raising=False)
    monkeypatch.delenv("SOUL_PATH", raising=False)
    monkeypatch.chdir(tmp_path)
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    yield
    server_module._registry.clear()


def _names(path) -> list[str]:
    with zipfile.ZipFile(path) as zf:
        return zf.namelist()


def _has_private_key(path) -> bool:
    return "keys/private.key" in _names(path)


async def _can_sign(path) -> bool:
    soul = await Soul.awaken(str(path))
    before = soul.trust_chain.length
    await soul.observe(Interaction(user_input="I moved to Pune", agent_output="Noted."))
    return soul.trust_chain.length > before


async def _zip_on_disk(path: Path, *, include_keys: bool, password: str | None = None) -> None:
    soul = await Soul.birth("Keys")
    await soul.export(path, include_keys=include_keys, password=password)


async def _call(client: Client, tool: str, args: dict | None = None) -> dict:
    return json.loads((await client.call_tool(tool, args or {})).data)


# --- Saving over the zip the soul was loaded from -------------------------


@pytest.mark.parametrize("had_key", [True, False])
async def test_soul_save_keeps_key_state_of_loaded_zip(tmp_path, monkeypatch, had_key):
    path = tmp_path / "s.soul"
    await _zip_on_disk(path, include_keys=had_key)
    monkeypatch.setenv("SOUL_PATH", str(path))

    async with Client(mcp) as client:
        await _call(client, "soul_remember", {"content": "a new fact"})
        data = await _call(client, "soul_save")

    assert data["path"] == str(path)
    assert _has_private_key(path) is had_key
    # With the key kept, the reloaded soul can still sign trust-chain entries.
    assert await _can_sign(path) is had_key


@pytest.mark.parametrize("had_key", [True, False])
async def test_shutdown_auto_save_keeps_key_state(tmp_path, monkeypatch, had_key):
    path = tmp_path / "s.soul"
    await _zip_on_disk(path, include_keys=had_key)
    monkeypatch.setenv("SOUL_PATH", str(path))

    async with Client(mcp) as client:
        # Marks the soul modified; the lifespan auto-saves it on shutdown.
        await _call(client, "soul_remember", {"content": "a new fact"})

    soul = await Soul.awaken(str(path))
    assert any("a new fact" in f.content for f in soul.memory.semantic_facts())
    assert _has_private_key(path) is had_key


# --- No keyed file at the destination yet ---------------------------------
# Current policy: the key is kept only if the zip already on disk had one, so
# these cases are written WITHOUT the key. If the policy changes, these tests
# are the ones to update.


async def test_born_soul_saved_to_new_zip_has_no_key(tmp_path):
    path = tmp_path / "born.soul"
    async with Client(mcp) as client:
        await _call(client, "soul_birth", {"name": "Born"})
        await _call(client, "soul_save", {"path": str(path)})
        # A second save sees a keyless file, so it stays keyless.
        await _call(client, "soul_remember", {"content": "another fact"})
        await _call(client, "soul_save", {"path": str(path)})

    assert path.exists()
    assert not _has_private_key(path)


async def test_keyed_zip_saved_to_new_path_has_no_key(tmp_path, monkeypatch):
    original = tmp_path / "original.soul"
    copy = tmp_path / "copy.soul"
    await _zip_on_disk(original, include_keys=True)
    monkeypatch.setenv("SOUL_PATH", str(original))

    async with Client(mcp) as client:
        await _call(client, "soul_save", {"path": str(copy)})
        souls = (await _call(client, "soul_list"))["souls"]

    assert _has_private_key(original)  # untouched
    assert not _has_private_key(copy)
    # soul_save points the registry at the new (keyless) copy.
    assert souls[0]["path"] == str(copy)


# --- Files at the destination the server must not trust -------------------


async def test_save_over_encrypted_archive_writes_no_plaintext_key(tmp_path):
    path = tmp_path / "enc.soul"
    await _zip_on_disk(path, include_keys=True, password="pw")
    assert "keys/private.key.enc" in _names(path)

    async with Client(mcp) as client:
        await _call(client, "soul_birth", {"name": "Enc"})
        await _call(client, "soul_save", {"path": str(path)})

    assert "keys/private.key" not in _names(path)


async def test_unreadable_zip_warns_and_saves_without_key(tmp_path, capsys):
    path = tmp_path / "corrupt.soul"
    path.write_bytes(b"not a zip file")

    async with Client(mcp) as client:
        await _call(client, "soul_birth", {"name": "Corrupt"})
        await _call(client, "soul_save", {"path": str(path)})

    err = capsys.readouterr().err
    assert "could not read" in err and str(path) in err
    assert not _has_private_key(path)
