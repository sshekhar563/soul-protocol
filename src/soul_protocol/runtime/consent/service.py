# consent/service.py — Issue, revoke and enforce consent passes on a Soul.
# Created: 2026-11-14 — Signed passes, a consent.grant / consent.revoke chain
#   entry per lifecycle change, and ConsentSession: the app-side view that
#   re-checks the pass on every call and signs each read/write.
# Updated: 2026-11-25 (#326 review) — All consent API lives on
#   ConsentManager (``soul.consent``) instead of nine Soul members.
#   Revocation is checked against the signed consent.revoke chain entry, not
#   only the editable consent file. Only the soul's current key is trusted
#   (rotating the key invalidates outstanding passes). Repeated denials for a
#   pass are rate-limited and unknown tokens are only counted, so no token
#   holder can flush the log. Log trims are signed (consent.trim). Recall
#   reuses DomainIsolationMiddleware. App writes are tagged provenance=AGENT
#   with source "app:<id>", social writes are refused, and a write that can't
#   be audited is purged (chain-recorded) on any error.
# Updated: 2026-12-20 (#326 second review) — No public ``now`` argument: the
#   clock is a private hook on ConsentManager (``_clock``), so a caller can't
#   read with an expired pass, dodge the denial fold, or back-date a revoke
#   and break verify_chain(). reseal_revocations() signs a fresh
#   consent.revoke for any revoked pass whose signed revoke was removed by
#   chain pruning (run before every save), so editing the file can't
#   un-revoke it. passes()/status() report a pass as revoked when the signed
#   chain says so, even if ``revoked_at`` was edited out of the file.
# Updated: 2026-12-23 (#326 third review) — restore_chain_revocations() runs at
#   load and copies a signed revoke back onto a pass the file shows as active,
#   closing edit-then-prune. Reseal reason is "no signed revoke on the chain"
#   (also true for keyless revokes), and each pass keeps at most one reseal line.
# Updated: 2026-12-29 (#326 fourth review) — RESEAL_REASON lives in registry
#   (matched exactly there); restore_chain_revocations() documents that it
#   doesn't re-verify chain signatures, which can only ever revoke.

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from soul_protocol.spec.memory import MemoryProvenance
from soul_protocol.spec.trust import compute_payload_hash

from ..exceptions import ConsentDeniedError, ConsentError
from ..middleware.domain_isolation import DomainIsolationMiddleware
from ..types import MemoryType
from .models import (
    APP_ID_PATTERN,
    MAX_PASS_DURATION,
    ConsentAccess,
    ConsentEvent,
    ConsentPass,
    TrimRecord,
    as_utc,
    hash_token,
    new_pass_id,
    new_token,
    parse_duration,
    utc_now,
)
from .registry import RESEAL_REASON, ConsentRegistry

if TYPE_CHECKING:
    from ..soul import Soul
    from ..types import MemoryEntry

logger = logging.getLogger(__name__)

#: Bond strength used for consented reads. The pass is the owner's explicit
#: permission, so BONDED memories in the granted domains are visible.
#: PRIVATE memories are never returned to an app (requester_id is set).
CONSENT_BOND_STRENGTH = 100.0

#: Upper bound on results per consented recall.
MAX_RECALL_LIMIT = 100

#: Memory types an app may write. Social memories are relationship state
#: owned by the soul, and a consented recall would never return them.
WRITABLE_TYPES = (MemoryType.SEMANTIC, MemoryType.EPISODIC, MemoryType.PROCEDURAL)

#: Caps on request-supplied domain names echoed into denial lines.
_MAX_LOGGED_DOMAINS = 20
_MAX_DOMAIN_CHARS = 100


def _actor(app_id: str) -> str:
    return f"app:{app_id}"


def _clean_domains(domains: Sequence[str]) -> list[str]:
    if isinstance(domains, str):
        domains = [domains]
    cleaned: list[str] = []
    for raw in domains or []:
        if not isinstance(raw, str):
            raise ConsentError(f"Domain names must be strings, got {raw!r}.")
        domain = raw.strip()
        if not domain:
            raise ConsentError("Domain names cannot be empty.")
        if domain == "*":
            raise ConsentError("Wildcard '*' is not allowed. List each domain the app may use.")
        if domain not in cleaned:
            cleaned.append(domain)
    if not cleaned:
        raise ConsentError("A consent pass needs at least one domain.")
    return cleaned


class ConsentManager:
    """Owner-side consent API for one soul, reached as ``soul.consent``."""

    def __init__(self, soul: Soul, registry: ConsentRegistry | None = None) -> None:
        self._soul = soul
        self.registry = registry or ConsentRegistry()
        #: Private clock. Tests replace it; callers can't pass a time in, so
        #: nobody can pick the clock an expiry or revoke is checked against.
        self._clock: Callable[[], datetime] = utc_now

    def _now(self) -> datetime:
        return as_utc(self._clock())

    # ---------- Owner API ----------

    def grant(
        self,
        app_id: str,
        domains: Sequence[str],
        *,
        duration: timedelta | str | None = None,
        expires_at: datetime | None = None,
        access: ConsentAccess = "read",
        note: str = "",
    ) -> tuple[ConsentPass, str]:
        """Let ``app_id`` use ``domains`` until the pass expires or is revoked.

        Give exactly one of ``duration`` (a timedelta or text like ``"7d"``)
        or ``expires_at``. Returns ``(pass, token)``. Hand the token to the
        app; only its hash is stored, so it cannot be shown again. Signed
        onto the trust chain as ``consent.grant``.
        """
        app_id = (app_id or "").strip()
        if not APP_ID_PATTERN.match(app_id):
            raise ConsentError(
                f"Invalid app id {app_id!r}. Use 1-100 letters, digits, '.', '_', ':', '@' "
                "or '-', starting with a letter or digit."
            )
        if access not in ("read", "read_write"):
            raise ConsentError(f"Invalid access {access!r}. Use 'read' or 'read_write'.")
        clean_domains = _clean_domains(domains)
        if isinstance(duration, str):
            try:
                duration = parse_duration(duration)
            except ValueError as exc:
                raise ConsentError(str(exc)) from exc
        if (duration is None) == (expires_at is None):
            raise ConsentError("Give exactly one of duration or expires_at.")
        if not self._soul.can_sign:
            raise ConsentError(
                "This soul was loaded without its private key, so it cannot sign a "
                "consent pass. Load it with its keys to grant access."
            )

        issued_at = self._now()
        expiry = issued_at + duration if duration is not None else as_utc(expires_at)
        if expiry <= issued_at:
            raise ConsentError("The pass must expire in the future.")
        if expiry - issued_at > MAX_PASS_DURATION:
            raise ConsentError("A pass cannot last longer than 365 days.")

        self.registry.prune_inactive(issued_at)
        token = new_token()
        provider = self._soul.trust_chain_manager.provider
        consent_pass = ConsentPass(
            id=new_pass_id(),
            app_id=app_id,
            domains=clean_domains,
            access=access,
            issued_at=issued_at,
            expires_at=expiry,
            note=(note or "").strip(),
            token_hash=hash_token(token),
            soul_did=self._soul.did,
            public_key=provider.public_key,
        )
        consent_pass.signature = provider.sign(consent_pass.signing_message())

        self._record(
            ConsentEvent(
                kind="grant",
                at=issued_at,
                pass_id=consent_pass.id,
                app_id=app_id,
                domains=clean_domains,
                reason=f"access={access}; expires_at={expiry.isoformat()}",
            ),
            require_signature=True,
        )
        self.registry.add(consent_pass)
        return consent_pass, token

    def revoke(self, pass_id: str, *, reason: str = "") -> ConsentPass:
        """Revoke a pass now. Works without the private key (then unsigned).

        Takes effect immediately in this process, and in any process that
        loads the soul after it is saved. A process that already had the soul
        loaded keeps its own copy and doesn't see the revoke (one writer at a
        time; see docs/consent-passes.md, Limits).
        """
        consent_pass = self.registry.get(pass_id)
        if consent_pass is None:
            raise ConsentError(f"No consent pass with id {pass_id!r}.")
        if consent_pass.revoked_at is not None:
            return consent_pass
        at = self._now()
        consent_pass.revoked_at = at
        consent_pass.revoke_reason = (reason or "").strip()
        self._record(
            ConsentEvent(
                kind="revoke",
                at=at,
                pass_id=consent_pass.id,
                app_id=consent_pass.app_id,
                domains=list(consent_pass.domains),
                reason=consent_pass.revoke_reason,
            ),
            require_signature=False,
        )
        return consent_pass

    def session(self, token: str) -> ConsentSession:
        """The app-side view of the soul for ``token``. Checked on every call."""
        return ConsentSession(self, token)

    def get(self, pass_id: str) -> ConsentPass | None:
        return self.registry.get(pass_id)

    def passes(
        self, *, include_inactive: bool = False, app_id: str | None = None
    ) -> list[ConsentPass]:
        """Issued passes, newest first. Only active ones unless ``include_inactive``.

        "Active" uses :meth:`status`, so a pass revoked on the signed chain
        is never listed as active, even if ``revoked_at`` was edited out.
        """
        now = self._now()
        result = self.registry.passes(include_inactive=True, app_id=app_id, now=now)
        if include_inactive:
            return result
        return [p for p in result if self.status(p, now) == "active"]

    def status(self, consent_pass: ConsentPass, now: datetime | None = None) -> str:
        """``active``, ``expired`` or ``revoked``, trusting the signed chain.

        ``now`` only affects this read-only report; enforcement always uses
        the manager's own clock.
        """
        if self.is_revoked(consent_pass):
            return "revoked"
        return consent_pass.status(now or self._now())

    def public_view(self, consent_pass: ConsentPass) -> dict:
        """:meth:`ConsentPass.public_view` with :meth:`status` as the status."""
        view = consent_pass.public_view(self._now())
        view["status"] = self.status(consent_pass)
        return view

    def events(self, *, limit: int | None = None, app_id: str | None = None) -> list[ConsentEvent]:
        """The consent access log, newest first."""
        return self.registry.events(limit=limit, app_id=app_id)

    def verify(self) -> dict:
        """Check the access log against the signed trust chain (both directions)."""
        return self.registry.verify(self._soul.trust_chain)

    # ---------- Checks used by sessions ----------

    def chain_revocation(self, consent_pass: ConsentPass) -> datetime | None:
        """When the signed chain first revoked this pass, or None."""
        for entry in self._soul.trust_chain.entries:
            if entry.action != "consent.revoke":
                continue
            candidate = ConsentEvent(
                kind="revoke",
                at=entry.timestamp,
                pass_id=consent_pass.id,
                app_id=consent_pass.app_id,
                domains=list(consent_pass.domains),
            )
            if entry.payload_hash == compute_payload_hash(candidate.chain_payload()):
                return as_utc(entry.timestamp)
        return None

    def chain_revoked(self, consent_pass: ConsentPass) -> bool:
        """True if the signed chain holds a consent.revoke entry for this pass."""
        return self.chain_revocation(consent_pass) is not None

    def restore_chain_revocations(self) -> list[str]:
        """Copy signed revokes from the chain back onto passes the file shows as active.

        Runs when a soul is loaded. If ``consent.json`` was edited to
        un-revoke a pass (``revoked_at`` cleared, revoke line deleted) but the
        chain still holds the signed ``consent.revoke``, the pass is marked
        revoked again with the chain entry's time. From then on the file and
        log agree, so :meth:`reseal_revocations` keeps the revoke on the chain
        even after pruning removes the original entry.

        Chain entries are matched on their payload hash only; their
        signatures are not re-verified here (``verify_chain()`` does that).
        That is safe because this step can only mark a pass as revoked,
        never un-revoke one: a forged or broken ``consent.revoke`` entry can
        at worst revoke a pass early, and ``verify_chain()`` reports it.

        Returns the ids of the passes that were restored.
        """
        restored: list[str] = []
        for consent_pass in self.registry.passes(include_inactive=True):
            if consent_pass.revoked_at is not None:
                continue
            revoked_at = self.chain_revocation(consent_pass)
            if revoked_at is None:
                continue
            consent_pass.revoked_at = revoked_at
            consent_pass.revoke_reason = (
                consent_pass.revoke_reason or "restored from the signed trust chain"
            )
            restored.append(consent_pass.id)
            logger.warning(
                "consent.revoke_restored pass=%s app=%s soul=%s: the consent file showed "
                "this pass as active, but the trust chain holds a signed revoke",
                consent_pass.id,
                consent_pass.app_id,
                self._soul.name,
            )
        return restored

    def is_revoked(self, consent_pass: ConsentPass) -> bool:
        return self.registry.logged_revocation(consent_pass) or self.chain_revoked(consent_pass)

    def reseal_revocations(self) -> list[str]:
        """Sign a fresh ``consent.revoke`` for revoked passes the chain no longer shows.

        Chain pruning (``trust_chain_max_entries``) can remove a pass's signed
        ``consent.revoke`` entry. After that, only the editable consent file
        says the pass is revoked. This re-signs a revoke for every pass still
        on file that the file or log marks as revoked but the chain doesn't,
        so editing the file can't un-revoke it. Runs before every save, and
        also turns an unsigned revoke (made without the private key) into a
        signed one once the soul is loaded with its key.

        Each pass keeps at most one reseal line: an earlier reseal line whose
        chain entry has itself been pruned is replaced, so repeated
        prune-then-save rounds don't grow the log. The original revoke line
        is always kept.

        Limit: with more revoked passes on file than
        ``trust_chain_max_entries``, the reseal entries prune each other and
        only the newest ones stay on the chain.

        Returns the ids of the passes that were resealed. Does nothing
        without the private key.
        """
        if not self._soul.can_sign:
            return []
        resealed: list[str] = []
        for consent_pass in self.registry.passes(include_inactive=True):
            if not self.registry.logged_revocation(consent_pass):
                continue
            if self.chain_revoked(consent_pass):
                continue
            live_seqs = {e.seq for e in self._soul.trust_chain.entries}
            self.registry.drop_stale_reseals(consent_pass.id, live_seqs)
            self._record(
                ConsentEvent(
                    kind="revoke",
                    at=self._now(),
                    pass_id=consent_pass.id,
                    app_id=consent_pass.app_id,
                    domains=list(consent_pass.domains),
                    reason=RESEAL_REASON,
                ),
                require_signature=False,
            )
            resealed.append(consent_pass.id)
        return resealed

    # ---------- Recording ----------

    def _record(self, event: ConsentEvent, *, require_signature: bool) -> ConsentEvent:
        """Sign ``event`` onto the trust chain, then add it to the access log.

        With ``require_signature`` the event is only logged once signed; a
        failure raises :class:`ConsentDeniedError` (``audit_unavailable``).
        Otherwise signing is best effort and the event is logged unsigned.
        """
        soul = self._soul
        if soul.can_sign:
            try:
                # A revoke's entry carries event.at as its timestamp so its
                # payload can be rebuilt from the pass (see chain_revoked).
                entry = soul.trust_chain_manager.append(
                    f"consent.{event.kind}",
                    event.chain_payload(),
                    timestamp=event.at if event.kind == "revoke" else None,
                )
                event.chain_seq = entry.seq
            except (ValueError, RuntimeError, TypeError) as exc:
                logger.warning(
                    "consent.chain_append_failed kind=%s error_type=%s error=%s soul=%s",
                    event.kind,
                    type(exc).__name__,
                    exc,
                    soul.name,
                )
                if require_signature:
                    raise ConsentDeniedError(
                        "audit_unavailable",
                        pass_id=event.pass_id,
                        app_id=event.app_id,
                        detail="the access could not be signed onto the trust chain",
                    ) from exc
        elif require_signature:
            raise ConsentDeniedError(
                "audit_unavailable",
                pass_id=event.pass_id,
                app_id=event.app_id,
                detail="this soul was loaded without its private key",
            )
        self.registry.record(event)
        self._trim(event.at)
        return event

    def _trim(self, at: datetime) -> None:
        """Drop the oldest lines past the cap, recorded by a signed consent.trim."""
        dropped = self.registry.overflow()
        if not dropped or not self._soul.can_sign:
            return  # without a key the log just grows; nothing can be signed away
        record = TrimRecord(at=at, seqs=[e.chain_seq for e in dropped if e.chain_seq is not None])
        try:
            entry = self._soul.trust_chain_manager.append("consent.trim", record.chain_payload())
        except (ValueError, RuntimeError, TypeError) as exc:
            logger.warning("consent.trim_failed error=%s soul=%s", exc, self._soul.name)
            return
        record.chain_seq = entry.seq
        self.registry.apply_trim(dropped, record)


class ConsentSession:
    """An app's view of a soul, limited by one consent pass.

    The pass is re-checked on every call, so revocation and expiry take
    effect immediately, even for a session object that is still held.
    """

    def __init__(self, manager: ConsentManager, token: str) -> None:
        self._manager = manager
        self._soul = manager._soul
        self._token = token

    def current_pass(self) -> ConsentPass:
        """The valid pass behind this session, or raise ConsentDeniedError."""
        return self._authorize(domains=None, write=False)

    def _deny(
        self,
        reason: str,
        consent_pass: ConsentPass | None,
        *,
        domains: list[str] | None,
        at: datetime,
        detail: str = "",
    ) -> ConsentDeniedError:
        registry = self._manager.registry
        if consent_pass is None:
            # Anyone can send a random token: count it, but never sign or log
            # it, so junk requests can't grow the chain or flush the log.
            registry.unknown_token_denials += 1
            return ConsentDeniedError(reason, detail=detail)
        count = registry.take_denial(consent_pass.id, reason, at)
        if count:
            self._manager._record(
                ConsentEvent(
                    kind="denied",
                    at=at,
                    pass_id=consent_pass.id,
                    app_id=consent_pass.app_id,
                    domains=[d[:_MAX_DOMAIN_CHARS] for d in (domains or [])[:_MAX_LOGGED_DOMAINS]],
                    count=count,
                    reason=reason,
                ),
                require_signature=False,
            )
        return ConsentDeniedError(
            reason, pass_id=consent_pass.id, app_id=consent_pass.app_id, detail=detail
        )

    def _authorize(
        self,
        *,
        domains: list[str] | None,
        write: bool,
    ) -> ConsentPass:
        at = self._manager._now()
        consent_pass = self._manager.registry.find_by_token(self._token)
        if consent_pass is None:
            raise self._deny("unknown_token", None, domains=domains, at=at)
        if self._manager.is_revoked(consent_pass):
            raise self._deny("revoked", consent_pass, domains=domains, at=at)
        if at >= consent_pass.expires_at:
            raise self._deny("expired", consent_pass, domains=domains, at=at)
        provider_key = self._soul.trust_chain_manager.provider.public_key
        if (
            not consent_pass.signature_valid()
            or consent_pass.public_key != provider_key
            or consent_pass.soul_did != self._soul.did
        ):
            raise self._deny(
                "invalid_signature",
                consent_pass,
                domains=domains,
                at=at,
                detail="the pass was changed after signing, or signed by another key",
            )
        for domain in domains or []:
            if not consent_pass.allows_domain(domain):
                raise self._deny(
                    "domain_not_allowed",
                    consent_pass,
                    domains=domains,
                    at=at,
                    detail=f"domain {domain!r} is not in this pass",
                )
        if write and consent_pass.access != "read_write":
            raise self._deny("write_not_allowed", consent_pass, domains=domains, at=at)
        if (domains is not None or write) and not self._soul.can_sign:
            raise self._deny(
                "audit_unavailable",
                consent_pass,
                domains=domains,
                at=at,
                detail="this soul was loaded without its private key",
            )
        return consent_pass

    async def recall(
        self,
        query: str,
        *,
        limit: int = 10,
        domain: str | None = None,
    ) -> list[MemoryEntry]:
        """Recall memories from the pass's domains (or one of them).

        PRIVATE memories are never returned. Each call is signed onto the
        trust chain as ``consent.read`` with the ids of what was returned.
        Like any change to the soul, that entry is only kept on disk once the
        host saves the soul.
        """
        limit = max(1, min(MAX_RECALL_LIMIT, int(limit)))
        requested = [domain] if domain is not None else []
        consent_pass = self._authorize(domains=requested, write=False)

        sandbox = DomainIsolationMiddleware(self._soul, allowed_domains=consent_pass.domains)
        results = await sandbox.recall(
            query,
            limit=limit,
            domain=domain,
            requester_id=_actor(consent_pass.app_id),
            bond_strength=CONSENT_BOND_STRENGTH,
        )

        # A revoke or expiry that landed while recall was awaiting still wins.
        self._authorize(domains=requested, write=False)
        self._manager._record(
            ConsentEvent(
                kind="read",
                at=self._manager._now(),
                pass_id=consent_pass.id,
                app_id=consent_pass.app_id,
                domains=requested or list(consent_pass.domains),
                count=len(results),
                memory_ids=[r.id for r in results],
            ),
            require_signature=True,
        )
        # Copies, so an in-process app cannot edit the soul's stored entries.
        return [entry.model_copy(deep=True) for entry in results]

    async def remember(
        self,
        content: str,
        *,
        domain: str | None = None,
        type: MemoryType = MemoryType.SEMANTIC,
        importance: int = 5,
        emotion: str | None = None,
    ) -> str:
        """Store a memory in one of the pass's domains (needs ``read_write``).

        Defaults to the pass's first domain. The memory is tagged
        ``provenance=AGENT`` with ``source="app:<app_id>"`` and the write is
        signed as ``consent.write``.
        """
        if not content or not content.strip():
            raise ConsentError("content cannot be empty.")
        if type not in WRITABLE_TYPES:
            raise ConsentError(
                f"Apps cannot write {type.value} memories. Use semantic, episodic or procedural."
            )
        current = self._manager.registry.find_by_token(self._token)
        target = domain if domain is not None else (current.domains[0] if current else "")
        consent_pass = self._authorize(domains=[target], write=True)
        memory_id = await self._soul.remember(
            content,
            type=type,
            importance=importance,
            emotion=emotion,
            domain=target,
            provenance=MemoryProvenance.AGENT,
        )
        try:
            entry, _tier = await self._soul.memory.find_by_id(memory_id)
            if entry is not None:
                entry.source = _actor(consent_pass.app_id)
            # Re-check: a revoke that landed during the write still wins.
            self._authorize(domains=[target], write=True)
            self._manager._record(
                ConsentEvent(
                    kind="write",
                    at=self._manager._now(),
                    pass_id=consent_pass.id,
                    app_id=consent_pass.app_id,
                    domains=[target],
                    count=1,
                    memory_ids=[memory_id],
                ),
                require_signature=True,
            )
        except BaseException:
            # Never keep an app write that isn't audited. purge() records the
            # removal on the chain when the soul can sign.
            await self._soul.purge(memory_id)
            raise
        return memory_id
