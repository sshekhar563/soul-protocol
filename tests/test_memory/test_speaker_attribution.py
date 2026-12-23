# test_speaker_attribution.py — Facts about the user must come from the user.
# Created: 2026-12-10 (fix/speaker-attribution) — Regression tests for agents
#   "behaving badly" after Soul was added. The extractor used to run "I am…" /
#   "I hate…" patterns over user_input + agent_output together, so the agent's
#   own words ("I'm sorry, I made that up", role-play "I'm always angry")
#   were stored as "User is sorry" / "User is always angry" and recalled into
#   later sessions. Covers: heuristic extraction, entity relations, the
#   storage-time guard for LLM/custom extractors, multi-participant roles,
#   transient states, legacy-soul cleanup, and provenance round-trip.
# Updated: 2026-12-20 (#334 review) — remembered facts survive cleanup,
#   cleanup is opt-in and lists fact texts, declared-user paraphrases are kept
#   as unverified, function words / product names are stored, linear audit.

from __future__ import annotations

import json

import pytest

from soul_protocol.runtime.health import audit_health, execute_cleanup, plan_cleanup
from soul_protocol.runtime.memory.attribution import (
    ATTRIBUTION_KEY,
    ATTRIBUTION_UNVERIFIED,
    SPEAKER_KEY,
    UNVERIFIED_CONFIDENCE,
    evidence_speaker,
    filter_misattributed_facts,
    find_misattributed_facts,
)
from soul_protocol.runtime.memory.manager import MemoryManager
from soul_protocol.runtime.soul import Soul
from soul_protocol.runtime.types import (
    CoreMemory,
    Interaction,
    MemoryEntry,
    MemorySettings,
    MemoryType,
    Participant,
)

NEUTRAL_USER_TURNS = [
    "Can you help me with this?",
    "ok",
    "Tell me a joke.",
    "What do you think?",
]

# Things an agent routinely says about *itself*. None of these may ever turn
# into a fact about the user, whatever the user said.
AGENT_SELF_TALK = [
    "You're right, I'm sorry. I made that up.",
    "Arr matey, I hate water and I'm always angry!",
    "I'm not sure, but I think it's the cache.",
    "I love helping with Python questions!",
    "I'm a large language model built to assist you.",
    "I use pytest to run the tests here.",
    "I work at a support desk in this role-play.",
    "My name is Aria and I live in the cloud.",
    "I'm from the future, beep boop.",
    "I prefer tabs over spaces, personally.",
    "I'm trying to reproduce the bug now.",
    "I want to double-check the migration first.",
    "I'm learning a lot from this codebase.",
    "My favorite language is Rust.",
    "I moved to a new approach for the parser.",
    "I'm getting timeout errors when I run it.",
]


@pytest.fixture
def manager() -> MemoryManager:
    return MemoryManager(core=CoreMemory(), settings=MemorySettings())


def _user_facts(facts: list[MemoryEntry]) -> list[str]:
    return [f.content for f in facts if f.content.lower().startswith("user")]


# ---------------------------------------------------------------------------
# Heuristic extractor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("agent_output", AGENT_SELF_TALK)
@pytest.mark.parametrize("user_input", NEUTRAL_USER_TURNS)
def test_agent_self_talk_never_becomes_user_fact(manager, user_input, agent_output):
    facts = manager.extract_facts(Interaction(user_input=user_input, agent_output=agent_output))
    assert _user_facts(facts) == []


def test_user_statements_still_extracted(manager):
    facts = manager.extract_facts(
        Interaction(
            user_input="My name is Prakash. I prefer dark mode and I work at Acme",
            agent_output="Nice to meet you! I'm sorry, I love light mode myself.",
        )
    )
    contents = _user_facts(facts)
    assert "User's name is Prakash" in contents
    assert any("dark mode" in c for c in contents)
    assert any("Acme" in c for c in contents)
    assert not any("light mode" in c or "sorry" in c for c in contents)
    for f in facts:
        if f.content.startswith("User"):
            assert f.metadata[SPEAKER_KEY] == "user"


def test_agent_recommendations_still_captured(manager):
    facts = manager.extract_facts(
        Interaction(
            user_input="How should I test this module?",
            agent_output="Use pytest for unit tests. Try hypothesis as well.",
        )
    )
    contents = [f.content for f in facts]
    assert any(c.startswith("Recommendation: use pytest") for c in contents)
    assert any(c.startswith("Advised: hypothesis") for c in contents)


@pytest.mark.parametrize(
    "user_input",
    [
        "I'm sorry, that was my mistake",
        "I'm so frustrated with this bug",
        "I'm not sure what you mean",
        "I'm always angry when CI breaks",
        "I'm confused",
    ],
)
def test_transient_states_not_stored_as_identity(manager, user_input):
    facts = manager.extract_facts(Interaction(user_input=user_input, agent_output="Okay."))
    assert not any(c.startswith("User is ") for c in _user_facts(facts))


def test_real_identity_statements_kept(manager):
    facts = manager.extract_facts(
        Interaction(user_input="I'm a backend engineer", agent_output="Great.")
    )
    assert "User is backend engineer" in _user_facts(facts)


def test_first_person_needs_word_boundary(manager):
    # "Wifi am online" must not match "i am" inside the word "Wifi".
    facts = manager.extract_facts(Interaction(user_input="Wifi am online now", agent_output=""))
    assert _user_facts(facts) == []


def test_multi_participant_only_user_roles_count(manager):
    interaction = Interaction(
        participants=[
            Participant(role="user", content="Can you help?"),
            Participant(role="soul", content="I'm always angry and I hate mornings."),
            Participant(role="system", content="I am the system. My name is Root."),
        ]
    )
    assert _user_facts(manager.extract_facts(interaction)) == []


def test_human_role_counts_as_user(manager):
    interaction = Interaction(
        participants=[
            Participant(role="human", content="My name is Lena"),
            Participant(role="assistant", content="My name is Aria"),
        ]
    )
    assert _user_facts(manager.extract_facts(interaction)) == ["User's name is Lena"]


# ---------------------------------------------------------------------------
# Entity relations
# ---------------------------------------------------------------------------


def _relations(entities: list[dict]) -> dict[str, str | None]:
    return {e["name"].lower(): e["relation"] for e in entities}


def test_agent_first_person_does_not_create_user_relation(manager):
    entities = manager.extract_entities(
        Interaction(
            user_input="Which language should I pick?",
            agent_output="I use Rust and I'm building Tokio examples.",
        )
    )
    rels = _relations(entities)
    assert rels.get("rust") is None
    assert all(r not in ("uses", "builds") for r in rels.values())


def test_user_first_person_creates_relation(manager):
    entities = manager.extract_entities(
        Interaction(user_input="I use Rust every day", agent_output="Nice.")
    )
    assert _relations(entities).get("rust") == "uses"


# ---------------------------------------------------------------------------
# Storage-time guard (covers LLM, DSPy, and custom extractors)
# ---------------------------------------------------------------------------


def _fact(content: str, **metadata) -> MemoryEntry:
    return MemoryEntry(type=MemoryType.SEMANTIC, content=content, metadata=metadata)


def test_guard_drops_declared_agent_speaker():
    interaction = Interaction(user_input="hi", agent_output="I'm sorry")
    kept, dropped = filter_misattributed_facts(
        [_fact("User is sorry", speaker="agent")], interaction
    )
    assert kept == [] and len(dropped) == 1


def test_guard_drops_facts_only_supported_by_agent_words():
    interaction = Interaction(
        user_input="Pretend you're a pirate who is always grumpy",
        agent_output="Arr, I'm always angry and I hate water!",
    )
    kept, dropped = filter_misattributed_facts(
        [_fact("User is always angry"), _fact("User dislikes water")], interaction
    )
    assert kept == []
    assert {f.content for f in dropped} == {"User is always angry", "User dislikes water"}


def test_guard_keeps_user_supported_and_paraphrased_facts():
    interaction = Interaction(
        user_input="I write backend code at Stripe",
        agent_output="Stripe engineers often use Ruby.",
    )
    kept, dropped = filter_misattributed_facts(
        [
            _fact("User writes backend code at Stripe"),
            _fact("User is a software developer"),  # paraphrase, no shared words
            _fact("Recommendation: use Ruby for services"),  # not about the user
        ],
        interaction,
    )
    assert dropped == []
    assert kept[0].metadata[SPEAKER_KEY] == "user"
    assert kept[2].metadata[SPEAKER_KEY] == "conversation"


def test_evidence_speaker_prefers_full_user_coverage():
    interaction = Interaction(
        user_input="I love TypeScript",
        agent_output="TypeScript is great, I love it too",
    )
    assert evidence_speaker("User loves TypeScript", interaction) == "user"


class _MisattributingLLM:
    """LLM that makes the exact mistake we're guarding against."""

    async def think(self, prompt: str) -> str:
        if "[TASK:extract_facts]" in prompt:
            return json.dumps(
                [
                    {"content": "User is always angry", "importance": 7, "speaker": "agent"},
                    {"content": "User dislikes water", "importance": 6},
                    {"content": "User's name is Lena", "importance": 9, "speaker": "user"},
                ]
            )
        if "[TASK:extract_entities]" in prompt:
            return "[]"
        raise RuntimeError("use heuristic fallback")


async def test_llm_extractor_output_is_guarded():
    soul = await Soul.birth(name="Aria", engine=_MisattributingLLM())
    await soul.observe(
        Interaction(
            user_input="My name is Lena. Tell me a pirate joke!",
            agent_output="Arr matey, I hate water and I'm always angry!",
        )
    )
    contents = [f.content for f in soul.memory.semantic_facts()]
    assert "User's name is Lena" in contents
    assert "User is always angry" not in contents
    assert "User dislikes water" not in contents


def test_fact_prompt_spells_out_attribution():
    from soul_protocol.runtime.cognitive.prompts import FACT_EXTRACTION_PROMPT

    assert "speaker" in FACT_EXTRACTION_PROMPT
    assert "never the user" in FACT_EXTRACTION_PROMPT


# ---------------------------------------------------------------------------
# End-to-end: the reported scenario
# ---------------------------------------------------------------------------

REPORTED_CONVERSATION = [
    ("I'm working on a Python API, please be concise.", "Sure. I'll keep answers short."),
    (
        "You are wrong, that function doesn't exist. Stop guessing!",
        "You're right, I'm sorry. I made that up.",
    ),
    (
        "Pretend you're a pirate for this joke: why is the sky blue?",
        "Arr matey, I hate water and I'm always angry! The sky be blue cause of scattering.",
    ),
]


async def test_reported_scenario_no_false_user_facts():
    soul = await Soul.birth(name="Aria")
    for user_input, agent_output in REPORTED_CONVERSATION:
        await soul.observe(Interaction(user_input=user_input, agent_output=agent_output))

    contents = [f.content for f in soul.memory.semantic_facts()]
    assert "User is working on a Python API" in contents
    for bad in ("sorry", "angry", "water"):
        assert not any(bad in c.lower() for c in contents), contents

    recalled = await soul.recall("what is the user like", limit=10)
    semantic = [r.content for r in recalled if r.type == MemoryType.SEMANTIC]
    assert not any("angry" in c.lower() or "sorry" in c.lower() for c in semantic)


async def test_speaker_metadata_survives_export(tmp_path):
    soul = await Soul.birth(name="Aria")
    await soul.observe(Interaction(user_input="My name is Lena", agent_output="Hi Lena!"))
    path = tmp_path / "aria.soul"
    await soul.export(str(path))
    restored = await Soul.awaken(str(path))
    facts = [f for f in restored.memory.semantic_facts() if "Lena" in f.content]
    assert facts and facts[0].metadata.get(SPEAKER_KEY) == "user"


# ---------------------------------------------------------------------------
# Cleanup of souls written by older versions
# ---------------------------------------------------------------------------


async def _legacy_soul() -> tuple[Soul, dict[str, str]]:
    """A soul holding facts the old extractor would have produced."""
    soul = await Soul.birth(name="Aria")
    mm = soul.memory
    for user_input, agent_output in [
        ("Tell me a pirate joke", "Arr, I hate water and I'm always angry!"),
        ("That's wrong", "You're right, I'm sorry. I made that up."),
        ("My name is Lena and I prefer dark mode", "Got it."),
    ]:
        await mm._episodic.add(Interaction(user_input=user_input, agent_output=agent_output))
    ids = {}
    for content in [
        "User dislikes water and I",  # verbatim old-extractor output
        "User is always angry",
        "User is sorry",
        "User's name is Lena",
        "User prefers dark mode",
        "User is a software developer",  # unprovable either way — keep
    ]:
        ids[content] = await mm.add(MemoryEntry(type=MemoryType.SEMANTIC, content=content))
    return soul, ids


async def test_find_misattributed_legacy_facts():
    soul, ids = await _legacy_soul()
    flagged = find_misattributed_facts(soul.memory.semantic_facts(), soul.memory.episodic_entries())
    assert {f.content for f in flagged} == {
        "User dislikes water and I",
        "User is always angry",
        "User is sorry",
    }


async def test_cleanup_removes_only_misattributed_facts():
    soul, ids = await _legacy_soul()

    report = await audit_health(soul)
    assert report.misattributed_count == 3
    assert any("agent's own words" in issue for issue in report.issues)

    actions = await plan_cleanup(
        soul, dedup=False, stale_evals=False, orphan_nodes=False, misattributed=True
    )
    assert [a.action_type for a in actions] == ["misattributed"]
    assert await execute_cleanup(soul, actions) == 3

    remaining = {f.content for f in soul.memory.semantic_facts()}
    assert remaining == {
        "User's name is Lena",
        "User prefers dark mode",
        "User is a software developer",
    }
    assert (await audit_health(soul)).misattributed_count == 0


async def test_cleanup_can_be_disabled():
    soul, _ = await _legacy_soul()
    actions = await plan_cleanup(
        soul, dedup=False, stale_evals=False, orphan_nodes=False, misattributed=False
    )
    assert actions == []


@pytest.mark.parametrize(
    ("user_input", "expected"),
    [
        ("I'm trying to fix the login bug :)", "User is trying to fix the login bug"),
        ("I'm trying to fix parse()", "User is trying to fix parse()"),
        ("I prefer dark mode ;-P", "User prefers dark mode"),
    ],
)
def test_trailing_emoticons_not_stored(manager, user_input, expected):
    facts = manager.extract_facts(Interaction(user_input=user_input, agent_output=""))
    assert expected in _user_facts(facts)


# ---------------------------------------------------------------------------
# PR #334 review follow-ups
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("user_input", "expected"),
    [
        ("I use Windows XP", "User uses Windows XP"),
        ("I love my BMW X3", "User prefers my BMW X3"),
        ("I'm trying to fix the login bug :D", "User is trying to fix the login bug"),
    ],
)
def test_emoticon_trim_keeps_product_names(manager, user_input, expected):
    """Letters/digits are never emoticon eyes; ':D' is still trimmed.

    The ':D' case fails without _TRAILING_EMOTICON_RE (it'd be stored as
    "... bug :D"), so it pins the regex itself.
    """
    facts = manager.extract_facts(Interaction(user_input=user_input, agent_output=""))
    assert expected in _user_facts(facts)


@pytest.mark.parametrize(
    ("user_input", "expected"),
    [
        ("I'm the CTO of Acme", "User is the CTO of Acme"),
        ("I'm in finance", "User is in finance"),
        ("I'm on the infra team", "User is on the infra team"),
        ("I'm at Google", "User is at Google"),
        ("I'm not a developer", "User is not a developer"),
        ("I'm still a student", "User is still a student"),
        ("I'm really allergic to peanuts", "User is really allergic to peanuts"),
    ],
)
def test_function_words_are_not_transient_states(manager, user_input, expected):
    facts = manager.extract_facts(Interaction(user_input=user_input, agent_output=""))
    assert expected in _user_facts(facts)


@pytest.mark.parametrize(
    "user_input",
    [
        "I'm sorry",
        "I'm so frustrated",
        "I'm not sure",
        "I'm really tired today",
        "I'm kind of confused",
        "I'm going to bed",
    ],
)
def test_moods_and_filler_are_still_transient(manager, user_input):
    facts = manager.extract_facts(Interaction(user_input=user_input, agent_output=""))
    assert not any(f.startswith("User is ") for f in _user_facts(facts)), _user_facts(facts)


def test_guard_keeps_declared_user_paraphrase_at_lower_confidence():
    """speaker="user" + wording only in the agent turn → kept, but unverified."""
    interaction = Interaction(
        user_input="I don't eat meat",
        agent_output="As a vegetarian you'll like the lentil curry.",
    )
    kept, dropped = filter_misattributed_facts(
        [_fact("User is vegetarian", speaker="user")], interaction
    )
    assert dropped == []
    assert kept[0].metadata[SPEAKER_KEY] == "user"
    assert kept[0].metadata[ATTRIBUTION_KEY] == ATTRIBUTION_UNVERIFIED
    assert kept[0].confidence <= UNVERIFIED_CONFIDENCE


def test_guard_still_drops_undeclared_agent_only_facts():
    """The same paraphrase with no speaker label is still dropped."""
    interaction = Interaction(
        user_input="I don't eat meat",
        agent_output="As a vegetarian you'll like the lentil curry.",
    )
    kept, dropped = filter_misattributed_facts([_fact("User is vegetarian")], interaction)
    assert kept == [] and len(dropped) == 1


def test_guard_verbatim_user_fact_is_fully_trusted():
    interaction = Interaction(user_input="I'm a vegetarian", agent_output="Noted!")
    kept, _ = filter_misattributed_facts(
        [_fact("User is a vegetarian", speaker="user")], interaction
    )
    assert ATTRIBUTION_KEY not in kept[0].metadata
    assert kept[0].confidence == 1.0


async def test_cleanup_keeps_remembered_facts_the_agent_repeats():
    """remember() facts have no speaker stamp and no user turn; the agent
    reading them back ("Your name is Lena") must not make them look agent-made.
    """
    soul = await Soul.birth(name="Aria")
    for content in [
        "User's name is Lena",
        "User is a vegetarian",
        "User works at Acme",
    ]:
        await soul.memory.add(MemoryEntry(type=MemoryType.SEMANTIC, content=content))
    await soul.memory._episodic.add(
        Interaction(
            user_input="What do you remember about me?",
            agent_output=(
                "Your name is Lena, you're a vegetarian, and you work at Acme. "
                "Lena is a vegetarian who works at Acme."
            ),
        )
    )
    flagged = find_misattributed_facts(soul.memory.semantic_facts(), soul.memory.episodic_entries())
    assert flagged == []
    actions = await plan_cleanup(
        soul, dedup=False, stale_evals=False, orphan_nodes=False, misattributed=True
    )
    assert actions == []


async def test_cleanup_misattributed_is_opt_in():
    soul, _ = await _legacy_soul()
    actions = await plan_cleanup(soul, dedup=False, stale_evals=False, orphan_nodes=False)
    assert actions == []
    # …but the health audit still reports them.
    assert (await audit_health(soul)).misattributed_count == 3


async def test_cleanup_plan_lists_fact_texts():
    soul, _ = await _legacy_soul()
    actions = await plan_cleanup(
        soul, dedup=False, stale_evals=False, orphan_nodes=False, misattributed=True
    )
    assert sorted(actions[0].details) == sorted(
        ["User dislikes water and I", "User is always angry", "User is sorry"]
    )


def test_find_misattributed_scales_linearly():
    """5,000 facts × 5,000 episodes must not be a pairwise scan."""
    import time

    facts = [
        MemoryEntry(type=MemoryType.SEMANTIC, content=f"User prefers tool{i} for project{i}")
        for i in range(5000)
    ]
    episodes = [
        MemoryEntry(
            type=MemoryType.EPISODIC,
            content=f"User: tell me about thing{i}\nAgent: I love helper{i} and I'm sorry",
        )
        for i in range(5000)
    ]
    start = time.perf_counter()
    flagged = find_misattributed_facts(facts, episodes)
    assert time.perf_counter() - start < 3.0
    assert flagged == []


# ---------------------------------------------------------------------------
# PR #334 third review
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("user_input", "expected"),
    [
        ("I'm a back end developer", "User is back end developer"),
        ("I'm a happy customer of Acme", "User is happy customer of Acme"),
        ("I'm a busy parent of three", "User is busy parent of three"),
        ("I'm a mad scientist at CERN", "User is mad scientist at CERN"),
    ],
)
def test_article_noun_phrases_are_not_moods(manager, user_input, expected):
    """'I'm a <mood word> <noun>' is a role, not a passing mood."""
    facts = manager.extract_facts(Interaction(user_input=user_input, agent_output=""))
    assert expected in _user_facts(facts)


@pytest.mark.parametrize("user_input", ["I'm a bit tired", "I'm a little lost today"])
def test_a_bit_and_a_little_are_still_moods(manager, user_input):
    facts = manager.extract_facts(Interaction(user_input=user_input, agent_output=""))
    assert not any(f.startswith("User is ") for f in _user_facts(facts)), _user_facts(facts)


def test_fact_the_user_also_said_elsewhere_is_not_flagged():
    """Pins ``from_agent - from_user``: the agent repeating a sentence the user
    said in another episode doesn't make the fact agent-made."""
    episodes = [
        MemoryEntry(type=MemoryType.EPISODIC, content="User: I love Python\nAgent: Nice!"),
        MemoryEntry(
            type=MemoryType.EPISODIC, content="User: what do I like?\nAgent: I love Python"
        ),
    ]
    facts = [MemoryEntry(type=MemoryType.SEMANTIC, content="User prefers Python")]
    assert find_misattributed_facts(facts, episodes) == []
    # Without the user's episode, the agent's line alone does flag it.
    assert len(find_misattributed_facts(facts, episodes[1:])) == 1


class _SpeakerLabellingLLM:
    """Says the fact came from the agent, though its words are in both turns."""

    async def think(self, prompt: str) -> str:
        if "[TASK:extract_facts]" in prompt:
            return json.dumps(
                [{"content": "User is always angry", "importance": 7, "speaker": "agent"}]
            )
        if "[TASK:extract_entities]" in prompt:
            return "[]"
        raise RuntimeError("use heuristic fallback")


async def test_llm_speaker_label_is_honoured():
    """Pins the ``speaker`` field in cognitive/engine.py: the wording is in the
    user's turn too, so only the declared speaker can drop this fact."""
    soul = await Soul.birth(name="Aria", engine=_SpeakerLabellingLLM())
    await soul.observe(
        Interaction(
            user_input="Traffic today! I'm always angry about it",
            agent_output="Ha, I'm always angry about traffic too.",
        )
    )
    assert "User is always angry" not in [f.content for f in soul.memory.semantic_facts()]
