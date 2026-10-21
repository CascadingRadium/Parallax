"""The entity-extraction profile: LightRAG resolves and formats it, and its worked examples follow the format they teach."""

import tomllib
from pathlib import Path

import pytest
from lightrag.constants import DEFAULT_SUMMARY_LANGUAGE
from lightrag.prompt import PROMPTS, resolve_entity_extraction_prompt_profile

from parallax.rag import prompts

ROOT = Path(__file__).resolve().parent.parent
TUPLE, DONE = PROMPTS["DEFAULT_TUPLE_DELIMITER"], PROMPTS["DEFAULT_COMPLETION_DELIMITER"]


@pytest.fixture
def profile(monkeypatch):
    monkeypatch.setenv("PROMPT_DIR", str(prompts.PROMPT_DIR))
    return resolve_entity_extraction_prompt_profile(prompts.addon_params(), False)


@pytest.fixture
def context(profile):
    """What LightRAG formats its prompts with (see lightrag.operate.extract_entities)."""
    example_context = dict(
        tuple_delimiter=TUPLE,
        completion_delimiter=DONE,
        entity_types_guidance=profile["entity_types_guidance"],
        language=DEFAULT_SUMMARY_LANGUAGE,
    )
    examples = "\n".join(profile["entity_extraction_examples"]).format(**example_context)
    return dict(example_context, examples=examples, max_total_records=100, max_entity_records=40)


def rows(example: str) -> tuple[list[list[str]], list[list[str]]]:
    lines = [line for line in example.split("\n") if line.startswith(("entity" + TUPLE, "relation" + TUPLE))]
    return [line.split(TUPLE) for line in lines if line.startswith("entity")], [
        line.split(TUPLE) for line in lines if line.startswith("relation")
    ]


def test_profile_resolves_to_our_types_and_examples(profile):
    guidance = profile["entity_types_guidance"]
    assert all(t in guidance for t in ("Dataset", "Metric", "Regulation", "System", "`Other`"))
    assert len(profile["entity_extraction_examples"]) == 2


def test_the_system_prompt_formats_with_the_profile(context):
    system = PROMPTS["entity_extraction_system_prompt"].format(**context)
    assert "Extraction rules" in system and "Harbor Tide Institute" in system and "{" not in system.replace("{{", "")


def test_examples_follow_the_format_they_teach(profile, context):
    for example in profile["entity_extraction_examples"]:
        entities, relations = rows(example.format(**context))
        assert entities and relations
        assert all(len(e) == 4 for e in entities) and all(len(r) == 5 for r in relations)
        names = [e[1] for e in entities]
        assert len(set(names)) == len(names)
        assert all(r[1] in names and r[2] in names for r in relations)  # no relation points at an entity that is not listed
        pairs = [frozenset(r[1:3]) for r in relations]
        assert len(set(pairs)) == len(pairs) and len(relations) <= 1.5 * len(entities)
        assert all(TUPLE not in field for row in entities + relations for field in row[1:])
        assert not any(n.startswith(("tb-", "mm-")) for n in names)
        assert example.format(**context).rstrip().endswith(DONE)


def test_the_entity_rows_all_come_before_the_relation_rows(profile, context):
    for example in profile["entity_extraction_examples"]:
        kinds = [
            line.split(TUPLE)[0]
            for line in example.format(**context).split("\n")
            if line.startswith(("entity" + TUPLE, "relation" + TUPLE))
        ]
        assert kinds == sorted(kinds, key=lambda k: k == "relation")


def test_the_profile_ships_in_the_package():
    package_data = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]["parallax"]
    assert "prompts/entity_type/*.yml" in package_data
    assert (prompts.PROMPT_DIR / "entity_type" / prompts.ENTITY_PROFILE).is_file()
