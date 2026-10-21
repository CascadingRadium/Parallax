"""The extraction-reply normalizer: it enforces LightRAG's row limits and drops repeated pairs, and leaves everything else alone."""

import asyncio

from parallax.rag.normalize import COMPLETION_DELIMITER as DONE
from parallax.rag.normalize import TUPLE_DELIMITER as T
from parallax.rag.normalize import extraction_func, normalize_extraction


def entity(name: str, kind: str = "Concept") -> str:
    return f"entity{T}{name}{T}{kind}{T}{name} is described here."


def relation(a: str, b: str, prefix: str = "relation") -> str:
    return f"{prefix}{T}{a}{T}{b}{T}links{T}{a} links {b}."


def reply(*rows: str, done: bool = True) -> str:
    return "\n".join(rows + ((DONE,) if done else ()))


def test_a_well_formed_reply_comes_back_byte_identical():
    text = reply(entity("A"), entity("B"), entity("C"), relation("A", "B"), relation("B", "C"))
    assert normalize_extraction(text) is text
    assert normalize_extraction(text + "\n") == text + "\n"


def test_text_without_extraction_rows_passes_through():
    for text in ("", "A summary of the entity.", '{"high_level_keywords": ["a"]}', DONE):
        assert normalize_extraction(text) == text


def test_a_runaway_entity_list_is_cut_at_the_entity_limit():
    rows = [entity(f"Item {i}") for i in range(139)]  # the shape of a citation chunk answered with entities only
    out = normalize_extraction(reply(*rows, done=False))
    assert out.count(f"entity{T}") == 40 and out.endswith(DONE) and out.split("\n")[0] == rows[0] and "Item 40" not in out


def test_the_total_row_limit_is_enforced_in_order():
    ents = [entity(f"E{i}") for i in range(30)]
    rels = [relation(f"E{i}", f"E{j}") for i in range(30) for j in range(i + 1, 30)]  # 435 distinct pairs
    out = normalize_extraction(reply(*ents, *rels, done=False)).split("\n")
    assert len(out) == 101 and out[:30] == ents and out[-1] == DONE and out[30:100] == rels[:70]


def test_relations_to_an_entity_cut_by_the_limit_are_dropped_but_others_stay():
    ents = [entity(f"E{i}") for i in range(41)]
    out = normalize_extraction(reply(*ents, relation("E0", "E1"), relation("E0", "E40"), relation("E1", "Elsewhere")))
    assert relation("E0", "E1") in out and relation("E1", "Elsewhere") in out and relation("E0", "E40") not in out


def test_a_repeated_pair_is_kept_once_in_either_direction():
    out = normalize_extraction(reply(entity("A"), entity("B"), relation("A", "B"), relation("B", "A"), relation("a ", " B"))).split("\n")
    assert [line for line in out if line.startswith("relation")] == [relation("A", "B")]


def test_relations_whose_endpoints_come_from_an_earlier_reply_stay():
    text = reply(relation("Known One", "Known Two"), relation("Known One", "Another"))  # a follow-up (gleaning) reply has no entity rows
    assert normalize_extraction(text) is text


def test_a_relation_written_with_the_entity_prefix_counts_as_a_relation():
    # the real shape from a footnote chunk: LightRAG repairs these rows itself, so the limit on entities must not count them
    rows = [entity(f"E{i}") for i in range(40)] + [relation(f"E{i}", f"E{i + 1}", prefix="entity") for i in range(35)]
    text = reply(*rows)
    assert normalize_extraction(text) is text  # 40 real entities: at the limit, not over it
    out = normalize_extraction(reply(*rows, relation("E0", "E1", prefix="entity")))  # the same pair again, written as an entity row
    assert out == text


def test_malformed_and_unrelated_lines_are_kept_for_lightrag_to_handle():
    odd = [f"relation{T}OnlyTwo{T}fields", f"entity{T}Truncated{T}Concept", "Some stray sentence.", ""]
    text = "\n".join([entity("A"), *odd, DONE])
    assert normalize_extraction(text) is text


def test_the_wrapper_cleans_a_string_and_passes_the_call_through():
    seen = []

    async def llm(prompt, system_prompt=None, history_messages=None, **kwargs):
        seen.append((prompt, system_prompt, history_messages, kwargs))
        return reply(*[entity(f"E{i}") for i in range(60)], done=False)

    out = asyncio.run(extraction_func(llm)("p", system_prompt="s", history_messages=[{"role": "user", "content": "x"}], enable_cot=False))
    assert seen == [
        ("p", "s", [{"role": "user", "content": "x"}], {"enable_cot": False})
    ]  # the gleaning pass sends the first reply as history
    assert out.count(f"entity{T}") == 40 and out.endswith(DONE)


def test_the_wrapper_leaves_a_stream_alone():
    async def stream():
        yield "x"

    async def llm(*args, **kwargs):
        return stream()

    result = asyncio.run(extraction_func(llm)("p"))
    assert hasattr(result, "__aiter__")
