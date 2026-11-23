from __future__ import annotations

import asyncio
import math
from collections.abc import Callable

import networkx as nx
import pytest
from lightrag.constants import GRAPH_FIELD_SEP

from parallax.walk.beam import (
    ANSWER_CHARS,
    DESCRIPTION_CHARS,
    BeamWalk,
    Entry,
    WalkResult,
    chunk_ids,
    describe,
    entity,
    extend,
    relation,
    relevance,
    sigmoid,
    text,
)
from parallax.walk.judge import PATH_JOIN, to_logit, trim
from parallax.walk.pool import ChunkPool


class Graph:
    """The slice of LightRAG's graph storage the walk uses, over a networkx graph."""

    def __init__(self, graph: nx.Graph) -> None:
        self.graph = graph

    async def get_nodes_batch(self, names: list[str]) -> dict[str, dict]:
        return {name: dict(self.graph.nodes[name]) for name in names if name in self.graph}

    async def get_edges_batch(self, pairs: list[dict]) -> dict[tuple[str, str], dict]:
        return {
            (pair["src"], pair["tgt"]): dict(self.graph.edges[pair["src"], pair["tgt"]])
            for pair in pairs
            if self.graph.has_edge(pair["src"], pair["tgt"])
        }

    async def get_nodes_edges_batch(self, names: list[str]) -> dict[str, list[tuple[str, str]]]:
        return {name: [(name, other) for other in self.graph.neighbors(name)] for name in names if name in self.graph}


def label(line: str) -> str:
    words = line.split(" ")
    return f"{words[0]}-{words[2]}" if words[1] == "->" else words[0]


class Judge:
    """Scores a path with a function of the labels on it (`a` for an entity, `a-b` for a relation), recording every batch.
    The function gives a probability and the fake returns its logit, as the real Judge does."""

    def __init__(self, score: Callable[[list[str]], float]) -> None:
        self.score = score
        self.calls: list[list[str]] = []

    async def scores(self, question: str, answers: list[str]) -> list[float]:
        assert answers, "the walk must not send empty batches"
        self.calls.append(answers)
        return [to_logit(self.score([label(line) for line in answer.split(PATH_JOIN)])) for answer in answers]


def noisy_or(r: dict[str, float], default: float = 0.0) -> Callable[[list[str]], float]:
    """s(p) = P(some item on p is relevant) with item relevances r: the model the walk's relevance formula inverts."""

    def score(labels: list[str]) -> float:
        miss = 1.0
        for name in labels:
            miss *= 1 - r.get(name, default)
        return 1 - miss

    return score


def uniform(r: float) -> Callable[[list[str]], float]:
    return noisy_or({}, r)


def graph(edges: list[tuple[str, str]], chunks: dict[str, list[str]] | None = None) -> nx.Graph:
    g = nx.Graph()
    for src, tgt in edges:
        for name in (src, tgt):
            g.add_node(name, entity_type="thing", description=f"about {name}", source_id=f"c-{name}")
        g.add_edge(src, tgt, keywords="links", description=f"{src} links {tgt}", source_id=f"c-{src}-{tgt}")
    for name, ids in (chunks or {}).items():
        target = g.edges[tuple(name.split("-"))] if "-" in name else g.nodes[name]
        target["source_id"] = GRAPH_FIELD_SEP.join(ids)
    return g


def run(edges, judge, entities, relations=(), width=2, depth=2, threshold=0.5, chunks=None):
    pool = ChunkPool()
    walk = BeamWalk(Graph(graph(edges, chunks)), judge, width, depth, threshold)
    result = asyncio.run(walk.walk("q", list(entities), list(relations), pool))
    return result, pool


def kept(result) -> list[str]:
    return ["-".join(entry.item[1:]) for entry in result.used]


def test_relevance_inverts_the_noisy_or_path_score():
    for s, r in [(0.5, 0.5), (0.96, 0.5), (0.99, 0.9), (0.2, 0.0)]:
        assert relevance(to_logit(1 - (1 - s) * (1 - r)), to_logit(s)) == pytest.approx(r, abs=1e-9)


def test_relevance_equals_the_probability_form():
    for z, z_parent in [(0.0, -1.0), (2.0, 0.5), (-1.0, -3.0), (1.0, 2.0)]:
        s, s_parent = sigmoid(z), sigmoid(z_parent)
        assert relevance(z, z_parent) == pytest.approx((s - s_parent) / (1 - s_parent))


def test_a_seed_relevance_is_its_probability():
    for z in [-5.0, 0.0, 3.0]:
        assert relevance(z, None) == pytest.approx(sigmoid(z))


def test_relevance_stays_exact_where_the_sigmoid_saturates():
    # In float32 sigmoid(17) and sigmoid(18) both round to about 1, so the probability form would give about 0.06.
    assert relevance(18.0, 17.0) == pytest.approx(sigmoid(18.0) * (1 - math.exp(-1)))
    assert relevance(17.0, 18.0) < 0
    assert relevance(40.0, 40.0) == 0.0


def test_no_seeds_does_nothing():
    judge = Judge(uniform(0.9))
    result, pool = run([("a", "b")], judge, [])
    assert (result.rounds, result.scored, len(pool), judge.calls) == (0, 0, 0, [])


def test_missing_and_duplicate_seeds_are_dropped():
    judge = Judge(uniform(0.9))
    run([("a", "b")], judge, ["a", "a", "ghost"], [("a", "ghost")])
    assert judge.calls[0] == ["a (thing): about a"]


def test_a_seed_is_judged_on_its_own_score():
    result, pool = run([("a", "b")], Judge(noisy_or({"a": 0.1, "b": 0.9})), ["a", "b"], depth=0)
    assert kept(result) == ["b"]
    assert pool.top(5) == ["c-b"]
    assert [(d.item, d.accepted) for d in result.decisions] == [(entity("a"), False), (entity("b"), True)]
    assert [d.relevance for d in result.decisions] == pytest.approx([0.1, 0.9])


def test_threshold_is_inclusive():
    result, _ = run([("a", "b")], Judge(lambda labels: 0.5), ["a"], depth=0)
    assert kept(result) == ["a"]


def test_the_judge_sees_the_whole_path():
    judge = Judge(uniform(0.9))
    run([("a", "b")], judge, ["a"], width=5, depth=1)
    assert judge.calls[1] == ["a (thing): about a | a -> b (links): a links b"]
    assert judge.calls[2][0].count(PATH_JOIN) == 2


def test_one_hop_is_a_relation_then_its_far_entity():
    result, _ = run([("a", "b"), ("b", "c")], Judge(uniform(0.9)), ["a"], width=5, depth=1)
    assert kept(result) == ["a", "a-b", "b"]
    assert result.rounds == 2
    assert result.used[-1].path == (entity("a"), relation("a", "b"), entity("b"))


def test_a_relevant_item_deep_in_a_good_path_is_accepted():
    # s(a) = 0.96, so a raw gain of more than 0.05 is impossible, but the relation's own relevance is 0.5.
    result, _ = run([("a", "b")], Judge(noisy_or({"a": 0.96, "a-b": 0.5, "b": 0.0})), ["a"], width=5, depth=1, threshold=0.4)
    assert kept(result) == ["a", "a-b"]
    assert result.used[1].relevance == pytest.approx(0.5)


def test_junk_after_a_good_item_is_rejected():
    # The path keeps its high score after a junk item, but the junk filled none of the headroom.
    result, _ = run([("a", "b")], Judge(noisy_or({"a": 0.95})), ["a"], width=5, depth=1)
    assert kept(result) == ["a"]
    assert sigmoid(result.decisions[1].score) == pytest.approx(0.95) and not result.decisions[1].accepted


def test_a_drop_in_path_score_is_rejected():
    result, _ = run([("a", "b")], Judge(lambda labels: 0.9 if len(labels) == 1 else 0.5), ["a"], width=5, depth=1, threshold=0.0)
    assert kept(result) == ["a"]
    assert result.decisions[1].relevance < 0


def test_path_stops_when_no_neighbour_is_accepted():
    result, _ = run([("a", "b"), ("b", "c")], Judge(noisy_or({"b": 0.1}, 0.9)), ["a"], width=5, depth=5)
    assert kept(result) == ["a", "a-b"]
    assert result.rounds == 2


def test_width_caps_every_level_and_prefers_more_relevant_items():
    edges = [("hub", f"n{i}") for i in range(6)]
    r = {f"hub-n{i}": 0.6 + i / 100 for i in range(6)}
    result, _ = run(edges, Judge(noisy_or(r, 0.9)), ["hub"], width=2, depth=1)
    assert kept(result) == ["hub", "hub-n5", "hub-n4", "n5", "n4"]


@pytest.mark.parametrize("seeds", [1, 5, 40])
def test_kept_items_are_bounded_whatever_the_seed_count(seeds):
    edges = [(f"s{i}", f"t{i}-{j}") for i in range(40) for j in range(3)] + [(f"t{i}-0", f"u{i}") for i in range(40)]
    result, _ = run(edges, Judge(uniform(0.9)), [f"s{i}" for i in range(seeds)], width=3, depth=2)
    assert len(result.used) <= 3 * (2 * 2 + 1)
    levels = {}
    for entry in result.used:
        levels[entry.depth] = levels.get(entry.depth, 0) + 1
    assert max(levels.values()) <= 3 and max(levels) <= 2 * 2 + 1


def test_an_item_is_kept_once():
    result, _ = run([("a", "b"), ("b", "c"), ("c", "a")], Judge(uniform(0.9)), ["a", "b"], width=10, depth=3)
    items = [entry.item for entry in result.used]
    assert len(items) == len(set(items))


def test_an_item_reached_from_two_paths_keeps_the_more_relevant_one():
    # c's relevance is higher after b's path, since b's relation describes c better.
    def score(labels):
        r = {"a": 0.9, "b": 0.9, "a-c": 0.9, "b-c": 0.9}
        if labels[-1] == "c":
            r["c"] = 0.8 if "b" in labels else 0.6
        return noisy_or(r)(labels)

    result, _ = run([("a", "c"), ("b", "c")], Judge(score), ["a", "b"], width=5, depth=1)
    c = [entry for entry in result.used if entry.item == entity("c")]
    assert len(c) == 1 and c[0].path[0] == entity("b") and c[0].relevance == pytest.approx(0.8)
    assert len([d for d in result.decisions if d.item == entity("c")]) == 2


def test_pool_weights_chunks_by_relevance_over_provenance_size():
    # a and a-b both have relevance 0.9 (a's score, and a-b filling 0.9 of the headroom left by a).
    chunks = {"a": ["x", "y", "z", "w"], "a-b": ["z"]}
    result, pool = run([("a", "b")], Judge(noisy_or({"b": 0.0}, 0.9)), ["a"], width=5, depth=1, chunks=chunks)
    assert kept(result) == ["a", "a-b"]
    assert pool.weight("z") == pytest.approx(0.9 / 4 + 0.9)
    assert pool.weight("x") == pytest.approx(0.9 / 4)
    assert pool.top(1) == ["z"]


def test_a_specific_item_outranks_a_broad_one():
    chunks = {"a": [f"big{i}" for i in range(100)], "b": ["only"]}
    _, pool = run([("a", "b")], Judge(uniform(0.9)), ["a", "b"], depth=0, chunks=chunks)
    assert pool.top(1) == ["only"]
    assert pool.weight("big0") == pytest.approx(0.9 / 100)


def test_a_more_relevant_item_votes_more():
    pool = ChunkPool()
    pool.vote(["weak"], 0.6)
    pool.vote(["strong"], 0.95)
    assert pool.top(2) == ["strong", "weak"]
    assert pool.weight("weak") == pytest.approx(0.6) and pool.weight("missing") == 0.0
    assert len(pool) == 2


def test_pool_ties_keep_entry_order():
    pool = ChunkPool()
    pool.vote(["p", "q"], 1.0)
    pool.vote(["r", "s"], 1.0)
    assert pool.top(4) == ["p", "q", "r", "s"]


@pytest.mark.parametrize("threshold", [-1.0, 0.0, 0.5, 1.0])
def test_any_threshold_terminates(threshold):
    edges = [(f"n{i}", f"n{(i + 1) % 8}") for i in range(8)]
    result, _ = run(edges, Judge(uniform(0.9)), ["n0"], width=2, depth=50, threshold=threshold)
    assert result.rounds <= 2 * 50


def test_text_merges_lightrag_descriptions_once_each():
    data = {"entity_type": "person", "description": GRAPH_FIELD_SEP.join(["Is an author.", "Leads research.", "Is an author."])}
    assert text(entity("ann"), data) == "ann (person): Is an author. Leads research."


def test_text_leaves_out_a_generic_type():
    assert text(entity("ann"), {"entity_type": "other", "description": "x"}) == "ann: x"
    assert text(entity("ann"), {"entity_type": "UNKNOWN", "description": "x"}) == "ann: x"


def test_text_of_a_relation_keeps_its_keywords():
    assert text(relation("b", "a"), {"keywords": "cites", "description": "a cites b"}) == "a -> b (cites): a cites b"


def test_trim_keeps_short_paths_whole():
    assert trim("a: x | b: y", 100) == "a: x | b: y"


def test_trim_keeps_the_newest_items_and_cuts_on_an_item_boundary():
    path = PATH_JOIN.join(["first: " + "x" * 50, "second: y", "third: z"])
    assert trim(path, 25) == "second: y | third: z"


def test_trim_of_one_long_item_keeps_its_end():
    assert trim("a: " + "x" * 40 + "END", 10) == "xxxxxxxEND"


def test_sigmoid_is_symmetric_and_never_overflows():
    assert sigmoid(0.0) == 0.5
    assert sigmoid(2.0) == pytest.approx(1 - sigmoid(-2.0))
    assert sigmoid(1000.0) == 1.0 and sigmoid(-1000.0) == 0.0


def test_a_relation_is_the_same_item_in_either_direction():
    assert relation("b", "a") == relation("a", "b") == ("relation", "a", "b")
    assert entity("a") == ("entity", "a")


def test_chunk_ids_split_dedupe_and_skip_empty_parts():
    assert chunk_ids({"source_id": GRAPH_FIELD_SEP.join(["c1", "c2", "c1", ""])}) == ["c1", "c2"]
    assert chunk_ids({}) == [] and chunk_ids({"source_id": None}) == []


def test_describe_caps_the_description():
    assert len(describe("x" * (DESCRIPTION_CHARS + 50))) == DESCRIPTION_CHARS
    assert describe(f"  a {GRAPH_FIELD_SEP} {GRAPH_FIELD_SEP}b ") == "a b"


def test_extend_joins_items_and_keeps_the_end_of_a_long_path():
    assert extend("a: x", "b: y") == f"a: x{PATH_JOIN}b: y"
    long = extend("x" * ANSWER_CHARS, "NEW")
    assert len(long) == ANSWER_CHARS and long.endswith(f"{PATH_JOIN}NEW")


def test_entry_depth_is_its_path_length():
    entry = Entry(entity("b"), "text", 0.0, 0.5, (entity("a"), relation("a", "b"), entity("b")))
    assert entry.depth == 3


class CountingGraph(Graph):
    def __init__(self, graph: nx.Graph) -> None:
        super().__init__(graph)
        self.node_calls: list[list[str]] = []

    async def get_nodes_batch(self, names: list[str]) -> dict[str, dict]:
        self.node_calls.append(names)
        return await super().get_nodes_batch(names)


def walker(edges, judge=None) -> BeamWalk:
    return BeamWalk(CountingGraph(graph(edges)), judge or Judge(uniform(0.9)), 2, 1, 0.5)


def test_load_skips_missing_items_and_fetches_each_item_once():
    walk = walker([("a", "b")])
    asyncio.run(walk.load([entity("a"), entity("ghost"), relation("b", "a"), relation("a", "ghost")]))
    assert set(walk.data) == {entity("a"), relation("a", "b")}
    asyncio.run(walk.load([entity("a"), entity("b")]))
    assert walk.graph.node_calls == [["a", "ghost"], ["b"]]


def test_neighbours_of_an_entity_are_its_relations_without_self_loops():
    walk = walker([("a", "b"), ("a", "c"), ("a", "a")])
    neighbours = asyncio.run(walk.neighbours([entity("a")]))
    assert neighbours == {entity("a"): [relation("a", "b"), relation("a", "c")]}


def test_neighbours_of_a_relation_are_its_endpoints():
    walk = walker([("a", "b")])
    assert asyncio.run(walk.neighbours([relation("a", "b")])) == {relation("a", "b"): [entity("a"), entity("b")]}


def test_score_counts_pairs_and_never_sends_an_empty_batch():
    judge = Judge(uniform(0.9))
    walk = walker([("a", "b")], judge)
    result = WalkResult()
    assert asyncio.run(walk.score("q", [], result)) == [] and judge.calls == []
    asyncio.run(walk.score("q", ["a: x", "b: y"], result))
    assert result.scored == 2 and len(judge.calls) == 1


def test_keep_takes_the_most_relevant_new_items_and_votes_them():
    walk = walker([("a", "b"), ("b", "c")])
    asyncio.run(walk.load([entity("a"), entity("b"), entity("c")]))
    entries = [Entry(entity(name), name, 0.0, r, (entity(name),)) for name, r in [("a", 0.6), ("b", 0.9), ("c", 0.7)]]
    pool, result, kept_items = ChunkPool(), WalkResult(), {entity("c")}
    beam = walk.keep(entries, kept_items, pool, result)
    assert [entry.item for entry in beam] == [entity("b"), entity("a")]
    assert kept_items == {entity("a"), entity("b"), entity("c")}
    assert pool.top(5) == ["c-b", "c-a"] and pool.weight("c-b") == pytest.approx(0.9)
    assert result.used == beam
