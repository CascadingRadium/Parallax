"""Measure annotated evidence coverage from saved Parallax Bench indexes."""

from __future__ import annotations

import argparse
import json
import tarfile
from collections import Counter
from io import BytesIO
from pathlib import Path

import networkx as nx

from parallax.graph import Graph
from parallax.layout import parse_layout


def gold_layouts(question: dict) -> set[int]:
    if "evidence_sources" in question:
        return {source["layout_id"] for source in question["evidence_sources"]}
    return {point["source_layout"] for point in question["answer"]["evidence_points"]}


def measure_document(folder: Path) -> tuple[Counter, dict[str, Counter]]:
    questions = json.loads((folder / "questions.json").read_text(encoding="utf-8"))
    with tarfile.open(folder / "Backup" / "backup.tar") as archive:
        def read(name: str) -> bytes:
            member = archive.getmember(name)
            if not member.isfile():
                raise ValueError(f"expected a regular file at {name}")
            with archive.extractfile(member) as file:
                return file.read()

        saved = nx.read_graphml(BytesIO(read("index/graph_chunk_entity_relation.graphml")))
        graph = Graph(
            [{**attrs, "id": name} for name, attrs in saved.nodes(data=True)],
            [{**attrs, "source": source, "target": target} for source, target, attrs in saved.edges(data=True)],
        )
        chunks = json.loads(read("index/kv_store_text_chunks.json"))
        vectors = json.loads(read("index/vdb_chunks.json"))["data"]
        layouts = {
            entry.name.removeprefix("data/").removesuffix(".layout/layout.jsonl"): parse_layout(BytesIO(read(entry.name)))
            for entry in archive.getmembers()
            if entry.isfile() and entry.name.startswith("data/") and entry.name.endswith(".layout/layout.jsonl")
        }

    cited = {chunk for item in [*graph.entities.values(), *graph.relations.values()] for chunk in item.chunks}
    indexed, graph_cited = set(), set()
    for vector in vectors:
        chunk = vector["__id__"]
        record = chunks.get(chunk)
        if not record:
            continue
        rows = layouts.get(record["file_path"], [])
        order = record["chunk_order_index"]
        if 0 <= order < len(rows):
            layout = rows[order].layout
            indexed.add(layout)
            if chunk in cited:
                graph_cited.add(layout)

    kinds = {row.layout: row.type for rows in layouts.values() for row in rows}
    gold = set()
    counts = Counter(questions=len(questions), indexed_layouts=len(indexed), graph_cited_layouts=len(graph_cited))
    for question in questions:
        evidence = gold_layouts(question)
        if not evidence:
            continue
        gold.update(evidence)
        counts["questions_with_evidence"] += 1
        counts["fully_graph_cited_questions"] += evidence <= graph_cited
        counts["evidence_references"] += len(evidence)
        counts["graph_cited_references"] += len(evidence & graph_cited)

    modalities: dict[str, Counter] = {}
    for layout in sorted(gold):
        kind = kinds.get(layout, "unknown")
        modality = modalities.setdefault(kind, Counter())
        modality["gold_layouts"] += 1
        modality["indexed_gold_layouts"] += layout in indexed
        modality["graph_cited_gold_layouts"] += layout in graph_cited
    counts["gold_layouts"] = len(gold)
    counts["indexed_gold_layouts"] = len(gold & indexed)
    counts["graph_cited_gold_layouts"] = len(gold & graph_cited)
    return counts, modalities


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("documents", type=Path, help="Parallax Bench Documents directory")
    parser.add_argument("ids", nargs="*", help="Document IDs to measure. Defaults to all local doc_* directories.")
    args = parser.parse_args()
    folders = [args.documents / doc for doc in args.ids] if args.ids else sorted(args.documents.glob("doc_*"))
    if not folders:
        parser.error("no benchmark documents found")

    documents = {}
    total: Counter = Counter()
    by_modality: dict[str, Counter] = {}
    for folder in folders:
        counts, modalities = measure_document(folder)
        documents[folder.name] = counts
        total.update(counts)
        for kind, values in modalities.items():
            by_modality.setdefault(kind, Counter()).update(values)
    print(json.dumps({"documents": documents, "total": total, "gold_by_modality": by_modality}, indent=2))


if __name__ == "__main__":
    main()
