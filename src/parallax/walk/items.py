from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from lightrag.constants import GRAPH_FIELD_SEP

from parallax.walk.judge import PATH_JOIN


class Item(ABC):
    @abstractmethod
    def text(self, data: dict) -> str:
        """The item as the judge reads it."""

    @abstractmethod
    def as_list(self) -> list[str]:
        """The item as a list for API output: ["entity", name] or ["relation", src, tgt]."""

    def chunks(self, data: dict) -> list[str]:
        """The ids of the chunks the item was extracted from (its provenance), in order and without repeats."""
        return unmerge(data.get("source_id") or "")


@dataclass(frozen=True)
class Entity(Item):
    name: str

    def text(self, data: dict) -> str:
        return f"{self.name}: {describe(data.get('description') or '')}"

    def as_list(self) -> list[str]:
        return ["entity", self.name]


@dataclass(frozen=True)
class Relation(Item):
    """An undirected edge: the endpoints are stored sorted, so Relation("b", "a") == Relation("a", "b")."""

    src: str
    tgt: str

    def __post_init__(self) -> None:
        if self.src > self.tgt:
            src, tgt = self.tgt, self.src
            object.__setattr__(self, "src", src)
            object.__setattr__(self, "tgt", tgt)

    def text(self, data: dict) -> str:
        return f"{self.src} -> {self.tgt} ({data.get('keywords') or ''}): {describe(data.get('description') or '')}"

    def as_list(self) -> list[str]:
        return ["relation", self.src, self.tgt]


def unmerge(value: str) -> list[str]:
    parts = (part.strip() for part in value.split(GRAPH_FIELD_SEP))
    return list(dict.fromkeys(part for part in parts if part))


def describe(description: str) -> str:
    return " ".join(unmerge(description))


def extend(answer: str, addition: str) -> str:
    return f"{answer}{PATH_JOIN}{addition}"
