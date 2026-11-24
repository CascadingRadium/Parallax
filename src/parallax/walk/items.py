from __future__ import annotations

from abc import ABC, abstractmethod

from lightrag.constants import GRAPH_FIELD_SEP


class Item(ABC):
    def __init__(self, name: str, description: str, chunks: list[str]) -> None:
        self.name = name
        self.description = description
        self.chunks = chunks

    @abstractmethod
    def text(self) -> str: ...

    @abstractmethod
    def __str__(self) -> str: ...


class Entity(Item):
    def text(self) -> str:
        return f"{self.name}: {self.description}"

    def __str__(self) -> str:
        return self.name

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Entity) and other.name == self.name

    def __hash__(self) -> int:
        return hash(("entity", self.name))

    def __repr__(self) -> str:
        return f"Entity({self.name!r})"


class Relation(Item):
    def __init__(self, name: str, description: str, src: Entity, tgt: Entity, chunks: list[str]) -> None:
        super().__init__(name, description, chunks)
        self.src, self.tgt = sorted((src, tgt), key=lambda entity: entity.name)

    @property
    def key(self) -> tuple[str, str]:
        return self.src.name, self.tgt.name

    def text(self) -> str:
        return f"{self.src.name} -- {self.tgt.name} ({self.name}): {self.description}"

    def __str__(self) -> str:
        return f"{self.src.name} -- {self.tgt.name}"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Relation) and other.key == self.key

    def __hash__(self) -> int:
        return hash(("relation", *self.key))

    def __repr__(self) -> str:
        return f"Relation({self.src.name!r}, {self.tgt.name!r})"


def unmerge(value: str) -> list[str]:
    parts = (part.strip() for part in value.split(GRAPH_FIELD_SEP))
    return list(dict.fromkeys(part for part in parts if part))


def describe(description: str) -> str:
    return " ".join(unmerge(description))


def extend(answer: str, addition: str) -> str:
    return f"{answer} {addition}"
