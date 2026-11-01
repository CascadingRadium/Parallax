from __future__ import annotations

import json
import tarfile
from typing import Annotated, BinaryIO, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, TypeAdapter

IMAGES_DIR = "layout_images"
CHUNK_SEPARATOR = "<<<parallax-chunk>>>"


class Region(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    layout: NonNegativeInt
    page_idx: NonNegativeInt
    bbox: Annotated[list[float], Field(min_length=4, max_length=4)]
    page_size: Annotated[list[float], Field(min_length=2, max_length=2)]
    img_path: str


class TextRegion(Region):
    type: Literal["text"]
    text: str
    text_level: int | None = None


class EquationRegion(Region):
    type: Literal["equation"]
    text: str
    text_format: str
    caption: str | None = None


class ImageRegion(Region):
    type: Literal["image"]
    ocr_text: str | None = None
    vlm_text: str | None = None
    img_caption: str | None = None


class TableRegion(Region):
    type: Literal["table"]
    ocr_text: str | None = None
    vlm_text: str | None = None
    table_caption: str | None = None
    table_footnote: str | None = None


LAYOUT_ROW = TypeAdapter(Annotated[TextRegion | EquationRegion | ImageRegion | TableRegion, Field(discriminator="type")])


def parse_layout(file: BinaryIO) -> list[Region]:
    rows = [LAYOUT_ROW.validate_python(json.loads(line)) for line in file]
    if not rows:
        raise ValueError("no layout rows")
    return rows


def read_layout_tar(file: BinaryIO) -> tuple[list[Region], dict[str, bytes]]:
    rows = None
    images: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=file, mode="r:") as tar:
            for member in tar:
                name = member.name.removeprefix("./")
                if member.isdir():
                    if name not in (".", IMAGES_DIR):
                        raise ValueError(f"unexpected folder {name}")
                    continue
                if not member.isfile():
                    raise ValueError(f"{name} is not a regular file")
                folder, _, base = name.rpartition("/")
                if not folder and base.endswith(".jsonl"):
                    if rows is not None:
                        raise ValueError("more than one jsonl file")
                    rows = parse_layout(tar.extractfile(member))
                elif folder == IMAGES_DIR and base not in ("", ".", ".."):
                    images[name] = tar.extractfile(member).read()
                else:
                    raise ValueError(f"unexpected entry {name}")
    except tarfile.TarError as error:
        raise ValueError(f"not a tar file: {error}") from None
    if rows is None:
        raise ValueError("no jsonl file at the tar root")
    expected = {row.img_path for row in rows if row.img_path.startswith(f"{IMAGES_DIR}/")}
    if expected != images.keys():
        raise ValueError(f"{len(expected - images.keys())} images missing, {len(images.keys() - expected)} images not in the jsonl")
    rows = [row for row in rows if chunk_text(row)]
    if not rows:
        raise ValueError("no row has any text")
    return rows, {row.img_path: images[row.img_path] for row in rows if row.img_path in images}


def chunk_text(row: Region) -> str:
    if isinstance(row, TableRegion):
        parts = (row.ocr_text, row.vlm_text, row.table_caption, row.table_footnote)
    elif isinstance(row, ImageRegion):
        parts = (row.ocr_text, row.vlm_text, row.img_caption)
    else:
        parts = (row.text,)
    return " ".join(part.strip() for part in parts if part and part.strip())


def dump_layout(rows: list[Region]) -> bytes:
    return b"".join(LAYOUT_ROW.dump_json(row, exclude_none=True) + b"\n" for row in rows)
