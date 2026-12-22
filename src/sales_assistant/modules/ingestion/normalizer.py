
import json
import re
import unicodedata
from typing import Any



def normalize_text(value: str) -> str:
    """
    Normalize Unicode and whitespace while preserving
    meaningful paragraph and section boundaries.
    """
    value = unicodedata.normalize("NFKC", value)

    # Normalize line endings.
    value = value.replace("\r\n", "\n")
    value = value.replace("\r", "\n")

    # Remove invisible formatting characters.
    value = value.replace("\ufeff", "")
    value = value.replace("\u200b", "")
    value = value.replace("\u00ad", "")

    # Normalize non-breaking and other Unicode spaces.
    value = re.sub(
        r"[\t\f\v\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+",
        " ",
        value,
    )

    # Remove horizontal whitespace around line breaks.
    value = re.sub(r"[ ]*\n[ ]*", "\n", value)

    # Collapse repeated spaces.
    value = re.sub(r" {2,}", " ", value)

    # Preserve paragraph separation, remove excessive blank lines.
    value = re.sub(r"\n{3,}", "\n\n", value)

    return value.strip()


def normalize_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Normalize structured HTML extraction blocks.
    Preserve headings, paragraphs, lists and tables.
    """
    normalized_blocks = []

    for block in blocks:
        block_type = block.get("type")

        if block_type in {"heading", "paragraph"}:
            normalized = {
                **block,
                "text": normalize_text(block.get("text", "")),
            }

        elif block_type == "list":
            normalized = {
                **block,
                "items": [
                    normalize_text(item)
                    for item in block.get("items", [])
                    if normalize_text(item)
                ],
            }

        elif block_type == "table":
            rows = []

            for row in block.get("rows", []):
                normalized_row = []

                for cell in row:
                    normalized_row.append({
                        **cell,
                        "text": normalize_text(
                            cell.get("text", "")
                        ),
                    })

                if normalized_row:
                    rows.append(normalized_row)

            normalized = {
                **block,
                "caption": normalize_text(
                    block.get("caption", "")
                ),
                "rows": rows,
            }

        else:
            # Preserve unknown block types rather than silently
            # discarding potentially useful extracted content.
            normalized = block.copy()

        normalized_blocks.append(normalized)

    return normalized_blocks


def serialize_blocks(blocks: list[dict[str, Any]]) -> str:
    """
    Produce deterministic JSON for storage and hashing.
    """
    return json.dumps(
        blocks,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def build_cleaned_content(
    blocks: list[dict[str, Any]],
) -> str:
    """
    Produce readable text while preserving section context.
    """
    parts = []

    for block in blocks:
        block_type = block.get("type")

        if block_type == "heading":
            parts.append(block.get("text", ""))

        elif block_type == "paragraph":
            parts.append(block.get("text", ""))

        elif block_type == "list":
            parts.extend(
                f"- {item}"
                for item in block.get("items", [])
            )

        elif block_type == "table":
            caption = block.get("caption", "")

            if caption:
                parts.append(caption)

            for row in block.get("rows", []):
                parts.append(
                    " | ".join(
                        cell.get("text", "")
                        for cell in row
                    )
                )

    return normalize_text("\n".join(parts))
