"""Dataset-level image overlap checks for transfer evaluations."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable


def canonical_image_key(row: dict[str, Any]) -> str:
    """Return a source-qualified image key robust to paths and zero padding."""

    source_text = " ".join(
        str(row.get(key, ""))
        for key in ("source_dataset", "source_split_name", "image_url", "image")
    ).lower()
    raw_id = str(row.get("image_id") or Path(str(row.get("image", ""))).stem)

    if "coco" in source_text or "cocodataset" in source_text:
        numbers = re.findall(r"\d+", raw_id)
        if not numbers:
            numbers = re.findall(r"\d+", source_text)
        normalized = str(int(numbers[-1])) if numbers else raw_id.lower()
        return f"coco:{normalized}"

    if "gqa" in source_text or "visual genome" in source_text or "vg_" in source_text:
        return f"gqa:{_normalized_stem(raw_id)}"

    if "controlled" in source_text:
        return f"controlled:{_normalized_stem(raw_id)}"

    source = str(row.get("source_dataset", "unknown")).strip().lower() or "unknown"
    return f"{source}:{_normalized_stem(raw_id)}"


def audit_target_overlap(
    primary_rows: Iterable[dict[str, Any]],
    target_rows: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Identify target samples whose images occur in the primary domains."""

    primary_keys = {canonical_image_key(row) for row in primary_rows}
    target = list(target_rows)
    overlap_rows = [row for row in target if canonical_image_key(row) in primary_keys]
    overlap_keys = sorted({canonical_image_key(row) for row in overlap_rows})
    overlap_ids = sorted(str(row.get("id", "")) for row in overlap_rows)
    kept_rows = [row for row in target if canonical_image_key(row) not in primary_keys]

    return {
        "primary_unique_images": len(primary_keys),
        "target_rows_before": len(target),
        "target_unique_images_before": len({canonical_image_key(row) for row in target}),
        "overlap_unique_images": len(overlap_keys),
        "overlap_rows": len(overlap_rows),
        "overlap_image_keys": overlap_keys,
        "excluded_target_sample_ids": overlap_ids,
        "target_rows_after": len(kept_rows),
        "target_unique_images_after": len({canonical_image_key(row) for row in kept_rows}),
        "kept_rows": kept_rows,
    }


def _normalized_stem(value: str) -> str:
    normalized = value.replace("\\", "/").split("/")[-1].lower()
    return normalized.rsplit(".", 1)[0]
