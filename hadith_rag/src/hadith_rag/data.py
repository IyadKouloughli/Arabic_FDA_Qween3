"""Hadith metadata helpers shared by profiling and indexing."""

import re


def grade_category(grade: str | None) -> str:
    """Map the dataset's scholar-specific grade text to a broad category."""
    if grade is None or not grade.strip():
        return "unknown"

    compact = re.sub(r"[^a-z]", "", grade.casefold().replace("’", "'"))
    if "maudu" in compact or "mawdu" in compact or "fabricated" in compact:
        return "fabricated"
    if "daif" in compact:
        return "daif"
    if "hasan" in compact:
        return "hasan"
    if "sahih" in compact or compact.startswith("sah"):
        return "sahih"
    return "other"
