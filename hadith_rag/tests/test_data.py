import pytest

from hadith_rag.data import grade_category


@pytest.mark.parametrize(
    ("grade", "expected"),
    [
        ("Sahih (Darussalam)", "sahih"),
        ("Hasan Sahih (Al-Albani)", "hasan"),
        ("Hasan (Darussalam)", "hasan"),
        ("Da’if (Darussalam)", "daif"),
        ("Da if (Darussalam)", "daif"),
        ("Mawdu' (Darussalam)", "fabricated"),
        ("Munkar (Al-Albani)", "other"),
        ("", "unknown"),
        (None, "unknown"),
    ],
)
def test_grade_category_maps_reviewed_dataset_grade_patterns(grade, expected):
    assert grade_category(grade) == expected
