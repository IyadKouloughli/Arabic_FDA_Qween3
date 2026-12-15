import pytest

from hadith_rag.normalize import normalize_ar


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("حَدَّثَنَا قَالَ", "حدثنا قال"),
        ("كلمة۞", "كلمة"),
        ("كـتاب", "كتاب"),
        ("نصّ 123 ٤٥٦", "نص"),
        ("قال، رسول؟", "قال ، رسول ؟"),
        ("‏قال\u200e", "قال"),
        ("قال\nرسول\rالله", "قال رسول الله"),
        ("  قال     رسول  ", "قال رسول"),
        ("sahih قال BUKHARI", "قال"),
        ("قال Hello 你好 こんにちは Привет नमस्ते", "قال"),
        ("الكتاب中文حديث", "الكتاب حديث"),
        ("صحيح 123 ٤٥٦ ۱۲۳ १२३ １２３ Ⅳ", "صحيح"),
        ("أَكَلَ إِذَا آتى ٱلرَّجُلُ", "أكل إذا آتى ٱلرجل"),
        ("بِسْمِ اللَّهِ ۞", "بسم الله"),
    ],
)
def test_normalize_ar_uses_fda_cleaning_plus_diacritic_removal(source, expected):
    assert normalize_ar(source) == expected


def test_normalize_ar_does_not_unify_arabic_letter_variants():
    assert normalize_ar("أ إ آ ٱ ى ة") == "أ إ آ ٱ ى ة"


def test_normalize_ar_rejects_non_string_values():
    with pytest.raises(TypeError, match="text must be str"):
        normalize_ar(None)
