"""Arabic text cleaning for Hadith retrieval."""

import re
import unicodedata

_INVISIBLE_RE = re.compile(r"[\u061c\u200f\u200e\u200b\u200c\u200d\ufeff]")
_PUNCTUATION_RE = re.compile(r"([.,;:!?\'\"()\[\]{}«»؟؛،])")
_TATWEEL_RE = re.compile("\u0640")
_DIACRITICS_RE = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_ARABIC_RANGES = (
    (0x0600, 0x06FF),
    (0x0750, 0x077F),
    (0x0870, 0x089F),
    (0x08A0, 0x08FF),
    (0x10EC0, 0x10EFF),
    (0xFB50, 0xFDFF),
    (0xFE70, 0xFEFF),
    (0x1EE00, 0x1EEFF),
)


def _remove_numbers(text: str) -> str:
    return "".join(
        " " if unicodedata.category(char).startswith("N") else char
        for char in text
    )


def _keep_arabic_script(text: str) -> str:
    return "".join(
        char
        if char.isspace()
        or any(start <= ord(char) <= end for start, end in _ARABIC_RANGES)
        else " "
        for char in text
    )


def normalize_ar(text: str) -> str:
    """Apply the FDA Hadith cleaning steps, then remove Arabic diacritics.

    All Unicode numeric characters and non-Arabic-script characters are
    removed. Arabic-script punctuation is retained, and Arabic letter variants
    are not unified.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")

    text = _INVISIBLE_RE.sub("", text)
    text = _remove_numbers(text)
    text = _PUNCTUATION_RE.sub(r" \1 ", text)
    text = _TATWEEL_RE.sub("", text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = _keep_arabic_script(text)
    text = re.sub(r" +", " ", text).strip()
    text = _DIACRITICS_RE.sub("", text)
    return re.sub(r" +", " ", text).strip()
