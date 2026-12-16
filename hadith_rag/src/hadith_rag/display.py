"""Arabic labels for source fields stored in their original dataset format."""

BOOK_LABELS = {
    "Jami` at-Tirmidhi": "جامع الترمذي",
    "Sahih Muslim": "صحيح مسلم",
    "Sahih al-Bukhari": "صحيح البخاري",
    "Sunan Abi Dawud": "سنن أبي داود",
    "Sunan Ibn Majah": "سنن ابن ماجه",
    "Sunan an-Nasa'i": "سنن النسائي",
}


def arabic_book(value: str) -> str:
    return BOOK_LABELS.get(value, value)


def canonical_book(value: str) -> str | None:
    if value in BOOK_LABELS:
        return value
    return next(
        (canonical for canonical, arabic in BOOK_LABELS.items() if arabic == value),
        None,
    )


def arabic_grade(value: str) -> str:
    normalized = " ".join(value.replace("Da�if", "Da'if").split()).casefold()
    if not normalized:
        return "غير مصنف"
    if "mawdu" in normalized or "maudu" in normalized:
        return "موضوع"
    if "munkar" in normalized:
        return "منكر"
    if "shadh" in normalized:
        return "شاذ"
    if "da'if jiddan" in normalized or "daif jiddan" in normalized:
        return "ضعيف جدا"
    if "da'if" in normalized or "daif" in normalized:
        if "mursal" in normalized:
            return "ضعيف مرسل"
        if "maqtu" in normalized:
            return "ضعيف مقطوع"
        if "mauquf" in normalized:
            return "ضعيف موقوف"
        if "in chain" in normalized:
            return "ضعيف الإسناد"
        if "ghairih" in normalized:
            return "ضعيف لغيره"
        return "ضعيف"
    if "hasan sahih" in normalized:
        return "حسن صحيح"
    if "hasan" in normalized:
        if "maqtu" in normalized:
            return "حسن مقطوع"
        if "mauquf" in normalized:
            return "حسن موقوف"
        if "in chain" in normalized:
            return "حسن الإسناد"
        if "ghairih" in normalized:
            return "حسن لغيره"
        return "حسن"
    if "sahih" in normalized or "sah," in normalized:
        if "maqtu" in normalized:
            return "صحيح مقطوع"
        if "mauquf" in normalized and "marfu" in normalized:
            return "صحيح موقوف ومرفوع"
        if "mauquf" in normalized:
            return "صحيح موقوف"
        if "marfu" in normalized:
            return "صحيح مرفوع"
        if "mutawatir" in normalized:
            return "صحيح متواتر"
        if "in chain" in normalized:
            return "صحيح الإسناد"
        if "ghairih" in normalized:
            return "صحيح لغيره"
        return "صحيح"
    return value
