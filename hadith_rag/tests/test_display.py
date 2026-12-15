from hadith_rag.display import arabic_book, arabic_grade


def test_arabic_book_labels_cover_canonical_books():
    assert arabic_book("Sunan Abi Dawud") == "سنن أبي داود"
    assert arabic_book("Sahih al-Bukhari") == "صحيح البخاري"


def test_arabic_grade_labels_preserve_common_qualifiers():
    assert arabic_grade("Da'if (Al-Albani)") == "ضعيف"
    assert arabic_grade("Sahih li ghairih (Al-Albani)") == "صحيح لغيره"
    assert arabic_grade("Hasan Sahih (Al-Albani)") == "حسن صحيح"
