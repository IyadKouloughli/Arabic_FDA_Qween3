from hadith_rag.cli import run_detailed, run_one
from hadith_rag.data import grade_category
from hadith_rag.generator import GroundedAnswerGenerator
from hadith_rag.normalize import normalize_ar
from hadith_rag.retrieval import RetrievalService
from hadith_rag.router import RoutedQuery
from hadith_rag.store_sqlite import SQLiteStore


class FixedRouter:
    def __init__(self, routed):
        self.routed = routed
        self.history = None

    def route(self, _query, history=None):
        self.history = history
        return self.routed

    def gate(self, _routed):
        return "retrieve"


class FakeAnswerClient:
    def __init__(self):
        self.calls = []

    def complete_text(self, system_prompt, user_prompt, **kwargs):
        self.calls.append((system_prompt, user_prompt, kwargs))
        return "إجابة مستندة إلى السجل."


def test_end_to_end_metadata_query_returns_only_the_requested_field():
    record = {
        "Book": "Sahih al-Bukhari",
        "Chapter_Number": 1,
        "Chapter_Title_Arabic": "باب الإيمان",
        "Arabic_Text": "حَدَّثَنَا عُمَرُ قَالَ إِنَّمَا الأَعْمَالُ بِالنِّيَّاتِ",
        "Grade": "Sahih (Darussalam)",
        "Reference": "https://example.test/1",
        "In-book reference": "Book 1, Hadith 1",
    }
    routed = RoutedQuery(
        intents=["find_hadith", "grade"],
        hadith_text="الأعمال بالنيات",
        confidence=0.95,
    )
    with SQLiteStore(":memory:") as store:
        store.rebuild([record], grade_category)
        answer = run_one(
            "ما درجة حديث الأعمال بالنيات؟",
            FixedRouter(routed),
            RetrievalService(store),
        )
    assert answer == "الدرجة المسجلة: صحيح"
    assert record["Arabic_Text"] not in answer
    assert record["Book"] not in answer
    assert record["Reference"] not in answer


def test_contextual_followup_uses_prior_hadith_and_returns_only_requested_book():
    hadith_text = "حدثنا رسول الله من قال في كتاب الله برأيه فأصاب فقد أخطأ"
    record = {
        "Book": "Sunan Abi Dawud",
        "Chapter_Number": 26,
        "Chapter_Title_Arabic": "باب الحث على طلب العلم",
        "Arabic_Text": hadith_text,
        "Grade": "Da'if (Al-Albani)",
        "Reference": "https://example.test/3652",
        "In-book reference": "Book 26, Hadith 12",
    }
    history = [{"role": "assistant", "text": f"نص الحديث: {hadith_text}"}]
    router = FixedRouter(
        RoutedQuery(
            intents=["find_hadith", "book"],
            hadith_text=hadith_text,
            confidence=0.95,
        )
    )
    with SQLiteStore(":memory:") as store:
        store.rebuild([record], grade_category)
        details = run_detailed(
            "في اي كتاب ذكر هذا الحديث",
            router,
            RetrievalService(store),
            history=history,
        )

    assert router.history == history
    assert details["answer"] == "الكتاب: سنن أبي داود"


def test_contextual_followup_returns_book_and_grade_without_repeating_hadith():
    hadith_text = "حدثنا رسول الله من قال في كتاب الله برأيه فأصاب فقد أخطأ"
    record = {
        "Book": "Sunan Abi Dawud",
        "Chapter_Number": 26,
        "Chapter_Title_Arabic": "باب الحث على طلب العلم",
        "Arabic_Text": hadith_text,
        "Grade": "Da'if (Al-Albani)",
        "Reference": "https://example.test/3652",
        "In-book reference": "Book 26, Hadith 12",
    }
    history = [{"role": "assistant", "text": f"نص الحديث: {hadith_text}"}]
    router = FixedRouter(
        RoutedQuery(
            intents=["find_hadith", "book", "grade"],
            hadith_text=hadith_text,
            confidence=1.0,
        )
    )
    with SQLiteStore(":memory:") as store:
        store.rebuild([record], grade_category)
        details = run_detailed(
            "اعطني الكتاب والدرجة",
            router,
            RetrievalService(store),
            history=history,
        )

    assert details["answer"] == (
        "الكتاب: سنن أبي داود\n"
        "الدرجة المسجلة: ضعيف"
    )


def test_other_books_followup_lists_exact_shared_matn_in_other_collections():
    matn = (
        "لا يدخل الجنة من كان في قلبه مثقال حبة من خردل من كبر "
        "ولا يدخل النار من كان في قلبه مثقال حبة من إيمان"
    )
    records = [
        {
            "Book": book,
            "Chapter_Number": 1,
            "Chapter_Title_Arabic": "باب الكبر",
            "Arabic_Text": f"حدثنا راو قال قال رسول الله صلى الله عليه وسلم {matn}",
            "Grade": "Sahih",
            "Reference": f"https://example.test/{index}",
            "In-book reference": f"Hadith {index}",
        }
        for index, book in enumerate(
            ["Sunan Ibn Majah", "Sunan Abi Dawud", "Jami` at-Tirmidhi"],
            start=1,
        )
    ]
    routed = RoutedQuery(
        intents=["find_hadith", "other_books"],
        hadith_text=f"نص الحديث: حدثنا راو قال قال رسول الله صلى الله عليه وسلم {matn}",
        filters={"book": "Sunan Ibn Majah"},
        confidence=1.0,
    )
    history = [
        {"role": "assistant", "text": f"نص الحديث: {routed.hadith_text}"},
        {"role": "assistant", "text": "الكتاب: سنن ابن ماجه"},
    ]
    with SQLiteStore(":memory:") as store:
        store.rebuild(records, grade_category)
        details = run_detailed(
            "هل توجد كتب أخرى ذكر فيها هذا الحديث",
            FixedRouter(routed),
            RetrievalService(store),
            history=history,
        )

    assert details["answer"] == "ورد الحديث أيضا في: جامع الترمذي، سنن أبي داود"
    assert "سنن ابن ماجه" not in details["answer"]


def test_end_to_end_uses_generator_with_only_retrieved_record_evidence():
    record = {
        "Book": "Sahih al-Bukhari",
        "Chapter_Number": 1,
        "Chapter_Title_Arabic": "باب الإيمان",
        "Arabic_Text": "إنما الأعمال بالنيات",
        "Grade": "Sahih (Darussalam)",
        "Reference": "https://example.test/1",
        "In-book reference": "Book 1, Hadith 1",
    }
    routed = RoutedQuery(
        intents=["find_hadith", "hadith_text", "explain"],
        hadith_text="الأعمال بالنيات",
        confidence=0.95,
    )
    fake_client = FakeAnswerClient()
    generator = GroundedAnswerGenerator(fake_client)
    with SQLiteStore(":memory:") as store:
        store.rebuild([record], grade_category)
        details = run_detailed(
            "ما صحة حديث الأعمال بالنيات؟",
            FixedRouter(routed),
            RetrievalService(store),
            generator,
        )

    assert details["answer"] == (
        "إجابة مستندة إلى السجل.\n\n"
        "نص الحديث: إنما الأعمال بالنيات"
    )
    assert record["Arabic_Text"] in details["answer"]
    assert record["Reference"] not in details["answer"]
    assert len(fake_client.calls) == 1
    user_prompt = fake_client.calls[0][1]
    assert record["Arabic_Text"] in user_prompt
    assert record["Grade"] in user_prompt
    assert record["Reference"] in user_prompt
    assert "ما صحة حديث الأعمال بالنيات؟" in user_prompt


def test_chapter_list_uses_database_composition_without_llm_generation():
    record = {
        "Book": "Sahih al-Bukhari",
        "Chapter_Number": 1,
        "Chapter_Title_Arabic": "باب الإيمان",
        "Arabic_Text": "إنما الأعمال بالنيات",
        "Grade": "Sahih (Darussalam)",
        "Reference": "https://example.test/1",
        "In-book reference": "Book 1, Hadith 1",
    }
    fake_client = FakeAnswerClient()
    generator = GroundedAnswerGenerator(fake_client)
    routed = RoutedQuery(
        intents=["list_by_chapter"],
        filters={"book": "Sahih al-Bukhari", "chapter": "باب الإيمان"},
        limit=1,
        confidence=0.95,
    )
    with SQLiteStore(":memory:") as store:
        store.rebuild([record], grade_category)
        details = run_detailed(
            "أعطني حديثا من باب الإيمان في البخاري",
            FixedRouter(routed),
            RetrievalService(store),
            generator,
        )

    assert fake_client.calls == []
    assert normalize_ar(record["Arabic_Text"]) in details["answer"]
    assert record["Reference"] in details["answer"]


def test_generator_is_not_called_for_low_confidence_retrieval():
    class LowScoreReranker:
        def score(self, query, passages):
            return [-1.0] * len(passages)

    record = {
        "Book": "Sahih al-Bukhari",
        "Chapter_Number": 1,
        "Chapter_Title_Arabic": "باب الإيمان",
        "Arabic_Text": "إنما الأعمال بالنيات",
        "Grade": "Sahih (Darussalam)",
        "Reference": "https://example.test/1",
        "In-book reference": "Book 1, Hadith 1",
    }
    fake_client = FakeAnswerClient()
    generator = GroundedAnswerGenerator(fake_client)
    routed = RoutedQuery(
        intents=["find_hadith"],
        hadith_text="الأعمال بالنيات",
        confidence=0.95,
    )
    with SQLiteStore(":memory:") as store:
        store.rebuild([record], grade_category)
        details = run_detailed(
            "حديث عن الأعمال بالنيات",
            FixedRouter(routed),
            RetrievalService(
                store,
                reranker=LowScoreReranker(),
                settings={"retrieval": {"rerank_min_score": 0.0}},
            ),
            generator,
        )

    assert details["retrieval"]["status"] == "no_confident_match"
    assert fake_client.calls == []


def test_generator_removes_arabic_diacritics_from_model_answer():
    class DiacritizedAnswerClient(FakeAnswerClient):
        def complete_text(self, system_prompt, user_prompt, **kwargs):
            return "هَذَا جَوَابٌ."

    record = {
        "arabic_norm": "إنما الأعمال بالنيات",
        "book": "Sahih al-Bukhari",
        "chapter_number": 1,
        "chapter_title_norm": "باب الإيمان",
        "grade": "Sahih",
        "in_book_ref": "Book 1, Hadith 1",
        "reference": "https://example.test/1",
    }
    routed = RoutedQuery(
        intents=["find_hadith"],
        hadith_text="الأعمال بالنيات",
        confidence=0.95,
    )
    generator = GroundedAnswerGenerator(DiacritizedAnswerClient())

    answer = generator.generate(
        "ما حديث الأعمال بالنيات؟",
        routed,
        {"status": "matched", "results": [{"record": record, "score": 1.0}]},
    )

    assert answer == "هذا جواب."
