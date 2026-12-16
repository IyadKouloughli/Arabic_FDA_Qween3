from hadith_rag.compose import compose
from hadith_rag.router import Router, RoutedQuery


class FakeLLM:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def complete_json(self, prompt, schema):
        self.prompts.append(prompt)
        return self.outputs.pop(0)


def test_router_retries_invalid_json_shape_and_preserves_user_text():
    fake = FakeLLM(
        [
            {"intents": [], "confidence": "bad"},
            {
                "intents": ["find_hadith", "grade"],
                "hadith_text": "إنما الأعمال بالنيات",
                "filters": {"book": "Sahih al-Bukhari"},
                "limit": 1,
                "confidence": 0.9,
            },
        ]
    )
    router = Router(fake, ["Sahih al-Bukhari"])
    result = router.route("ما درجة الحديث: إنما الأعمال بالنيات")
    assert result.hadith_text == "إنما الأعمال بالنيات"
    assert router.gate(result) == "retrieve"
    assert len(fake.prompts) == 2


def test_router_rejects_noncanonical_book_and_retries():
    fake = FakeLLM(
        [
            {
                "intents": ["list_by_book"],
                "filters": {"book": "invented"},
                "confidence": 0.95,
            },
            {
                "intents": ["list_by_book"],
                "filters": {"book": "Sahih al-Bukhari"},
                "limit": 3,
                "confidence": 0.95,
            },
        ]
    )
    routed = Router(fake, ["Sahih al-Bukhari"]).route("أحاديث البخاري")
    assert routed.filters.book == "Sahih al-Bukhari"


def test_router_defaults_lists_to_three_and_caps_requested_limit_at_ten():
    fake = FakeLLM(
        [
            {
                "intents": ["list_by_book"],
                "filters": {"book": "Sahih al-Bukhari"},
                "confidence": 0.9,
            },
            {
                "intents": ["list_by_book"],
                "filters": {"book": "Sahih al-Bukhari"},
                "limit": 50,
                "confidence": 0.9,
            },
        ]
    )
    router = Router(fake, ["Sahih al-Bukhari"])
    assert router.route("أحاديث البخاري").limit == 3
    assert router.route("أحاديث كثيرة من البخاري").limit == 10
    assert "مخطط JSON المطلوب" in fake.prompts[0]


def test_router_adds_single_hadith_lookup_for_requested_output_field():
    fake = FakeLLM(
        [
            {
                "intents": ["hadith_text"],
                "hadith_text": "من قال في كتاب الله كاملا",
                "confidence": 0.9,
            }
        ]
    )
    routed = Router(fake, ["Sahih al-Bukhari"]).route(
        "قم بإعطائي حديث من قال في كتاب الله كاملا"
    )

    assert routed.intents == ["find_hadith", "hadith_text"]
    assert routed.hadith_text == "من قال في كتاب الله"


def test_router_normalizes_faqat_to_faqad_for_exact_hadith_lookup():
    fake = FakeLLM(
        [
            {
                "intents": ["find_hadith", "hadith_text", "book", "grade"],
                "hadith_text": "من قال في كتاب الله فأصاب فقط أخطأ",
                "confidence": 0.95,
            }
        ]
    )

    routed = Router(fake, ["Sunan Abi Dawud"]).route(
        "قم باعطائي حديث من قال في كتاب الله فاصاب فقط اخطا كاملا "
        "بسنده والكتاب وصحته"
    )

    assert routed.hadith_text == "من قال في كتاب الله فأصاب فقد أخطأ"


def test_router_clears_unrelated_hadith_text_and_requests_clarification():
    fake = FakeLLM(
        [
            {
                "intents": ["find_hadith"],
                "hadith_text": "كنا ننهى عن زيارة القبور",
                "confidence": 0.95,
            }
        ]
    )
    router = Router(fake, ["Sahih al-Bukhari"])
    routed = router.route("قم بإعطائي حديث من قال في كتاب الله كاملا")

    assert routed.hadith_text is None
    assert routed.confidence < 0.75
    assert router.gate(routed) == "ask"
    assert "مطابقة" in routed.clarification_question


def test_router_accepts_hadith_text_from_prior_assistant_message():
    hadith_text = "حدثنا رسول الله من قال في كتاب الله برأيه فأصاب فقد أخطأ"
    fake = FakeLLM(
        [
            {
                "intents": ["book"],
                "hadith_text": hadith_text,
                "confidence": 0.95,
            }
        ]
    )
    router = Router(fake, ["Sahih al-Bukhari"])
    history = [{"role": "assistant", "text": f"نص الحديث: {hadith_text}"}]

    routed = router.route("في اي كتاب ذكر هذا الحديث", history=history)

    assert routed.hadith_text == hadith_text
    assert routed.intents == ["find_hadith", "book"]
    assert router.gate(routed) == "retrieve"
    assert len(fake.prompts) == 1


def test_router_reuses_previous_hadith_for_metadata_only_followup():
    hadith_text = "حدثنا رسول الله من قال في كتاب الله برأيه فأصاب فقد أخطأ"
    fake = FakeLLM([])
    router = Router(fake, ["Sunan Abi Dawud"])
    history = [{"role": "assistant", "text": f"نص الحديث: {hadith_text}"}]

    routed = router.route("اعطني الكتاب والدرجة", history=history)

    assert routed.intents == ["find_hadith", "book", "grade"]
    assert routed.hadith_text == hadith_text
    assert routed.confidence == 1.0
    assert fake.prompts == []


def test_router_routes_other_books_followup_using_previous_hadith_and_book():
    hadith_text = (
        "حدثنا أحمد بن يونس قال قال رسول الله صلى الله عليه وسلم "
        "لا يدخل الجنة من كان في قلبه مثقال حبة من خردل من كبر"
    )
    fake = FakeLLM([])
    router = Router(fake, ["Sunan Ibn Majah", "Sunan Abi Dawud"])
    history = [
        {"role": "assistant", "text": f"نص الحديث: {hadith_text}"},
        {"role": "assistant", "text": "الكتاب: سنن ابن ماجه\nالدرجة المسجلة: صحيح"},
    ]

    routed = router.route("هل توجد كتب أخرى ذكر فيها هذا الحديث", history=history)

    assert routed.intents == ["find_hadith", "other_books"]
    assert routed.hadith_text == hadith_text
    assert routed.filters.book == "Sunan Ibn Majah"
    assert fake.prompts == []


def test_router_does_not_reuse_context_when_query_contains_a_new_hadith():
    fake = FakeLLM(
        [
            {
                "intents": ["find_hadith", "grade"],
                "hadith_text": "إنما الأعمال بالنيات",
                "confidence": 0.95,
            }
        ]
    )
    router = Router(fake, ["Sahih al-Bukhari"])
    history = [
        {
            "role": "assistant",
            "text": "نص الحديث: من قال في كتاب الله برأيه فأصاب فقد أخطأ",
        }
    ]

    routed = router.route("ما درجة حديث إنما الأعمال بالنيات", history=history)

    assert routed.hadith_text == "إنما الأعمال بالنيات"
    assert len(fake.prompts) == 1


def test_confidence_gate_asks_without_signal_or_at_low_confidence():
    router = Router(FakeLLM([]), ["Sahih al-Bukhari"])
    no_signal = RoutedQuery(
        intents=["find_hadith"],
        confidence=0.6,
        clarification_question="ما الحديث؟",
    )
    low_confidence_with_signal = RoutedQuery(
        intents=["find_hadith"],
        hadith_text="إنما الأعمال بالنيات",
        confidence=0.6,
        clarification_question="ما المقصود؟",
    )
    assert router.gate(no_signal) == "ask"
    assert router.gate(low_confidence_with_signal) == "ask"


def test_composer_uses_stored_text_and_grade():
    record = {
        "arabic_norm": "حدثنا رسول الله",
        "book": "Sahih Muslim",
        "chapter_number": 2,
        "chapter_title_norm": "باب الصلاة",
        "grade": "Hasan (Darussalam)",
        "in_book_ref": "Book 2, Hadith 7",
        "reference": "https://example.test/hadith",
    }
    routed = RoutedQuery(
        intents=["find_hadith", "hadith_text", "grade"],
        hadith_text="حدثنا رسول الله",
        confidence=0.9,
    )
    answer = compose(
        routed,
        {
            "status": "matched",
            "query_norm": "حدثنا رسول الله",
            "results": [{"record": record, "score": 1.0}],
        },
    )
    assert answer == (
        "نص الحديث: حدثنا رسول الله\n"
        "الدرجة المسجلة: حسن"
    )


def test_composer_returns_only_requested_book_or_grade():
    record = {
        "arabic_norm": "حدثنا رسول الله",
        "book": "Sahih Muslim",
        "chapter_number": 2,
        "chapter_title_norm": "باب الصلاة",
        "grade": "Hasan (Darussalam)",
        "in_book_ref": "Book 2, Hadith 7",
        "reference": "https://example.test/hadith",
    }
    retrieval = {
        "status": "matched",
        "results": [{"record": record, "score": 1.0}],
    }
    book_query = RoutedQuery(
        intents=["find_hadith", "book"],
        confidence=0.9,
    )
    grade_query = RoutedQuery(
        intents=["find_hadith", "grade"],
        confidence=0.9,
    )

    assert compose(book_query, retrieval) == "الكتاب: صحيح مسلم"
    assert compose(grade_query, retrieval) == "الدرجة المسجلة: حسن"


def test_composer_returns_only_fields_requested_together():
    record = {
        "arabic_norm": "حدثنا رسول الله",
        "book": "Sahih Muslim",
        "chapter_number": 2,
        "chapter_title_norm": "باب الصلاة",
        "grade": "Hasan (Darussalam)",
        "in_book_ref": "Book 2, Hadith 7",
        "reference": "https://example.test/hadith",
    }
    routed = RoutedQuery(
        intents=["find_hadith", "hadith_text", "book", "grade"],
        confidence=0.9,
    )

    answer = compose(
        routed,
        {"status": "matched", "results": [{"record": record, "score": 1.0}]},
    )

    assert answer == (
        "نص الحديث: حدثنا رسول الله\n"
        "الكتاب: صحيح مسلم\n"
        "الدرجة المسجلة: حسن"
    )
