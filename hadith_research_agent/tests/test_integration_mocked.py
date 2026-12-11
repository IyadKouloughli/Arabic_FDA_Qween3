"""Integration tests with mocked Tavily web search, Classical Books, and FastAPI."""

import os
import unittest

import httpx
from fastapi.testclient import TestClient

from app.agents.answer_generator import NO_RESULT_AR
from app.api.main import app as fastapi_app
from app.config.settings import Settings
from app.graph.workflow import run_research_query
from app.providers.classical_books import ClassicalBooksProvider
from app.providers.web_search import WebSearchProvider
from app.schemas.evidence import EvaluationDecision, RawSearchResult


class MockAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self, handler):
        self._handler = handler

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return self._handler(request)


class TestMockedProvidersAndWorkflow(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        os.environ["LLM_PROVIDER"] = "mock"

    async def test_tavily_trusted_domain_lookup_end_to_end(self):
        def tavily_handler(request: httpx.Request) -> httpx.Response:
            payload = {
                "results": [
                    {
                        "title": "الدرر السنية - إنما الأعمال بالنيات",
                        "url": "https://dorar.net/hadith/sharh/1",
                        "content": "إنما الأعمال بالنيات، رواه عمر بن الخطاب، أخرجه البخاري (1) - صحيح.",
                        "raw_content": "الحديث: إنَّما الأعمالُ بالنِّيَّاتِ، وإنَّما لكلِّ امرئٍ ما نوى. الراوي: عمر بن الخطاب. المحدث: البخاري. المصدر: صحيح البخاري (1). خلاصة حكم المحدث: صحيح.",
                    },
                    {
                        "title": "Sunnah.com - Sahih al-Bukhari #1",
                        "url": "https://sunnah.com/bukhari:1",
                        "content": "إنما الأعمال بالنيات",
                        "raw_content": "إنما الأعمال بالنيات - Sahih al-Bukhari 1",
                    },
                ]
            }
            return httpx.Response(200, json=payload)

        tavily_settings = Settings(
            SEARCH_PROVIDER="tavily", SEARCH_API_KEY="tvly-test", LLM_PROVIDER="mock"
        )
        tavily_client = httpx.AsyncClient(transport=MockAsyncTransport(tavily_handler))
        web = WebSearchProvider(settings=tavily_settings, client=tavily_client)
        providers = {
            "web_search": web,
            "classical_books": ClassicalBooksProvider(web_provider=web),
        }

        state = await run_research_query("أعطني حديث إنما الأعمال بالنيات", providers=providers)
        self.assertEqual(state["evaluation_status"], EvaluationDecision.SUFFICIENT)
        self.assertIn("الأعمال", state["final_answer"])
        self.assertTrue(any("dorar.net" in c.url for c in state["citations"]))

        await tavily_client.aclose()

    async def test_no_reliable_result_abstention(self):
        web = WebSearchProvider(
            settings=Settings(SEARCH_PROVIDER="mock", LLM_PROVIDER="mock"), mock_results=[]
        )
        providers = {
            "web_search": web,
            "classical_books": ClassicalBooksProvider(web_provider=web),
        }
        state = await run_research_query(
            "ما صحة حديث غير موجود في المصادر المختبرة؟", providers=providers
        )
        self.assertEqual(state["evaluation_status"], EvaluationDecision.INSUFFICIENT)
        self.assertEqual(state["final_answer"], NO_RESULT_AR)

    async def test_narrator_reliability_classical_books(self):
        mock_shamela = [
            RawSearchResult(
                provider="classical_books",
                original_query="ابن لهيعة",
                title="تقريب التهذيب - ابن حجر",
                url="https://shamela.ws/book/8609/250",
                domain="shamela.ws",
                snippet="عبد الله بن لهيعة صدوق خلط بعد احتراق كتبه",
                retrieved_content="ابن حجر العسقلاني في تقريب التهذيب: عبد الله بن لهيعة صدوق خلط بعد احتراق كتبه.",
                http_status=200,
            )
        ]
        web = WebSearchProvider(
            settings=Settings(SEARCH_PROVIDER="mock", LLM_PROVIDER="mock"), mock_results=mock_shamela
        )
        providers = {
            "web_search": web,
            "classical_books": ClassicalBooksProvider(web_provider=web),
        }
        state = await run_research_query("هل ابن لهيعة ثقة أم ضعيف؟", providers=providers)
        # A short ابن/بن query is ambiguous: it must not be equated with
        # عبد الله بن لهيعة when the source does not establish the complete identity.
        self.assertEqual(state["evaluation_status"], EvaluationDecision.INSUFFICIENT)
        self.assertNotIn("تقريب التهذيب", state["final_answer"])

    def test_fastapi_health_endpoint(self):
        client = TestClient(fastapi_app)
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("providers", data)
        self.assertNotIn("dorar_api", data["providers"])
        self.assertNotIn("sunnah_api", data["providers"])


if __name__ == "__main__":
    unittest.main()
