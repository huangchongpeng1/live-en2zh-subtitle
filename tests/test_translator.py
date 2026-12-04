import httpx

from live_subtitle.translator import (
    FreeWebTranslator,
    HybridTranslator,
    OpenAICompatibleTranslator,
)


def test_free_web_translator_uses_edge_primary_and_caches():
    auth_calls = 0
    tr_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal auth_calls, tr_calls
        url = str(request.url)
        if "edge.microsoft.com/translate/auth" in url:
            auth_calls += 1
            return httpx.Response(200, text="fake.jwt.token")
        if "api-edge.cognitive.microsofttranslator.com" in url:
            tr_calls += 1
            assert request.headers["Authorization"] == "Bearer fake.jwt.token"
            return httpx.Response(
                200,
                json=[{"translations": [{"text": "你好世界", "to": "zh-Hans"}]}],
            )
        raise AssertionError(f"Unexpected URL: {url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    tr = FreeWebTranslator(client=client)

    assert tr.translate("Hello world") == "你好世界"
    assert tr.translate("Hello world") == "你好世界"
    assert auth_calls == 1
    assert tr_calls == 1  # second call served from cache


def test_free_web_translator_falls_back_and_cools_down_rate_limited_provider():
    edge_calls = 0
    google_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal edge_calls, google_calls
        url = str(request.url)
        if "edge.microsoft.com" in url or "microsofttranslator.com" in url:
            edge_calls += 1
            return httpx.Response(429, text="Too Many Requests")
        if "translate.googleapis.com" in url:
            google_calls += 1
            return httpx.Response(
                200,
                json=[[["冷却测试成功", "Cooldown test", None, None, 10]], None, "en"],
            )
        raise AssertionError(f"Unexpected URL: {url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    tr = FreeWebTranslator(client=client, cooldown_sec=120.0)

    assert tr.translate("First line") == "冷却测试成功"
    assert tr.translate("Second line") == "冷却测试成功"
    # Edge returned 429 on first line and should be skipped on second line due to cooldown
    assert edge_calls == 1
    assert google_calls == 2


def test_free_web_translator_falls_back_to_mymemory_when_edge_and_google_fail():
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "edge.microsoft.com" in url or "translate.googleapis.com" in url:
            return httpx.Response(503, text="Service Unavailable")
        if "api.mymemory.translated.net" in url:
            return httpx.Response(200, json={"responseData": {"translatedText": "测试备用翻译"}})
        raise AssertionError(f"Unexpected URL: {url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    tr = FreeWebTranslator(client=client)

    assert tr.translate("Testing fallback translation") == "测试备用翻译"


def test_openai_compatible_translator_sends_context_and_parses_content():
    captured_body = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_body
        import json

        captured_body = json.loads(request.content.decode("utf-8"))
        assert request.headers["Authorization"] == "Bearer sk-test"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "让我们直接开始今天的评测。"}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    tr = OpenAICompatibleTranslator(
        api_key="sk-test",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        model="gemini-2.5-flash",
        client=client,
    )

    out = tr.translate(
        "Let's jump right into today's review.",
        context=[("Hey everyone!", "大家好！")],
    )
    assert out == "让我们直接开始今天的评测。"
    assert captured_body["model"] == "gemini-2.5-flash"
    user_msg = captured_body["messages"][-1]["content"]
    assert "Hey everyone!" in user_msg
    assert "Let's jump right into today's review." in user_msg


def test_hybrid_translator_uses_free_for_interim_and_falls_back_on_429():
    class FakeFree:
        def __init__(self):
            self.calls = 0

        def translate(self, text: str, context=None, is_final: bool = True) -> str:
            self.calls += 1
            return f"[FREE]{text}"

    class FailingLLM:
        def __init__(self):
            self.calls = 0

        def translate(self, text: str, context=None, is_final: bool = True) -> str:
            self.calls += 1
            raise RuntimeError("429 Too Many Requests")

    free = FakeFree()
    llm = FailingLLM()
    hybrid = HybridTranslator(free_translator=free, llm_translator=llm)

    assert hybrid.translate("partial text", is_final=False) == "[FREE]partial text"
    assert llm.calls == 0
    assert free.calls == 1

    assert hybrid.translate("final text", is_final=True) == "[FREE]final text"
    assert llm.calls == 1
    assert free.calls == 2
