"""Claude through the Claude API: the requests sent, errors, images and keys."""

import io
import json
import os
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from PIL import Image

import captioner as cap
import online
from conftest import GOOD, api_error


class FakeAnthropic:
    """Stands in for anthropic.Anthropic and records every request."""

    def __init__(self, content=None, stop_reason="end_turn", error=None, access_error=None):
        self.content = content if content is not None else [
            SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=GOOD)]
        self.stop_reason, self.error, self.access_error = stop_reason, error, access_error
        self.requests = []
        self.messages = SimpleNamespace(create=lambda **params: self._create("messages", params))
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=lambda **params: self._create("beta", params)))
        self.models = SimpleNamespace(retrieve=self._retrieve)

    def _create(self, endpoint, params):
        self.requests.append((endpoint, params))
        if self.error:
            raise self.error
        return SimpleNamespace(stop_reason=self.stop_reason, content=self.content)

    def _retrieve(self, model):
        if self.access_error:
            raise self.access_error
        return SimpleNamespace(id=model)


def picture(tmp_path, name="a.png", size=(100, 80), mode="RGB", kind="PNG"):
    path = tmp_path / name
    Image.new(mode, size, "gray").save(path, kind)
    return path


def test_request_caches_the_guide_and_sends_the_image(tmp_path):
    client = FakeAnthropic()
    model = online.ClaudeModel("claude-haiku-5-5", client=client)
    assert model.ask("SYSTEM", "Write the caption.", picture(tmp_path)) == GOOD  # the thinking block is skipped
    endpoint, params = client.requests[0]
    assert endpoint == "messages" and "fallbacks" not in params  # Haiku has no server-side fallback
    assert params["model"] == "claude-haiku-5-5" and params["max_tokens"] == 4096
    assert params["system"] == [{"type": "text", "text": "SYSTEM", "cache_control": {"type": "ephemeral"}}]
    assert params["output_config"] == {"effort": "low"}
    image, text = params["messages"][0]["content"]
    assert image["type"] == "image" and image["source"]["media_type"] == "image/png"
    assert text == {"type": "text", "text": "Write the caption."}


def test_opus_and_sonnet_fall_back_to_another_model_when_they_decline(tmp_path):
    for model_id in ("claude-opus-5-5", "claude-sonnet-5-5"):
        client = FakeAnthropic()
        online.ClaudeModel(model_id, effort="medium", client=client).ask("S", "T", picture(tmp_path))
        endpoint, params = client.requests[0]
        assert endpoint == "beta" and params["betas"] == ["server-side-fallback-2026-07-01"]
        assert params["fallbacks"] == "default" and params["output_config"] == {"effort": "medium"}


def test_text_only_request():
    client = FakeAnthropic()
    online.ClaudeModel("claude-haiku-5-5", client=client).text("S", "Turn this into a guide.")
    assert client.requests[0][1]["messages"][0]["content"] == [{"type": "text", "text": "Turn this into a guide."}]


def test_refusals_empty_answers_and_api_errors_become_plain_messages(tmp_path):
    image = picture(tmp_path)
    cases = [
        (FakeAnthropic(stop_reason="refusal"), "declined"),
        (FakeAnthropic(content=[]), "no text"),
        (FakeAnthropic(error=api_error(anthropic.BadRequestError, 400, "credit balance is too low")), "too low"),
        (FakeAnthropic(error=api_error(anthropic.RateLimitError, 429)), "busy"),
    ]
    for client, message in cases:
        with pytest.raises(cap.CaptionError, match=message):
            online.ClaudeModel("claude-haiku-5-5", client=client).ask("S", "T", image)


def test_access_problems_say_what_to_do():
    request = httpx2.Request("GET", "https://api.anthropic.com/v1/models")
    cases = [
        (TypeError("Could not resolve authentication method. Expected one of api_key"), "Not signed in"),
        (api_error(anthropic.AuthenticationError, 401), "didn't accept"),
        (api_error(anthropic.NotFoundError, 404), "no model called"),
        (anthropic.APIConnectionError(request=request), "Can't reach"),
    ]
    for error, message in cases:
        with pytest.raises(cap.CaptionError, match=message):
            online.ClaudeModel("claude-haiku-5-5", client=FakeAnthropic(access_error=error)).check_access()
    online.ClaudeModel("claude-haiku-5-5", client=FakeAnthropic()).check_access()  # fine
    assert "ant auth login" in online.SIGN_IN_HELP and "platform.claude.com" in online.SIGN_IN_HELP


def test_images_are_made_acceptable(tmp_path):
    small = picture(tmp_path, "small.png")
    assert online.prepare_image(small) == ("image/png", small.read_bytes())  # sent as it is
    jpeg = picture(tmp_path, "photo.jpg", kind="JPEG")
    assert online.prepare_image(jpeg)[0] == "image/jpeg"
    for name, size, mode, kind, expected in [
        ("big.png", (3000, 2000), "RGB", "PNG", "image/jpeg"),
        ("big-alpha.png", (2000, 3000), "RGBA", "PNG", "image/png"),
        ("old.bmp", (200, 100), "RGB", "BMP", "image/jpeg"),  # Claude doesn't take BMP
    ]:
        media_type, data = online.prepare_image(picture(tmp_path, name, size, mode, kind))
        assert media_type == expected and max(Image.open(io.BytesIO(data)).size) <= online.MAX_SIDE


def test_the_real_sdk_sends_what_we_expect(tmp_path):
    """The anthropic SDK against a fake server: the exact requests, and its real response objects."""
    sent = []

    def server(request):
        body = json.loads(request.content) if request.content else None
        sent.append((request.method, request.url.path, request.headers.get("anthropic-beta"), body))
        if request.url.path.startswith("/v1/models/"):
            return httpx2.Response(200, json={"id": "claude-haiku-5-5", "type": "model", "display_name": "Claude Haiku 5.5",
                                              "created_at": "2026-01-01T00:00:00Z"})
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
            "content": [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": GOOD}],
            "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 1500, "output_tokens": 40}})

    client = anthropic.Anthropic(api_key="sk-ant-test",
                                 http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(server)))
    haiku = online.ClaudeModel("claude-haiku-5-5", client=client)
    haiku.check_access()
    assert haiku.ask("SYSTEM", "Write it.", picture(tmp_path)) == GOOD
    assert online.ClaudeModel("claude-opus-5-5", effort="medium", client=client).ask("S", "T", picture(tmp_path)) == GOOD
    (_, models_path, _, _), (_, path, beta, body), (_, _, opus_beta, opus_body) = sent
    assert models_path == "/v1/models/claude-haiku-5-5" and path == "/v1/messages" and beta is None
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"} and body["output_config"] == {"effort": "low"}
    assert [block["type"] for block in body["messages"][0]["content"]] == ["image", "text"]
    assert opus_beta == "server-side-fallback-2026-07-01" and opus_body["fallbacks"] == "default"


def test_cost_estimates():
    assert online.cost_per_100("claude-haiku-5-5") == pytest.approx(0.09)
    assert online.cost_per_100("claude-opus-5-5") == pytest.approx(3.60)
    assert online.cost_per_100("claude-haiku-5-5", "check") > online.cost_per_100("claude-haiku-5-5")
    assert online.model_name("claude-sonnet-5-5") == "Claude Sonnet 5.5"


def test_saved_key(monkeypatch):
    online.load_saved_key()
    assert online.api_key() is None  # nothing saved yet
    path = online.save_key(" sk-ant-test \n")
    assert path.read_text() == "sk-ant-test" and oct(path.stat().st_mode & 0o777) == "0o600"
    online.load_saved_key()
    assert online.api_key() == "sk-ant-test"
    assert "ANTHROPIC_API_KEY" not in os.environ  # kept in the app, so agents it opens don't get it
    online.use_key(None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-the-environment")
    online.load_saved_key()
    assert online.api_key() == "from-the-environment"  # the environment wins
