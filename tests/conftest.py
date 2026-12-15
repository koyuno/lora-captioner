"""Test helpers: fake Ollama and Claude, and scripted answers for the app's questions."""

import sys
from pathlib import Path
from types import SimpleNamespace

import httpx2
import ollama
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import captioner as cap  # noqa: E402
import online  # noqa: E402

GOOD = "Wide Shot Frontal of a stone tower on a green hill under a cloudy sky."
CONVERT_MARK = "You turn captioning guidelines"


class FakeClient:
    """Stands in for ollama.Client: two vision models (the bigger one can think) and a text-only one."""

    LIBRARY = {  # what pull can download from ollama.com, and what each model can do
        "qwen2.5vl:7b": (6_000_000_000, ["completion", "vision"]),
        "qwen3.8:27b": (18_000_000_000, ["completion", "vision", "thinking"]),
        "molmo3:8b": (5_000_000_000, ["completion", "vision"]),
        "smollm:latest": (100_000_000, ["completion"]),
    }

    def __init__(self, caption=GOOD, models=None, converted=None, up=True):
        self.caption = caption
        self.models = dict(models if models is not None else {
            "qwen2.5vl:7b": (6_000_000_000, ["completion", "vision"]),
            "qwen3.8:27b": (18_000_000_000, ["completion", "vision", "thinking"]),
            "qwen:latest": (2_000_000_000, ["completion"]),
        })
        self.converted = converted
        self.up = up
        self.calls = []
        self.pulled = []
        self.released = []

    def _check_up(self):
        if not self.up:
            raise ConnectionError("Failed to connect to Ollama")

    def list(self):
        self._check_up()
        return SimpleNamespace(models=[SimpleNamespace(model=n, size=s) for n, (s, _) in self.models.items()])

    def show(self, model):
        self._check_up()
        if model not in self.models:
            raise ollama.ResponseError(f"model '{model}' not found", 404)
        return SimpleNamespace(capabilities=self.models[model][1])

    def chat(self, model, messages, think=None, options=None):
        self._check_up()
        self.calls.append(SimpleNamespace(model=model, messages=messages, think=think, options=options))
        if messages[0]["content"].startswith(CONVERT_MARK):
            content = self.converted
        else:
            content = self.caption(len(self.captions), messages) if callable(self.caption) else self.caption
        if isinstance(content, Exception):
            raise content
        return SimpleNamespace(message=SimpleNamespace(content=content, thinking=None))

    def pull(self, model, stream=True):
        self.pulled.append(model)
        name = model if ":" in model else f"{model}:latest"
        if name not in self.LIBRARY:
            raise ollama.ResponseError("pull model manifest: file does not exist", 404)
        yield SimpleNamespace(status="pulling", digest="sha256:abc", total=100, completed=40)
        yield SimpleNamespace(status="pulling", digest="sha256:abc", total=100, completed=100)
        self.models[name] = self.LIBRARY[name]

    def generate(self, model, keep_alive=None, **kwargs):
        if keep_alive == 0:  # how Ollama is told to free a model's memory
            self.released.append(model)

    @property
    def captions(self):
        """The calls that captioned an image (not guideline conversions)."""
        return [c for c in self.calls if not c.messages[0]["content"].startswith(CONVERT_MARK)]


class FakeClaude:
    """Stands in for online.ClaudeModel. `valid_key`, when set, is the only key it accepts."""

    workers = 4
    valid_key = None
    reply = GOOD  # or a function (model, text, image name) -> answer
    converted = None
    made: list = []

    def __init__(self, model=online.DEFAULT_CLAUDE, effort="low", client=None):
        self.model, self.effort = model, effort
        self.label = online.model_name(model)
        self.calls = []
        FakeClaude.made.append(self)

    def check_access(self):
        if FakeClaude.valid_key and online.api_key() != FakeClaude.valid_key:
            raise cap.CaptionError(f"Not signed in to the Claude API. {online.SIGN_IN_HELP}")

    def ask(self, system, text, image):
        self.calls.append((system, text, image))
        reply = FakeClaude.reply
        answer = reply(self.model, text, image.name) if callable(reply) else reply
        if isinstance(answer, Exception):
            raise answer
        return answer

    def text(self, system, text):
        return FakeClaude.converted

    @classmethod
    def calls_by(cls, model, effort=None):
        return [call for made in cls.made if made.model == model and effort in (None, made.effort) for call in made.calls]


@pytest.fixture
def claude(monkeypatch):
    """Use FakeClaude wherever the code would talk to the Claude API."""
    monkeypatch.setattr(online, "ClaudeModel", FakeClaude)
    FakeClaude.valid_key, FakeClaude.reply, FakeClaude.converted, FakeClaude.made = None, GOOD, None, []
    return FakeClaude


class FakeSession:
    """Stands in for agents.open_session: `act(job, folder)` does what the agent would do there."""

    def __init__(self, act=None):
        self.act = act
        self.calls = []

    def __call__(self, kind, job, folder, model):
        self.calls.append(SimpleNamespace(kind=kind, job=job, folder=folder, model=model))
        if self.act:
            self.act(job, folder)
        return 0


def api_error(cls, status, message="error"):
    """A real anthropic API error, as the SDK raises it."""
    request = httpx2.Request("GET", "https://api.anthropic.com/v1/messages")
    return cls(message, response=httpx2.Response(status, request=request), body=None)


DEFAULT = object()  # "press Enter": take the question's default


class ScriptedUI:
    """Answers the app's questions from a list, and fails loudly on anything unexpected."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.transcript = []
        self.offered = {}  # question -> titles of the choices, every time it was asked

    def _take(self, kind, message):
        if not self.answers:
            asked = "\n".join(f"  {k}: {m}" for k, m, _ in self.transcript if k != "say")
            raise AssertionError(f"No answer scripted for {kind} {message!r}. Asked so far:\n{asked}")
        answer = self.answers.pop(0)
        self.transcript.append((kind, message, answer))
        return answer

    def select(self, message, choices, default=None):
        offered = [c.value for c in choices if not c.disabled]
        self.offered.setdefault(message, []).extend(c.title for c in choices)
        if default is not None:
            assert default in [c.value for c in choices], f"default {default!r} isn't a choice for {message!r}"
        answer = self._take("select", message)
        if answer is DEFAULT:
            answer = default if default is not None else offered[0]
        assert answer in offered, f"{answer!r} isn't offered for {message!r}: {offered}"
        self.choices = choices
        return answer

    def text(self, message, default="", validate=None):
        answer = self._take("text", message)
        answer = default if answer is DEFAULT else answer
        if validate:
            assert validate(answer) is True, f"{answer!r} rejected for {message!r}: {validate(answer)}"
        return answer

    def path(self, message, validate=None, only_directories=True):
        answer = self._take("path", message)
        if validate:
            assert validate(answer) is True, f"{answer!r} rejected for {message!r}: {validate(answer)}"
        return answer

    def confirm(self, message, default=True):
        answer = self._take("confirm", message)
        return default if answer is DEFAULT else answer

    def password(self, message):
        return self._take("password", message)

    def say(self, text=""):
        self.transcript.append(("say", text, None))

    @property
    def said(self):
        return "\n".join(m for k, m, _ in self.transcript if k == "say")

    def done(self):
        assert not self.answers, f"Unused answers: {self.answers}"


@pytest.fixture(autouse=True)
def private_files(tmp_path, monkeypatch):
    """Keep saved settings, guides and API keys out of the real repo and the real environment."""
    monkeypatch.setattr(cap, "PRESETS_FILE", tmp_path / "presets.toml")
    monkeypatch.setattr(cap, "MY_GUIDES_DIR", tmp_path / "my-guides")
    monkeypatch.setattr(online, "KEY_FILE", tmp_path / "keys" / "anthropic-api-key")
    monkeypatch.setattr(online, "_key", None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def images(tmp_path):
    folder = tmp_path / "odysseus"
    folder.mkdir()
    for name in ("a.png", "b.jpg", "c.webp"):
        (folder / name).write_bytes(b"fake image")
    (folder / "notes.txt").write_text("not an image")
    return folder
