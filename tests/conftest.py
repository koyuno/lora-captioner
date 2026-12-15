"""Test helpers: a fake Ollama client and scripted answers for the app's questions."""

import sys
from pathlib import Path
from types import SimpleNamespace

import ollama
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import captioner as cap  # noqa: E402

GOOD = "Wide Shot Frontal of a stone tower on a green hill under a cloudy sky."
CONVERT_MARK = "You turn captioning guidelines"


class FakeClient:
    """Stands in for ollama.Client: two vision models (the bigger one can think) and a text-only one."""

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
        yield SimpleNamespace(status="pulling", digest="sha256:abc", total=100, completed=40)
        yield SimpleNamespace(status="pulling", digest="sha256:abc", total=100, completed=100)
        self.models[model] = (6_000_000_000, ["completion", "vision"])

    @property
    def captions(self):
        """The calls that captioned an image (not guideline conversions)."""
        return [c for c in self.calls if not c.messages[0]["content"].startswith(CONVERT_MARK)]


DEFAULT = object()  # "press Enter": take the question's default


class ScriptedUI:
    """Answers the app's questions from a list, and fails loudly on anything unexpected."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.transcript = []
        self.offered = {}  # question -> titles of its choices

    def _take(self, kind, message):
        if not self.answers:
            asked = "\n".join(f"  {k}: {m}" for k, m, _ in self.transcript if k != "say")
            raise AssertionError(f"No answer scripted for {kind} {message!r}. Asked so far:\n{asked}")
        answer = self.answers.pop(0)
        self.transcript.append((kind, message, answer))
        return answer

    def select(self, message, choices, default=None):
        offered = [c.value for c in choices if not c.disabled]
        self.offered[message] = [c.title for c in choices]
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

    def say(self, text=""):
        self.transcript.append(("say", text, None))

    @property
    def said(self):
        return "\n".join(m for k, m, _ in self.transcript if k == "say")

    def done(self):
        assert not self.answers, f"Unused answers: {self.answers}"


@pytest.fixture(autouse=True)
def private_files(tmp_path, monkeypatch):
    """Keep saved settings and guides out of the real repo."""
    monkeypatch.setattr(cap, "PRESETS_FILE", tmp_path / "presets.toml")
    monkeypatch.setattr(cap, "MY_GUIDES_DIR", tmp_path / "my-guides")


@pytest.fixture
def images(tmp_path):
    folder = tmp_path / "odysseus"
    folder.mkdir()
    for name in ("a.png", "b.jpg", "c.webp"):
        (folder / name).write_bytes(b"fake image")
    (folder / "notes.txt").write_text("not an image")
    return folder
