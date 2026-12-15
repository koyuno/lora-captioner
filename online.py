"""Online models that write or check captions, through the official Claude API.

They use the user's own Claude API credentials: a Claude Console sign-in (`ant auth login`)
or an API key in ANTHROPIC_API_KEY. Claude plans (Pro, Max) can't be used by third-party
tools, so this never goes through a claude.ai login.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path

import anthropic
from PIL import Image

from captioner import CaptionError

# id: (name, $ per million input tokens, $ per million output tokens)
CLAUDE_MODELS = {
    "claude-opus-5-5": ("Claude Opus 5.5", 4.00, 20.00),
    "claude-sonnet-5-5": ("Claude Sonnet 5.5", 2.00, 10.00),
    "claude-haiku-5-5": ("Claude Haiku 5.5", 0.10, 0.50),
}
DEFAULT_CLAUDE = "claude-opus-5-5"
# These models can hand a declined request to another model in the same call.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}
# Tokens per image measured in testing (image, guide, caption, answer and some thinking).
TOKENS_PER_IMAGE = {"write": (3000, 1200), "check": (3300, 2100)}

MAX_SIDE = 1568          # Claude scales larger images down anyway
MAX_BYTES = 3_750_000    # stays under the 5 MB image limit once base64-encoded
KEY_FILE = Path(os.environ.get("APPDATA") or Path.home() / ".config") / "lora-captioner" / "anthropic-api-key"
SIGN_IN_HELP = (
    "To use Claude, sign in to the Claude API once: run `ant auth login` (a Claude Console account; "
    "install ant with `brew install anthropics/tap/ant`), or paste an API key from "
    "https://platform.claude.com/keys/api-keys. API use is billed to your Console account, not a Claude plan."
)


def model_name(model: str) -> str:
    return CLAUDE_MODELS.get(model, (model,))[0]


def cost_per_100(model: str, job: str = "write") -> float:
    """Rough cost of 100 images, from token counts measured in testing."""
    _, input_price, output_price = CLAUDE_MODELS.get(model, ("", 0.0, 0.0))
    tokens_in, tokens_out = TOKENS_PER_IMAGE[job]
    return 100 * (tokens_in * input_price + tokens_out * output_price) / 1_000_000


def prepare_image(path: Path) -> tuple[str, bytes]:
    """The image as Claude accepts it: PNG, JPEG, WEBP or GIF, at most 1568 px and under the size limit."""
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        kind = (image.format or "").upper()
        if kind in {"PNG", "JPEG", "WEBP", "GIF"} and max(image.size) <= MAX_SIDE and len(data) <= MAX_BYTES:
            return f"image/{kind.lower()}", data
        image = image.convert("RGBA" if image.mode in {"RGBA", "LA", "P"} else "RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        out = io.BytesIO()
        if image.mode == "RGBA":
            image.save(out, "PNG", optimize=True)
            return "image/png", out.getvalue()
        image.save(out, "JPEG", quality=92)
        return "image/jpeg", out.getvalue()


def load_saved_key() -> None:
    """Use an API key saved by the app, unless the environment already has one."""
    if not os.environ.get("ANTHROPIC_API_KEY") and KEY_FILE.is_file():
        os.environ["ANTHROPIC_API_KEY"] = KEY_FILE.read_text(encoding="utf-8").strip()


def save_key(key: str) -> Path:
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    KEY_FILE.write_text(key.strip(), encoding="utf-8")
    KEY_FILE.chmod(0o600)
    return KEY_FILE


class ClaudeModel:
    """Claude through the Claude API. Answers several images at once."""

    workers = 4

    def __init__(self, model: str = DEFAULT_CLAUDE, effort: str = "low", client: anthropic.Anthropic | None = None):
        self.model = model
        self.effort = effort  # low for writing; checking uses medium
        self.client = client or anthropic.Anthropic()
        self.label = model_name(model)

    def check_access(self) -> None:
        """Raise CaptionError if the API can't be reached with these credentials or this model."""
        try:
            self.client.models.retrieve(self.model)
        except TypeError as error:  # the SDK found no credentials at all
            if "authentication method" in str(error):
                raise CaptionError(f"Not signed in to the Claude API. {SIGN_IN_HELP}") from None
            raise
        except anthropic.AuthenticationError:
            raise CaptionError(f"The Claude API didn't accept your sign-in or key. {SIGN_IN_HELP}") from None
        except anthropic.PermissionDeniedError:
            raise CaptionError("Your Claude API key isn't allowed to use this model.") from None
        except anthropic.NotFoundError:
            raise CaptionError(f"The Claude API has no model called '{self.model}'.") from None
        except anthropic.APIConnectionError:
            raise CaptionError("Can't reach the Claude API. Check your internet connection.") from None

    def ask(self, system: str, text: str, image: Path) -> str:
        media_type, data = prepare_image(image)
        picture = {"type": "image", "source": {"type": "base64", "media_type": media_type,
                                                "data": base64.standard_b64encode(data).decode()}}
        return self._send(system, [picture, {"type": "text", "text": text}])

    def text(self, system: str, text: str) -> str:
        return self._send(system, [{"type": "text", "text": text}])

    def _send(self, system: str, content: list[dict]) -> str:
        params = {
            "model": self.model,
            "max_tokens": 4096,
            # The guide is the same for every image, so let the API cache it.
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": content}],
            "output_config": {"effort": self.effort},
        }
        try:
            if self.model in FALLBACK_MODELS:
                response = self.client.beta.messages.create(
                    **params, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                )
            else:
                response = self.client.messages.create(**params)
        except anthropic.BadRequestError as error:
            raise CaptionError(f"The Claude API refused the request: {error.message}") from None
        except anthropic.RateLimitError:
            raise CaptionError("The Claude API is busy (rate limit). Run again in a minute to finish.") from None
        except anthropic.APIConnectionError:
            raise CaptionError("Lost the connection to the Claude API.") from None
        if response.stop_reason == "refusal":
            raise CaptionError("Claude declined to describe this image.")
        answer = "".join(block.text for block in response.content if block.type == "text").strip()
        if not answer:
            raise CaptionError(f"Claude sent back no text (stop reason: {response.stop_reason}).")
        return answer
