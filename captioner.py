"""The lora-captioner engine: captions folders of images for LoRA training with a local
vision model running in Ollama.

app.py (the terminal app) and describe_images.py (the command line) are both built on it.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import ollama
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
GUIDES_DIR = ROOT / "guides"
MY_GUIDES_DIR = ROOT / "my-guides"
PRESETS_FILE = ROOT / "presets.toml"
AI_TOOLKIT_TEMPLATE = ROOT / "examples" / "ai-toolkit-flux2-klein-9b.yaml"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

DEFAULT_MODEL = "qwen2.5vl:7b"
DEFAULT_GUIDE = "flux2"
# AI-Toolkit replaces [trigger] with the trigger_word from its training config.
DEFAULT_TRIGGER = "[trigger]"

# The model the LoRA is trained on decides which built-in guide fits. Edit freely.
BASE_MODELS = {
    "flux2": ("FLUX.2 (klein or dev)", "flux2"),
    "qwen-image": ("Qwen-Image", "flux2"),
    "z-image": ("Z-Image", "flux2"),
    "flux1": ("FLUX.1", "natural"),
    "sdxl": ("SDXL", "natural"),
    "anime": ("Anime: Illustrious, NoobAI, Pony", "tags"),
    "video": ("Video: Wan, LTX", "natural"),
    "other": ("Other", "natural"),
}

# What the LoRA should learn. Whatever the captions leave out, the trigger word learns,
# so each type comes with an instruction that keeps its subject out of the captions.
LORA_TYPES = {
    "style": ("A style", ""),
    "character": (
        "A character or person",
        "Don't describe the character's face, hair, body or other features that never change. "
        "Describe clothing, pose, expression and setting.",
    ),
    "object": (
        "An object or product",
        'Name the main object only by what it is (for example "the bottle") and don\'t describe its fixed design. '
        "Describe how it is placed, what is around it and the setting.",
    ),
    "other": ("Something else", ""),
}

BASE_PROMPT = (
    "You write captions for the images in a LoRA training dataset. "
    "Follow the captioning guide below. If extra instructions are given, they take priority over the guide.\n"
    "Reply with the caption only: no preamble, no quotes, no markdown and no line breaks. "
    "Do not add a trigger word or token; one is added automatically."
)
# The guide stays in the system prompt so Ollama can reuse it across images; this
# reminder made small models (qwen2.5vl:7b) keep to the guide's length and leave-out list.
USER_PROMPT = (
    "Write the caption for this image. "
    "Follow the guide exactly, including its length and everything it says to leave out."
)
CONVERT_PROMPT = """You turn captioning guidelines into caption guides for a LoRA captioning tool. A small vision model reads the guide to caption images, so it must be short, concrete and in exactly this format:

# <short title>

<one sentence: what kind of captions these are>

## Write

- <what to describe, in order; one short bullet per rule>

## Leave out

- <kind of words>: <comma-separated words that must never appear in a caption>

## Examples

<two or three example captions, each its own paragraph>

Keep every concrete rule from the guideline (order, length, wording) and nothing else: no website text, no rules it doesn't have. Under Leave out, list only literal words that must never appear in a caption; write anything else to avoid (such as guessing names) as a rule under Write. If the guideline has example captions, copy two or three of them exactly, without any trigger word or token. If it has none, write examples that follow its rules. Reply with the guide only."""


class CaptionError(Exception):
    """A problem the user can fix. The message says how."""


@dataclass
class Settings:
    """One set of answers. Saved settings (presets) live in presets.toml."""

    folder: str = ""
    base_model: str = "flux2"
    learns: str = "style"
    guide: str = DEFAULT_GUIDE
    instruction: str = ""
    writer: str = "local"
    model: str = DEFAULT_MODEL
    trigger: str = DEFAULT_TRIGGER

    @property
    def images_dir(self) -> Path:
        return Path(self.folder).expanduser()

    @property
    def output_dir(self) -> Path:
        return output_dir_for(self.images_dir)

    def instructions(self) -> str:
        """The LoRA type's instruction and the user's own, as one block."""
        parts = [LORA_TYPES.get(self.learns, ("", ""))[1], self.instruction.strip()]
        return "\n".join(part for part in parts if part)


@dataclass
class RunResult:
    captioned: int = 0
    skipped: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)
    flagged: dict[str, list[str]] = field(default_factory=dict)  # caption file -> words the guide leaves out


# --- Folders ---------------------------------------------------------------

def list_images(folder: Path) -> list[Path]:
    return sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)


def output_dir_for(images_dir: Path) -> Path:
    """A folder's captioned copy goes next to it, in <folder>_captioned."""
    return images_dir.with_name(f"{images_dir.name}_captioned")


def count_done(images: list[Path], out_dir: Path) -> int:
    return sum((out_dir / f"{image.stem}.txt").exists() for image in images)


# --- Guides ----------------------------------------------------------------

def builtin_guides() -> list[str]:
    return sorted(p.stem for p in GUIDES_DIR.glob("*.md") if p.stem.lower() != "readme")


def my_guides() -> list[Path]:
    return sorted(MY_GUIDES_DIR.glob("*.md")) if MY_GUIDES_DIR.is_dir() else []


def guide_path(value: str) -> Path | None:
    """A built-in guide by name, or any guide file by path (relative paths also work from the repo)."""
    builtin = GUIDES_DIR / f"{value}.md"
    if builtin.is_file():
        return builtin
    path = Path(value).expanduser()
    for candidate in (path, ROOT / path):
        if candidate.is_file():
            return candidate
    return None


def load_guide(value: str) -> str:
    path = guide_path(value)
    if path is None:
        raise CaptionError(
            f"Guide '{value}' not found. Built-in guides: {', '.join(builtin_guides())}. "
            "Or give the path to your own guide file."
        )
    return path.read_text(encoding="utf-8").strip()


def guide_title(guide: str) -> str:
    for line in guide.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    first = guide.strip().splitlines()[0] if guide.strip() else ""
    return first[:60] or "Untitled guide"


def looks_like_guide(text: str) -> bool:
    return "## Write" in text and "## Examples" in text


def leave_out_terms(guide: str) -> list[str]:
    """The words a guide lists under '## Leave out'.

    Either after a colon ('- Art style: painterly, watercolor') or as a plain list of three or
    more short items ('- painterly, watercolor, sketch'). Sentences such as '- Guesses about
    names, places or story.' are rules, not word lists, and are skipped.
    """
    section = re.search(r"^## Leave out[^\n]*\n(.*?)(?=^#|\Z)", guide, re.M | re.S)
    terms: list[str] = []
    for line in section.group(1).splitlines() if section else []:
        line = line.strip()
        if not line.startswith(("-", "*")):
            continue
        body = line[1:].strip()
        items = [item.strip().strip(".").strip().lower() for item in body.rsplit(":", 1)[-1].split(",")]
        items = [item for item in items if item]
        if ":" not in body and (len(items) < 3 or any(len(item.split()) > 3 for item in items)):
            continue
        terms += [item for item in items if len(item.split()) <= 3 and item not in terms]
    return terms


def find_terms(text: str, terms: list[str]) -> list[str]:
    """Which of the terms appear in the text. "low poly" also matches "low-poly"."""
    found = []
    for term in terms:
        pattern = r"[\s-]+".join(re.escape(word) for word in re.split(r"[\s-]+", term) if word)
        if pattern and re.search(rf"(?<![\w-]){pattern}(?![\w-])", text, re.I):
            found.append(term)
    return found


def flag_captions(out_dir: Path, terms: list[str]) -> dict[str, list[str]]:
    """Captions that still use words the guide says to leave out."""
    flagged = {}
    for caption_file in sorted(out_dir.glob("*.txt")) if terms else []:
        found = find_terms(caption_file.read_text(encoding="utf-8"), terms)
        if found:
            flagged[caption_file.name] = found
    return flagged


def strip_html(text: str) -> str:
    """Rough text from a saved web page, so a copied guideline can be read either way."""
    if not re.search(r"<(html|body|div|p|article)\b", text, re.I):
        return text
    text = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", text)
    text = re.sub(r"(?i)<br\s*/?>|</(p|div|li|h\d)>", "\n", text)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()


def convert_guideline(client: ollama.Client, model: str, raw: str, think: bool | None = None) -> str:
    """Turn a model maker's captioning guideline (for example a web page saved as text) into a guide."""
    raw = strip_html(raw).strip()
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": CONVERT_PROMPT},
            {"role": "user", "content": f"<guideline>\n{raw}\n</guideline>"},
        ],
        think=think,
        options=context_options(CONVERT_PROMPT + raw),
    )
    guide = re.sub(r"^```[\w-]*\n|\n?```\s*$", "", response.message.content.strip()).strip()
    if not looks_like_guide(guide):
        raise CaptionError("The model couldn't turn this guideline into a guide, so it will be used as it is.")
    return guide + "\n"


def save_my_guide(name: str, text: str) -> Path:
    MY_GUIDES_DIR.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "my-guide"
    path = MY_GUIDES_DIR / f"{slug}.md"
    path.write_text(text, encoding="utf-8")
    return path


# --- Captioning ------------------------------------------------------------

def build_system_prompt(guide: str, instruction: str = "") -> str:
    prompt = f"{BASE_PROMPT}\n\n<guide>\n{guide}\n</guide>"
    if instruction.strip():
        prompt += f"\n\n<extra_instructions>\n{instruction.strip()}\n</extra_instructions>"
    return prompt


def context_options(prompt: str) -> dict:
    """Ask for a bigger context window when a long guide might not fit the default one.

    Ollama picks the default per machine (128k tokens on a big Mac, much less on small GPUs)
    and silently cuts off whatever doesn't fit, which would drop the start of the guide.
    """
    needed = len(prompt) // 3 + 2500  # the text, plus room for one image and the answer
    if needed <= 4096:
        return {}
    size = 8192
    while size < needed and size < 65536:
        size *= 2
    return {"num_ctx": size}


def trigger_prefix(trigger: str) -> str:
    trigger = trigger.strip().rstrip(",").strip()
    return f"{trigger}, " if trigger else ""


def connect() -> ollama.Client:
    return ollama.Client()  # uses OLLAMA_HOST when it is set


def check_model(client: ollama.Client, model: str) -> bool:
    """Raise CaptionError if Ollama or the model can't be used. Return whether the model can think."""
    try:
        capabilities = client.show(model).capabilities or []
    except ConnectionError:
        raise CaptionError("Can't reach Ollama. Start the Ollama app (or run `ollama serve`) and try again.") from None
    except ollama.ResponseError as error:
        if error.status_code == 404:
            raise CaptionError(f"Model '{model}' isn't downloaded yet. Run: ollama pull {model}") from None
        raise CaptionError(f"Ollama error: {error.error}") from None
    if capabilities and "vision" not in capabilities:
        raise CaptionError(f"Model '{model}' can't read images. Use a vision model, e.g.: ollama pull {DEFAULT_MODEL}")
    return "thinking" in capabilities


def vision_models(client: ollama.Client) -> list[tuple[str, int]]:
    """Installed models that can read images, biggest first, as (name, size in bytes)."""
    found = []
    for entry in client.list().models:
        try:
            capabilities = client.show(entry.model).capabilities or []
        except ollama.ResponseError:
            continue
        if "vision" in capabilities:
            found.append((entry.model, entry.size or 0))
    return sorted(found, key=lambda item: -item[1])


def caption_image(
    client: ollama.Client, model: str, system_prompt: str, image: Path,
    think: bool | None = None, options: dict | None = None,
) -> str:
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": USER_PROMPT, "images": [image.read_bytes()]},
        ],
        think=think,  # None leaves the model's default; False turns thinking off
        options=options or None,
    )
    return response.message.content.strip()


def caption_folder(
    client: ollama.Client, images_dir: Path, out_dir: Path, *, model: str, guide: str,
    instruction: str = "", trigger: str = DEFAULT_TRIGGER, overwrite: bool = False,
    only: set[str] | None = None, think: bool | None = None, progress: bool = True,
) -> RunResult:
    """Copy each image to out_dir and write its caption next to it. `only` limits the run to those image names."""
    system_prompt = build_system_prompt(guide, instruction)
    options = context_options(system_prompt)
    prefix = trigger_prefix(trigger)
    out_dir.mkdir(parents=True, exist_ok=True)
    images = [image for image in list_images(images_dir) if only is None or image.name in only]
    result = RunResult()
    for image in tqdm(images, desc="Captioning", unit="img", disable=not progress):
        copy = out_dir / image.name
        if not copy.exists():
            shutil.copy2(image, copy)
        caption_file = out_dir / f"{image.stem}.txt"
        if caption_file.exists() and not overwrite:
            result.skipped += 1
            continue
        try:
            caption = caption_image(client, model, system_prompt, image, think, options)
        except Exception as error:  # keep going; the next run retries this image
            result.failed.append((image.name, str(error)))
            tqdm.write(f"[error] {image.name}: {error}")
            continue
        caption_file.write_text(prefix + caption, encoding="utf-8")
        result.captioned += 1
    result.flagged = flag_captions(out_dir, leave_out_terms(guide))
    return result


# --- Saved settings (presets.toml) ------------------------------------------

def load_presets(path: Path | None = None) -> tuple[str, dict[str, Settings]]:
    """Return (name of the last used, {name: settings})."""
    path = path or PRESETS_FILE
    if not path.is_file():
        return "", {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise CaptionError(f"{path.name} has a mistake in it ({error}). Fix it, or delete the file to start over.") from None
    known = {f.name for f in fields(Settings)}
    presets = {
        name: Settings(**{key: str(value) for key, value in values.items() if key in known})
        for name, values in data.get("presets", {}).items()
        if isinstance(values, dict)
    }
    last = data.get("last", "")
    return (last if last in presets else next(iter(presets), "")), presets


def save_presets(last: str, presets: dict[str, Settings], path: Path | None = None) -> None:
    path = path or PRESETS_FILE
    lines = [
        "# Saved settings for lora-captioner. The app writes this file, and you can edit it too.",
        "# Delete it to start over.",
        f"last = {_toml_string(last)}",
        "",
    ]
    for name, settings in presets.items():
        lines.append(f"[presets.{_toml_key(name)}]")
        lines += [f"{key} = {_toml_string(value)}" for key, value in asdict(settings).items()]
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _toml_string(value: object) -> str:
    return json.dumps(str(value), ensure_ascii=False)  # a JSON string is also a valid TOML string


def _toml_key(key: str) -> str:
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else _toml_string(key)


# --- Training ----------------------------------------------------------------

def suggest_trigger(name: str) -> str:
    """A made-up trigger word from a folder name: odysseus -> 0dy55eus. Real words drag in what the model knows."""
    base = re.sub(r"[^a-z0-9]", "", name.lower()) or "mystyle"
    token = base.replace("o", "0").replace("ss", "55")
    if token == base:
        for letter, digit in (("e", "3"), ("a", "4"), ("i", "1"), ("s", "5")):
            if letter in base:
                return base.replace(letter, digit, 1)
        return f"{base}_x"
    return token


def sample_prompts(out_dir: Path, trigger_word: str, prefix: str, count: int = 6) -> list[str]:
    """Training sample prompts from the dataset's own captions: the first sentence of a few of them."""
    captions = [p.read_text(encoding="utf-8").strip() for p in sorted(out_dir.glob("*.txt"))]
    prompts = []
    for text in captions[:: max(1, len(captions) // count)][:count]:
        if prefix and text.startswith(prefix):
            text = text[len(prefix):]
        first = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
        prompts.append(f"{trigger_word}, {first}" if trigger_word else first)
    return prompts


def make_ai_toolkit_config(out_dir: Path, name: str, trigger_word: str, prefix: str) -> Path:
    """An AI-Toolkit config for a FLUX.2 [klein] 9B LoRA on this dataset, saved next to it."""
    text = AI_TOOLKIT_TEMPLATE.read_text(encoding="utf-8")

    def set_value(key: str, value: str) -> None:
        nonlocal text
        text, count = re.subn(
            rf"^(\s*(?:- )?{key}: ).*$", lambda m: m.group(1) + json.dumps(value, ensure_ascii=False),
            text, count=1, flags=re.M,
        )
        if count != 1:
            raise CaptionError(f"The AI-Toolkit template has no '{key}' line.")

    set_value("name", f"{name}_lora_v1")  # the first "name:" is the job's; meta's comes last
    set_value("trigger_word", trigger_word)
    set_value("folder_path", str(out_dir))
    prompts = sample_prompts(out_dir, trigger_word, prefix)
    if prompts:
        block = "".join(
            f"          - prompt: {json.dumps(p, ensure_ascii=False)}\n            control_path_1: \"\"\n" for p in prompts
        )
        text = re.sub(
            r"(        samples:\n)(?:          - prompt: .*\n            control_path_1: .*\n)+",
            lambda m: m.group(1) + block, text, count=1,
        )
    destination = out_dir.with_name(f"{name}_ai-toolkit.yaml")
    destination.write_text(text, encoding="utf-8")
    return destination
