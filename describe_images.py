#!/usr/bin/env python3
"""Caption LoRA training images with a local vision model running in Ollama.

Every image in input/<dataset>/ is copied to output/<dataset>/ together with a .txt
file of the same name that holds its caption. Run with --help to see all options.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import ollama
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
GUIDES_DIR = ROOT / "guides"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

DEFAULT_MODEL = "qwen2.5vl:7b"
DEFAULT_GUIDE = "flux2"
# AI-Toolkit replaces [trigger] with the trigger_word from its training config.
DEFAULT_TRIGGER = "[trigger]"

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


def builtin_guides() -> list[str]:
    return sorted(path.stem for path in GUIDES_DIR.glob("*.md"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Caption LoRA training images with a local Ollama vision model.",
    )
    parser.add_argument(
        "--input", type=Path, default=ROOT / "input",
        help="folder that holds your dataset folders, or one folder of images (default: input/)",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "output",
        help="where captioned datasets are written (default: output/)",
    )
    parser.add_argument("--dataset", help="caption only this folder inside --input")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"Ollama model that can read images (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--guide", default=DEFAULT_GUIDE,
        help=f"built-in guide ({', '.join(builtin_guides())}) or the path to your own guide file "
             f"(default: {DEFAULT_GUIDE})",
    )
    parser.add_argument(
        "--instruction", default="",
        help="extra directions for the model; they take priority over the guide",
    )
    parser.add_argument(
        "--trigger", default=DEFAULT_TRIGGER,
        help='text put before every caption, followed by ", "; use --trigger="" for none (default: [trigger])',
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="write new captions even where a .txt already exists",
    )
    return parser.parse_args(argv)


def load_guide(value: str) -> str:
    """Read a built-in guide by name, or any guide file by path."""
    builtin = GUIDES_DIR / f"{value}.md"
    path = builtin if builtin.is_file() else Path(value).expanduser()
    if not path.is_file():
        sys.exit(
            f"Guide '{value}' not found. Built-in guides: {', '.join(builtin_guides())}. "
            "Or give the path to your own guide file."
        )
    return path.read_text(encoding="utf-8").strip()


def build_system_prompt(guide: str, instruction: str) -> str:
    prompt = f"{BASE_PROMPT}\n\n<guide>\n{guide}\n</guide>"
    if instruction.strip():
        prompt += f"\n\n<extra_instructions>\n{instruction.strip()}\n</extra_instructions>"
    return prompt


def list_images(folder: Path) -> list[Path]:
    return sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)


def find_datasets(input_dir: Path, dataset: str | None) -> list[Path]:
    if dataset:
        folder = input_dir / dataset
        if not folder.is_dir():
            sys.exit(f"Dataset folder '{folder}' not found.")
        return [folder]
    if not input_dir.is_dir():
        sys.exit(f"Input folder '{input_dir}' not found.")
    folders = sorted(d for d in input_dir.iterdir() if d.is_dir())
    if folders:
        return folders
    if list_images(input_dir):
        return [input_dir]  # --input points straight at a folder of images
    sys.exit(f"No dataset folders in '{input_dir}'. Put each dataset in its own folder, e.g. input/my_style/.")


def check_model(client: ollama.Client, model: str) -> bool:
    """Exit with a clear message if Ollama or the model can't be used. Return whether the model can think."""
    try:
        capabilities = client.show(model).capabilities or []
    except ConnectionError:
        sys.exit("Can't reach Ollama. Start the Ollama app (or run `ollama serve`) and try again.")
    except ollama.ResponseError as error:
        if error.status_code == 404:
            sys.exit(f"Model '{model}' isn't downloaded yet. Run: ollama pull {model}")
        sys.exit(f"Ollama error: {error.error}")
    if capabilities and "vision" not in capabilities:
        sys.exit(f"Model '{model}' can't read images. Use a vision model, e.g.: ollama pull {DEFAULT_MODEL}")
    return "thinking" in capabilities


def caption_image(client: ollama.Client, model: str, system_prompt: str, image: Path, think: bool | None) -> str:
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": USER_PROMPT, "images": [image.read_bytes()]},
        ],
        think=think,
    )
    return response.message.content.strip()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    system_prompt = build_system_prompt(load_guide(args.guide), args.instruction)
    trigger = args.trigger.strip().rstrip(",").strip()
    prefix = f"{trigger}, " if trigger else ""
    datasets = find_datasets(args.input, args.dataset)

    client = ollama.Client()  # uses OLLAMA_HOST when it is set
    # Thinking makes every caption much slower, so it is turned off on models that have it.
    think = False if check_model(client, args.model) else None

    print(f"Captioning {len(datasets)} dataset(s) with {args.model}, guide: {args.guide}")
    failed = 0
    for folder in datasets:
        images = list_images(folder)
        if not images:
            print(f"{folder.name}: no images, skipped.")
            continue
        out_dir = args.output / folder.name
        out_dir.mkdir(parents=True, exist_ok=True)
        for image in tqdm(images, desc=folder.name, unit="img"):
            copy = out_dir / image.name
            if not copy.exists():
                shutil.copy2(image, copy)
            caption_file = out_dir / f"{image.stem}.txt"
            if caption_file.exists() and not args.overwrite:
                continue
            try:
                caption = caption_image(client, args.model, system_prompt, image, think)
            except Exception as error:  # keep going; the next run retries this image
                failed += 1
                tqdm.write(f"[error] {image.name}: {error}")
                continue
            caption_file.write_text(prefix + caption, encoding="utf-8")

    print(f"\nDone. Captioned datasets are in '{args.output}'.")
    if failed:
        print(f"{failed} image(s) failed. Run the same command again to retry them.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
