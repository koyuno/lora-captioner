#!/usr/bin/env python3
"""lora-captioner from the command line, for scripts and agents.

For the guided version that asks questions instead, run app.py (or double-click start).
Run with --help to see all options.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import captioner as cap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Caption LoRA training images with a local Ollama vision model.",
        epilog="For a guided version that asks questions instead, run: python3 app.py",
    )
    parser.add_argument(
        "--preset", help="use settings saved by the app (in presets.toml); the other options override them",
    )
    parser.add_argument(
        "--input", type=Path,
        help="a folder of images, or a folder of dataset folders (default: input/)",
    )
    parser.add_argument(
        "--output", type=Path,
        help="where the captioned copy goes (default: <folder>_captioned next to a folder of images, "
             "or output/ for dataset folders)",
    )
    parser.add_argument("--dataset", help="caption only this folder inside --input")
    parser.add_argument("--model", help=f"Ollama model that can read images (default: {cap.DEFAULT_MODEL})")
    parser.add_argument(
        "--guide",
        help=f"built-in guide ({', '.join(cap.builtin_guides())}) or the path to your own guide file "
             f"(default: {cap.DEFAULT_GUIDE})",
    )
    parser.add_argument("--instruction", help="extra directions for the model; they take priority over the guide")
    parser.add_argument(
        "--trigger",
        help='text put before every caption, followed by ", "; use --trigger="" for none (default: [trigger])',
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="write new captions even where a .txt already exists",
    )
    return parser.parse_args(argv)


def plan_jobs(args: argparse.Namespace, preset: cap.Settings | None) -> list[tuple[Path, Path]]:
    """Which folders to caption, as (images folder, output folder) pairs."""
    default_input = cap.ROOT / "input"
    if preset is not None and args.input is None and not args.dataset:
        images = preset.images_dir
        return [(images, args.output or cap.output_dir_for(images))]
    input_dir = args.input or default_input
    if args.dataset:
        folder = input_dir / args.dataset
        if not folder.is_dir():
            raise cap.CaptionError(f"Dataset folder '{folder}' not found.")
        return [(folder, (args.output or cap.ROOT / "output") / folder.name)]
    if not input_dir.is_dir():
        raise cap.CaptionError(f"Input folder '{input_dir}' not found.")
    folders = sorted(d for d in input_dir.iterdir() if d.is_dir())
    if folders:
        return [(folder, (args.output or cap.ROOT / "output") / folder.name) for folder in folders]
    if cap.list_images(input_dir):  # a single folder of images
        default_output = cap.ROOT / "output" if input_dir.resolve() == default_input else cap.output_dir_for(input_dir)
        return [(input_dir, args.output or default_output)]
    raise cap.CaptionError(
        f"No images or dataset folders in '{input_dir}'. Put each dataset in its own folder, e.g. input/my_style/."
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        preset = None
        if args.preset:
            _, presets = cap.load_presets()
            if args.preset not in presets:
                saved = ", ".join(presets) or "none yet"
                raise cap.CaptionError(f"No saved settings called '{args.preset}'. Saved settings: {saved}.")
            preset = presets[args.preset]
        settings = preset or cap.Settings()
        model = args.model or settings.model
        guide_name = args.guide or settings.guide
        guide = cap.load_guide(guide_name)
        instruction = "\n".join(part for part in (settings.instructions(), (args.instruction or "").strip()) if part)
        trigger = settings.trigger if args.trigger is None else args.trigger
        jobs = plan_jobs(args, preset)
        client = cap.connect()
        think = False if cap.check_model(client, model) else None  # thinking is much slower and not needed here
    except cap.CaptionError as error:
        sys.exit(str(error))

    print(f"Captioning {len(jobs)} folder(s) with {model}, guide: {guide_name}")
    failed = 0
    for images_dir, out_dir in jobs:
        if not cap.list_images(images_dir):
            print(f"{images_dir.name}: no images, skipped.")
            continue
        result = cap.caption_folder(
            client, images_dir, out_dir, model=model, guide=guide, instruction=instruction,
            trigger=trigger, overwrite=args.overwrite, think=think,
        )
        failed += len(result.failed)
        print(f"{images_dir.name}: {result.captioned} captioned, {result.skipped} already done -> {out_dir}")
        for caption_file, words in result.flagged.items():
            print(f"  {caption_file} uses words the guide says to leave out: {', '.join(words)}")
    if failed:
        print(f"{failed} image(s) failed. Run the same command again to retry them.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
