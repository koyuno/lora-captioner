#!/usr/bin/env python3
"""lora-captioner in the terminal: answer a few questions, get captions.

Start it with start.bat (Windows), start.command (macOS) or ./start.sh (Linux), or run: python3 app.py
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import questionary
from questionary import Choice
from tqdm import tqdm

import captioner as cap

OLLAMA_DOWNLOAD = "https://ollama.com/download"
GUIDE_EXAMPLE = cap.GUIDES_DIR / "flux2.md"
GUIDE_HOWTO = cap.GUIDES_DIR / "README.md"
STYLE = questionary.Style([
    ("qmark", "fg:#e0a84b bold"), ("question", "bold"), ("pointer", "fg:#e0a84b bold"),
    ("highlighted", "fg:#e0a84b bold"), ("answer", "fg:#7fb4ff"), ("disabled", "fg:#6c717a italic"),
])
BACK = "__back__"


class UI:
    """Every question goes through here, so the whole flow can be tested with scripted answers."""

    def select(self, message, choices, default=None):
        return questionary.select(message, choices=choices, default=default, style=STYLE).unsafe_ask()

    def text(self, message, default="", validate=None):
        return questionary.text(message, default=default, validate=validate, style=STYLE).unsafe_ask()

    def path(self, message, validate=None, only_directories=True):
        return questionary.path(
            message, validate=validate, only_directories=only_directories, style=STYLE,
        ).unsafe_ask()

    def confirm(self, message, default=True):
        return questionary.confirm(message, default=default, style=STYLE).unsafe_ask()

    def say(self, text=""):
        print(text)


class App:
    def __init__(self, ui: UI, connect=cap.connect):
        self.ui = ui
        self.connect = connect
        self.client = None
        self.pending_guideline: Path | None = None

    # --- Screens -------------------------------------------------------------

    def run(self) -> None:
        self.ui.say("\n  LoRA Captioner\n")
        while True:
            last, presets = cap.load_presets()
            if not presets:
                if self.new_settings(presets) != "back":
                    return
                continue
            choices = [Choice(f'Caption again with "{last}"   {describe(presets[last])}', "again"),
                       Choice("Caption with new settings", "new")]
            if len(presets) >= 2:
                choices.append(Choice("Saved settings", "saved"))
            choices.append(Choice("Quit", "quit"))
            action = self.ui.select("What do you want to do?", choices)
            if action == "quit":
                return
            if action == "saved":
                name = self.saved_settings(presets)
                if name is None or self.repeat(name, presets) == "back":
                    continue
                return
            outcome = self.repeat(last, presets) if action == "again" else self.new_settings(presets)
            if outcome != "back":
                return

    def new_settings(self, presets: dict[str, cap.Settings]) -> str:
        settings = cap.Settings(model="")  # no model yet, so the biggest installed one is suggested
        settings.folder = str(self.ask_folder())
        settings.base_model = self.ask_base_model(settings.base_model)
        settings.learns = self.ask_learns(settings.learns)
        self.ask_guide(settings)
        if not self.ask_writer(settings):
            return "stop"
        self.finish_guide(settings)
        settings.trigger = self.ask_trigger(settings)
        return self.review_and_run(settings, None, presets)

    def repeat(self, name: str, presets: dict[str, cap.Settings]) -> str:
        settings = presets[name]
        images = cap.list_images(settings.images_dir) if settings.images_dir.is_dir() else []
        if images:
            new = len(images) - cap.count_done(images, settings.output_dir)
            if not self.ui.confirm(f"Same folder?  {short(settings.images_dir)} · {len(images)} images, {new} new"):
                settings.folder = str(self.ask_folder())
        else:
            self.ui.say(f"  The saved folder {short(settings.images_dir)} isn't there any more, or has no images.")
            settings.folder = str(self.ask_folder())
        if not self.ensure_ollama():
            return "stop"
        return self.review_and_run(settings, name, presets)

    def review_and_run(self, settings: cap.Settings, name: str | None, presets: dict[str, cap.Settings]) -> str:
        while True:
            images = cap.list_images(settings.images_dir)
            done = cap.count_done(images, settings.output_dir)
            self.show_summary(settings, len(images), done)
            if done == 0:
                choices = [Choice("Start", "start")]
            elif done < len(images):
                choices = [Choice(f"Caption the {len(images) - done} new images", "start"),
                           Choice(f"Redo all {len(images)}", "redo-all")]
            else:
                choices = [Choice("Show the results", "results"), Choice(f"Redo all {len(images)}", "redo-all")]
            choices += [Choice("Change something", "change"), Choice("Back", BACK)]
            action = self.ui.select("Start?", choices)
            if action == BACK:
                return "back"
            if action == "change":
                self.change_something(settings)
                continue
            name = self.save(settings, name, presets)
            return self.run_and_show(settings, name, overwrite=action == "redo-all",
                                     caption=action != "results")

    def run_and_show(self, settings: cap.Settings, name: str, overwrite: bool, caption: bool) -> str:
        client = self.ensure_ollama()
        if client is None:
            return "stop"
        try:
            guide = cap.load_guide(settings.guide)
            think = False if cap.check_model(client, settings.model) else None
        except cap.CaptionError as error:
            self.ui.say(f"  {error}")
            return "stop"
        if caption:
            self.ui.say("")
            result = cap.caption_folder(
                client, settings.images_dir, settings.output_dir, model=settings.model, guide=guide,
                instruction=settings.instructions(), trigger=settings.trigger, overwrite=overwrite, think=think,
            )
        else:
            result = cap.RunResult(flagged=cap.flag_captions(settings.output_dir, cap.leave_out_terms(guide)))
        return self.results(settings, name, result, guide, think)

    def results(self, settings, name, result, guide, think) -> str:
        while True:
            total = len(list(settings.output_dir.glob("*.txt")))
            self.ui.say(f"\n  Done: {total} captions in {short(settings.output_dir)}")
            for image, error in result.failed:
                self.ui.say(f"    Couldn't caption {image}: {error}")
            if result.flagged:
                self.ui.say(f"  {len(result.flagged)} caption(s) use words the guide says to leave out:")
                for caption_file, words in list(result.flagged.items())[:10]:
                    self.ui.say(f"    {caption_file}: {', '.join(words)}")
            choices = [Choice("Open the folder", "open")]
            if result.flagged:
                choices.append(Choice(f"Redo the {len(result.flagged)} flagged caption(s)", "redo"))
            if settings.base_model == "flux2":
                choices.append(Choice("Make an AI-Toolkit config for this dataset", "ai-toolkit"))
            choices.append(Choice("Done", "done"))
            action = self.ui.select("What next?", choices)
            if action == "done":
                return "done"
            if action == "open":
                open_folder(settings.output_dir)
            elif action == "redo":
                words = sorted({word for found in result.flagged.values() for word in found})
                only = {image.name for image in cap.list_images(settings.images_dir)
                        if f"{image.stem}.txt" in result.flagged}
                extra = f"Never use these words: {', '.join(words)}."
                result = cap.caption_folder(
                    self.client, settings.images_dir, settings.output_dir, model=settings.model, guide=guide,
                    instruction="\n".join(p for p in (settings.instructions(), extra) if p),
                    trigger=settings.trigger, overwrite=True, only=only, think=think,
                )
            elif action == "ai-toolkit":
                trigger_word = settings.trigger
                if not trigger_word or trigger_word == cap.DEFAULT_TRIGGER:
                    trigger_word = self.ui.text(
                        "Trigger word for training (AI-Toolkit puts it where [trigger] is):",
                        default=cap.suggest_trigger(settings.images_dir.name), validate=not_empty,
                    ).strip()
                path = cap.make_ai_toolkit_config(
                    settings.output_dir, name, trigger_word, cap.trigger_prefix(settings.trigger),
                )
                self.ui.say(f"  Saved {short(path)}.")
                self.ui.say("  Open it and set training_folder to where AI-Toolkit should save the LoRA.")

    def saved_settings(self, presets: dict[str, cap.Settings]) -> str | None:
        choices = [Choice(f"{name}   {describe(settings)}", name) for name, settings in presets.items()]
        name = self.ui.select("Which saved settings?", choices + [Choice("Back", BACK)])
        if name == BACK:
            return None
        action = self.ui.select(f'"{name}"', [Choice("Caption with these settings", "use"), Choice("Rename", "rename"),
                                             Choice("Delete", "delete"), Choice("Back", BACK)])
        last, _ = cap.load_presets()
        if action == "use":
            return name
        if action == "rename":
            new_name = self.ui.text("New name:", default=name, validate=not_empty).strip()
            presets = {(new_name if key == name else key): value for key, value in presets.items()}
            cap.save_presets(new_name if last == name else last, presets)
        elif action == "delete" and self.ui.confirm(f'Delete "{name}"?', default=False):
            presets.pop(name)
            cap.save_presets(last if last != name else next(iter(presets), ""), presets)
        return None

    def show_summary(self, settings: cap.Settings, count: int, done: int) -> None:
        try:
            guide = cap.guide_title(cap.load_guide(settings.guide))
        except cap.CaptionError:
            guide = f"{settings.guide} (not found)"
        start = f"start with {settings.trigger}" if settings.trigger else "no trigger word"
        lines = [
            f"\n  Ready to caption {count} images",
            f"    Folder       {short(settings.images_dir)}",
            f"    Training     {label(cap.BASE_MODELS, settings.base_model)} · "
            f"{label(cap.LORA_TYPES, settings.learns).lower()}",
            f"    Captions     {guide} · {start}",
        ]
        if settings.instruction:
            lines.append(f"    Extra        {settings.instruction[:70]}")
        lines += [f"    Written by   {settings.model} on this computer",
                  f"    Saved to     {short(settings.output_dir)}"]
        if done:
            lines.append(f"    ({done} already have captions)")
        self.ui.say("\n".join(lines) + "\n")

    def change_something(self, settings: cap.Settings) -> None:
        choice = self.ui.select("What do you want to change?", [
            Choice("Folder", "folder"), Choice("Model you're training on", "base"),
            Choice("What the LoRA learns", "learns"), Choice("Caption guide", "guide"),
            Choice("Model that writes the captions", "writer"), Choice("Trigger word", "trigger"),
            Choice("Nothing, go back", BACK),
        ])
        if choice == "folder":
            settings.folder = str(self.ask_folder())
        elif choice == "base":
            was_default = settings.guide == cap.BASE_MODELS.get(settings.base_model, ("", ""))[1]
            settings.base_model = self.ask_base_model(settings.base_model)
            if was_default:  # follow the new model's guide unless the user picked another one
                settings.guide = cap.BASE_MODELS[settings.base_model][1]
        elif choice == "learns":
            settings.learns = self.ask_learns(settings.learns)
        elif choice == "guide":
            self.ask_guide(settings)
            if self.pending_guideline and self.ensure_ollama():
                self.finish_guide(settings)
        elif choice == "writer":
            self.ask_writer(settings)
        elif choice == "trigger":
            settings.trigger = self.ask_trigger(settings)

    # --- Questions -------------------------------------------------------------

    def ask_folder(self) -> Path:
        def validate(text: str):
            folder = clean_path(text)
            if not text.strip():
                return "Drag a folder here, or type its path."
            if not folder.is_dir():
                return "That folder doesn't exist."
            if not cap.list_images(folder):
                return "There are no images in that folder (PNG, JPG, WEBP or BMP)."
            return True

        folder = clean_path(self.ui.path("Drag your image folder here and press Enter:", validate=validate)).resolve()
        self.ui.say(f"  {len(cap.list_images(folder))} images found.")
        return folder

    def ask_base_model(self, default: str) -> str:
        choices = [Choice(name, key) for key, (name, _) in cap.BASE_MODELS.items()]
        return self.ui.select("Which model are you training on?", choices,
                              default=default if default in cap.BASE_MODELS else None)

    def ask_learns(self, default: str) -> str:
        choices = [Choice(name, key) for key, (name, _) in cap.LORA_TYPES.items()]
        return self.ui.select("What should the LoRA learn?", choices,
                              default=default if default in cap.LORA_TYPES else None)

    def ask_guide(self, settings: cap.Settings) -> None:
        builtin = cap.BASE_MODELS[settings.base_model][1]
        self.ui.say(f"  A guide tells the model how to write captions. Here's one: {GUIDE_EXAMPLE}")
        self.ui.say(f"  How to write your own: {GUIDE_HOWTO}")
        choices = [Choice(f"No, use the built-in guide: {cap.guide_title(cap.load_guide(builtin))}", "builtin")]
        for path in cap.my_guides():
            choices.append(Choice(f"Use my guide: {cap.guide_title(path.read_text(encoding='utf-8'))}",
                                  f"mine:{relative(path)}"))
        choices += [Choice("Yes, I have a guideline file", "file"), Choice("I'll type what I want", "type")]
        model_name = label(cap.BASE_MODELS, settings.base_model).split(" (")[0]
        choice = self.ui.select(f"Do you have a captioning guideline for {model_name}?", choices)
        self.pending_guideline = None
        settings.instruction = ""
        settings.guide = builtin
        if choice.startswith("mine:"):
            settings.guide = choice.removeprefix("mine:")
        elif choice == "type":
            settings.instruction = self.ui.text("What should the captions do? (one line)", validate=not_empty).strip()
        elif choice == "file":
            def validate(text: str):
                return clean_path(text).is_file() or "That file doesn't exist."
            self.pending_guideline = clean_path(
                self.ui.path("Drag the guideline file here and press Enter:", validate=validate,
                             only_directories=False)
            )

    def finish_guide(self, settings: cap.Settings) -> None:
        """Turn a guideline file into a guide once a model is ready, and let the user approve it."""
        path, self.pending_guideline = self.pending_guideline, None
        if path is None:
            return
        raw = path.read_text(encoding="utf-8", errors="replace")
        if cap.looks_like_guide(raw):
            settings.guide = relative(cap.save_my_guide(path.stem, raw))
            self.ui.say(f"  That's already a guide. Saved it as {settings.guide}.")
            return
        models = cap.vision_models(self.client)
        guide = None
        if models:
            model = models[0][0]  # the biggest model converts most faithfully
            self.ui.say(f"  Turning {path.name} into a guide with {model}...")
            try:
                think = False if cap.check_model(self.client, model) else None
                guide = cap.convert_guideline(self.client, model, raw, think=think)
            except cap.CaptionError as error:
                self.ui.say(f"  {error}")
        if guide:
            self.ui.say("\n" + "\n".join(f"    {line}" for line in guide.splitlines()) + "\n")
            if self.ui.confirm("Use this guide?"):
                settings.guide = relative(cap.save_my_guide(path.stem, guide))
                self.ui.say(f"  Saved as {settings.guide}. You can edit it any time.")
                return
        settings.guide = relative(cap.save_my_guide(path.stem, raw))
        self.ui.say(f"  Using {path.name} as it is (saved as {settings.guide}).")

    def ask_writer(self, settings: cap.Settings) -> bool:
        if not self.ensure_ollama():
            return False
        models = cap.vision_models(self.client)
        if not models:
            question = f"There's no model that can read images yet. Download {cap.DEFAULT_MODEL} (about 6 GB)?"
            if not self.ui.confirm(question):
                self.ui.say(f"  You can download it later with: ollama pull {cap.DEFAULT_MODEL}")
                return False
            self.download(cap.DEFAULT_MODEL)
            models = cap.vision_models(self.client)
            if not models:
                return False
        names = [name for name, _ in models]
        if len(names) == 1:
            settings.model = names[0]
            self.ui.say(f"  Captions will be written by {settings.model}.")
            return True
        self.ui.say("  Bigger models write more accurate captions; smaller ones are faster.")
        choices = [Choice(f"{name}   {size / 1e9:.0f} GB", name) for name, size in models]
        choices.append(Choice("Online providers (Claude, Codex...)", "online", disabled="coming soon"))
        default = settings.model if settings.model in names else names[0]
        settings.model = self.ui.select("Which model should write the captions?", choices, default=default)
        return True

    def ask_trigger(self, settings: cap.Settings) -> str:
        choices = [Choice("[trigger] placeholder, AI-Toolkit fills it in (recommended)", cap.DEFAULT_TRIGGER),
                   Choice("My own trigger word", "own"), Choice("No trigger word", "")]
        current = settings.trigger if settings.trigger in (cap.DEFAULT_TRIGGER, "") else "own"
        choice = self.ui.select("How should each caption start?", choices, default=current)
        if choice != "own":
            return choice
        suggestion = settings.trigger if current == "own" else cap.suggest_trigger(settings.images_dir.name)
        return self.ui.text("Trigger word:", default=suggestion, validate=not_empty).strip()

    # --- Helpers ---------------------------------------------------------------

    def save(self, settings: cap.Settings, name: str | None, presets: dict[str, cap.Settings]) -> str:
        if name is None:
            suggestion = re.sub(r"[^\w-]+", "-", settings.images_dir.name).strip("-") or "my-settings"
            while True:
                name = self.ui.text("Save these settings as:", default=suggestion, validate=not_empty).strip()
                if name not in presets or self.ui.confirm(f'Replace the saved settings called "{name}"?'):
                    break
        presets[name] = settings
        cap.save_presets(name, presets)
        return name

    def ensure_ollama(self):
        """Make sure Ollama is installed and running; start it if needed."""
        if self.client is not None:
            return self.client
        client = self.connect()
        while not server_up(client):
            if ollama_installed():
                self.ui.say("  Starting Ollama...")
                start_ollama()
                if wait_for(client):
                    break
                self.ui.say("  Ollama didn't start. Open the Ollama app.")
                if not self.ui.confirm("Check again?"):
                    return None
            else:
                self.ui.say(f"  Captions are written by a model running in Ollama. Install it from {OLLAMA_DOWNLOAD}")
                if not self.ui.confirm("Installed it? Check again"):
                    return None
        self.client = client
        return client

    def download(self, model: str) -> None:
        bar, digest = None, None
        try:
            for part in self.client.pull(model, stream=True):
                if part.digest and part.total:
                    if part.digest != digest:
                        if bar:
                            bar.close()
                        bar = tqdm(total=part.total, unit="B", unit_scale=True, desc=f"Downloading {model}")
                        digest = part.digest
                    bar.n = part.completed or 0
                    bar.refresh()
        finally:
            if bar:
                bar.close()


def server_up(client) -> bool:
    try:
        client.list()
        return True
    except Exception:  # not running, or not reachable
        return False


def wait_for(client, seconds: float = 20) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if server_up(client):
            return True
        time.sleep(0.5)
    return False


def windows_ollama() -> Path | None:
    path = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    return path if os.name == "nt" and path.is_file() else None


def ollama_installed() -> bool:
    mac_app = sys.platform == "darwin" and Path("/Applications/Ollama.app").exists()
    return bool(shutil.which("ollama") or windows_ollama() or mac_app)


def start_ollama() -> None:
    if sys.platform == "darwin" and Path("/Applications/Ollama.app").exists():
        subprocess.Popen(["open", "-a", "Ollama"])
        return
    executable = shutil.which("ollama") or windows_ollama()
    if not executable:
        return
    options: dict = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    else:
        options["start_new_session"] = True
    subprocess.Popen([str(executable), "serve"], **options)


def open_folder(path: Path) -> None:
    if sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=False)
    elif os.name == "nt":
        os.startfile(str(path))  # noqa: S606 - opens Explorer
    else:
        subprocess.run(["xdg-open", str(path)], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def clean_path(text: str) -> Path:
    """A dragged-in path: Windows wraps it in quotes, macOS escapes spaces with backslashes."""
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1]
    if os.name != "nt":
        text = re.sub(r"\\(.)", r"\1", text)
    return Path(text).expanduser()


def short(path: Path) -> str:
    home = str(Path.home())
    text = str(path)
    return "~" + text[len(home):] if text.startswith(home + os.sep) else text


def relative(path: Path) -> str:
    try:
        return str(path.relative_to(cap.ROOT))
    except ValueError:
        return str(path)


def label(table: dict, key: str) -> str:
    return table.get(key, (key, ""))[0]


def describe(settings: cap.Settings) -> str:
    return f"{label(cap.BASE_MODELS, settings.base_model).split(' (')[0]} · {settings.learns} · {settings.model}"


def not_empty(text: str):
    return bool(text.strip()) or "Type something, or press Ctrl+C to quit."


def main() -> int:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("The app asks questions, so it needs a terminal. "
              "For scripts and agents, use the command line: python3 describe_images.py --help")
        return 2
    try:
        App(UI()).run()
    except KeyboardInterrupt:
        print("\nStopped. Run start again to continue where you left off.")
        return 130
    except cap.CaptionError as error:
        print(f"\n{error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
