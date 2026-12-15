#!/usr/bin/env python3
"""lora-captioner in the terminal: answer a few questions, get captions.

Start it with start.bat (Windows), start.command (macOS) or ./start.sh (Linux, not tested yet), or run: python3 app.py
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import questionary
from questionary import Choice
from tqdm import tqdm

import agents
import captioner as cap
import online

OLLAMA_DOWNLOAD = "https://ollama.com/download"
OLLAMA_VISION_MODELS = "https://ollama.com/search?c=vision"
# Vision models tested with lora-captioner, offered first when downloading one.
TESTED_MODELS = {
    "qwen2.5vl:7b": "about 6 GB, fits most graphics cards",
    "qwen3.8:27b": "about 18 GB, more accurate, needs a big graphics card",
}
GUIDE_EXAMPLE = cap.GUIDES_DIR / "flux2.md"
GUIDE_HOWTO = cap.GUIDES_DIR / "README.md"
STYLE = questionary.Style([
    ("qmark", "fg:#e0a84b bold"), ("question", "bold"), ("pointer", "fg:#e0a84b bold"),
    ("highlighted", "fg:#e0a84b bold"), ("answer", "fg:#7fb4ff"), ("disabled", "fg:#6c717a italic"),
])
BACK = "__back__"
DOWNLOAD, FIND = "__download__", "__find__"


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

    def password(self, message):
        return questionary.password(message, style=STYLE).unsafe_ask()

    def say(self, text=""):
        print(text)


class App:
    def __init__(self, ui: UI, connect=cap.connect, session=agents.open_session):
        self.ui = ui
        self.connect = connect
        self.session = session  # opens an agent such as Claude Code; tests swap in a fake
        self.client = None
        self.writer = self.checker = None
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
        """The questions, one after another. Back goes to the previous one."""
        settings = cap.Settings(model="")  # no model yet, so the biggest installed one is suggested
        questions = [
            lambda: self.ask_folder(settings, can_go_back=bool(presets)),
            lambda: self.ask_base_model(settings),
            lambda: self.ask_learns(settings),
            lambda: self.ask_guide(settings),
            lambda: self.ask_writer(settings),
            lambda: self.ask_checker(settings),
            lambda: self.ask_trigger(settings),
        ]
        step = 0
        while True:
            if step < len(questions):
                step += -1 if questions[step]() == BACK else 1
                if step < 0:
                    return "back"
                continue
            self.finish_guide(settings)
            outcome = self.review_and_run(settings, None, presets)
            if outcome != "back":
                return outcome
            step = len(questions) - 1  # Back from the summary: the last question again

    def repeat(self, name: str, presets: dict[str, cap.Settings]) -> str:
        settings = presets[name]
        images = cap.list_images(settings.images_dir) if settings.images_dir.is_dir() else []
        if images:
            new = len(images) - cap.count_done(images, settings.output_dir)
            if not self.ui.confirm(f"Same folder?  {short(settings.images_dir)} · {len(images)} images, {new} new"):
                if self.ask_folder(settings, can_go_back=True) == BACK:
                    return "back"
        else:
            self.ui.say(f"  The saved folder {short(settings.images_dir)} isn't there any more, or has no images.")
            if self.ask_folder(settings, can_go_back=True) == BACK:
                return "back"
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
            choices += [Choice("Change something", "change"), back()]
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
        try:
            guide = cap.load_guide(settings.guide)
            if settings.writer not in agents.AGENTS:
                self.writer = self.open(settings.writer, settings.model, "write")
            if settings.checker != "none" and settings.checker not in agents.AGENTS:
                self.checker = self.open(settings.checker, settings.check_model, "check")
        except cap.CaptionError as error:
            self.ui.say(f"  {error}")
            return "stop"
        check = None
        if caption:
            result = self.write(settings, guide, overwrite=overwrite)
            if settings.checker != "none" and result.written:
                check = self.check(settings, guide, set(result.written))
                result.flagged = cap.flag_captions(settings.output_dir, cap.leave_out_terms(guide))
        else:
            result = cap.RunResult(flagged=cap.flag_captions(settings.output_dir, cap.leave_out_terms(guide)))
        return self.results(settings, name, result, check, guide)

    def write(self, settings: cap.Settings, guide: str, overwrite: bool = False, only: set[str] | None = None,
              extra: str = "") -> cap.RunResult:
        instruction = "\n".join(part for part in (settings.instructions(), extra) if part)
        if settings.writer in agents.AGENTS:
            return self.agent_write(settings, guide, instruction, overwrite, only)
        self.ui.say("")
        try:
            return cap.caption_folder(self.writer, settings.images_dir, settings.output_dir, guide=guide,
                                      instruction=instruction, trigger=settings.trigger, overwrite=overwrite,
                                      only=only)
        finally:
            cap.release(self.writer)  # don't keep the GPU busy after captioning

    def check(self, settings: cap.Settings, guide: str, only: set[str] | None) -> cap.CheckResult:
        if settings.checker in agents.AGENTS:
            return self.agent_check(settings, guide, only)
        self.ui.say("")
        return cap.check_folder(self.checker, settings.output_dir, guide=guide, instruction=settings.instructions(),
                                trigger=settings.trigger, only=only)

    def agent_write(self, settings, guide, instruction, overwrite, only) -> cap.RunResult:
        out = settings.output_dir
        todo, skipped = cap.prepare_folder(settings.images_dir, out, overwrite=overwrite, only=only)
        for image in todo:  # a clean slate, so every caption is written fresh
            (out / f"{image.stem}.txt").unlink(missing_ok=True)
        names = [image.name for image in todo]
        if names:
            job = agents.write_job(names, guide, instruction, settings.trigger)
            self.hand_over(settings.writer, settings.model, job, out, f"write {len(names)} captions")
        written = [name for name in names if (out / f"{Path(name).stem}.txt").exists()]
        missing = [(name, "no caption yet; run again to finish it") for name in names if name not in written]
        result = cap.RunResult(written=written, skipped=skipped, failed=missing)
        result.flagged = cap.flag_captions(out, cap.leave_out_terms(guide))
        return result

    def agent_check(self, settings, guide, only) -> cap.CheckResult:
        out = settings.output_dir
        names = sorted(only) if only else [i.name for i in cap.list_images(out) if (out / f"{i.stem}.txt").exists()]
        before = cap.read_captions(out, names)
        job = agents.check_job(names, guide, settings.instructions(), settings.trigger)
        self.hand_over(settings.checker, settings.check_model, job, out, f"check {len(names)} captions")
        after = cap.read_captions(out, names)
        prefix = cap.trigger_prefix(settings.trigger)

        def bare(text: str) -> str:
            return text[len(prefix):] if prefix and text.startswith(prefix) else text

        changed = {file: (bare(text), bare(after.get(file, ""))) for file, text in before.items()
                   if after.get(file) != text}
        return cap.CheckResult(checked=len(names), changed=changed)

    def hand_over(self, kind: str, model: str, job: str, folder: Path, task: str) -> None:
        """Open the agent with the job, and wait until the user is back."""
        agent = agents.AGENTS[kind]
        self.ui.say(f"\n  Opening {agent.name} to {task}, with {agent.account}.")
        self.ui.say(f"  It works in {short(folder)} and writes the caption files there without asking each time.")
        if agent.trust:
            self.ui.say(f"  The first time, it asks whether you trust the folder: {agent.trust}.")
        self.ui.say("  When it says it's done, type /exit to come back.\n")
        try:
            self.session(kind, job, folder, model)
        except cap.CaptionError as error:
            self.ui.say(f"  {error}")

    def results(self, settings, name, result, check, guide) -> str:
        checker = doer(settings.checker, settings.check_model)
        while True:
            total = len(list(settings.output_dir.glob("*.txt")))
            self.ui.say(f"\n  Done: {total} captions in {short(settings.output_dir)}")
            for image, error in result.failed + (check.failed if check else []):
                self.ui.say(f"    {image}: {error}")
            if check:
                self.ui.say(f"  {checker} checked {check.checked} caption(s) and fixed {len(check.changed)}.")
            if result.flagged:
                self.ui.say(f"  {len(result.flagged)} caption(s) use words the guide says to leave out:")
                for caption_file, words in list(result.flagged.items())[:10]:
                    self.ui.say(f"    {caption_file}: {', '.join(words)}")
            choices = [Choice("Open the folder", "open")]
            if check and check.changed:
                choices.append(Choice(f"Show what the check changed ({len(check.changed)})", "changes"))
            if result.flagged:
                choices.append(Choice(f"Redo the {len(result.flagged)} flagged caption(s)", "redo"))
            if settings.checker != "none" and (check is None or check.checked < total):
                cost = "pay per use" if settings.checker == "claude" else f"uses {agents.AGENTS[settings.checker].account}"
                choices.append(Choice(f"Check all {total} captions with {checker}   {cost}", "check-all"))
            if settings.base_model == "flux2":
                choices.append(Choice("Make an AI-Toolkit config for this dataset", "ai-toolkit"))
            choices.append(Choice("Done", "done"))
            action = self.ui.select("What next?", choices)
            if action == "done":
                return "done"
            if action == "open":
                open_folder(settings.output_dir)
            elif action == "changes":
                for caption_file, (before, after) in check.changed.items():
                    self.ui.say(f"\n  {caption_file}\n    before: {before}\n    after:  {after}")
            elif action == "check-all":
                if settings.checker not in agents.AGENTS and self.checker is None:
                    try:
                        self.checker = self.open(settings.checker, settings.check_model, "check")
                    except cap.CaptionError as error:
                        self.ui.say(f"  {error}")
                        continue
                check = self.check(settings, guide, None)
                result.flagged = cap.flag_captions(settings.output_dir, cap.leave_out_terms(guide))
            elif action == "redo":
                words = sorted({word for found in result.flagged.values() for word in found})
                only = {image.name for image in cap.list_images(settings.images_dir)
                        if f"{image.stem}.txt" in result.flagged}
                result = self.write(settings, guide, overwrite=True, only=only,
                                    extra=f"Never use these words: {', '.join(words)}.")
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
        name = self.ui.select("Which saved settings?", [*choices, back()])
        if name == BACK:
            return None
        action = self.ui.select(f'"{name}"', [Choice("Caption with these settings", "use"), Choice("Rename", "rename"),
                                             Choice("Delete", "delete"), back()])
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
        checked = who(settings.checker, settings.check_model) if settings.checker != "none" \
            else "nobody (words the guide leaves out are flagged)"
        lines += [f"    Written by   {who(settings.writer, settings.model)}",
                  f"    Checked by   {checked}",
                  f"    Saved to     {short(settings.output_dir)}"]
        if done:
            lines.append(f"    ({done} already have captions)")
        self.ui.say("\n".join(lines) + "\n")

    def change_something(self, settings: cap.Settings) -> None:
        questions = {
            "folder": ("Folder", lambda: self.ask_folder(settings, can_go_back=True)),
            "base": ("Model you're training on", lambda: self.ask_base_model(settings)),
            "learns": ("What the LoRA learns", lambda: self.ask_learns(settings)),
            "guide": ("Caption guide", lambda: self.ask_guide(settings)),
            "writer": ("Who writes the captions", lambda: self.ask_writer(settings)),
            "checker": ("Who checks the captions", lambda: self.ask_checker(settings)),
            "trigger": ("Trigger word", lambda: self.ask_trigger(settings)),
        }
        choices = [Choice(title, key) for key, (title, _) in questions.items()]
        choice = self.ui.select("What do you want to change?", [*choices, back()])
        if choice == BACK:
            return
        answer = questions[choice][1]()
        if choice == "guide" and answer != BACK:
            self.finish_guide(settings)

    # --- Questions -------------------------------------------------------------

    # Each question changes the settings and returns None, or returns BACK and changes nothing.

    def ask_folder(self, settings: cap.Settings, can_go_back: bool = False):
        def validate(text: str):
            if not text.strip():
                return can_go_back or "Drag a folder here, or type its path."
            folder = clean_path(text)
            if not folder.is_dir():
                return "That folder doesn't exist."
            if not cap.list_images(folder):
                return "There are no images in that folder (PNG, JPG, WEBP or BMP)."
            return True

        hint = " (Enter alone goes back)" if can_go_back else ""
        text = self.ui.path(f"Drag your image folder here and press Enter{hint}:", validate=validate)
        if not text.strip():
            return BACK
        folder = clean_path(text).resolve()
        self.ui.say(f"  {len(cap.list_images(folder))} images found.")
        settings.folder = str(folder)

    def ask_base_model(self, settings: cap.Settings):
        choices = [Choice(name, key) for key, (name, _) in cap.BASE_MODELS.items()]
        answer = self.ui.select("Which model are you training on?", [*choices, back()],
                                default=settings.base_model if settings.base_model in cap.BASE_MODELS else None)
        if answer == BACK:
            return BACK
        if settings.guide == cap.BASE_MODELS.get(settings.base_model, ("", ""))[1]:
            settings.guide = cap.BASE_MODELS[answer][1]  # follow the new model's guide, unless one was picked
        settings.base_model = answer

    def ask_learns(self, settings: cap.Settings):
        choices = [Choice(name, key) for key, (name, _) in cap.LORA_TYPES.items()]
        answer = self.ui.select("What should the LoRA learn?", [*choices, back()],
                                default=settings.learns if settings.learns in cap.LORA_TYPES else None)
        if answer == BACK:
            return BACK
        settings.learns = answer

    def ask_guide(self, settings: cap.Settings):
        builtin = cap.BASE_MODELS[settings.base_model][1]
        self.ui.say(f"  A guide tells the model how to write captions. Here's one: {GUIDE_EXAMPLE}")
        self.ui.say(f"  How to write your own: {GUIDE_HOWTO}")
        choices = [Choice(f"No, use the built-in guide: {cap.guide_title(cap.load_guide(builtin))}", "builtin")]
        for path in cap.my_guides():
            choices.append(Choice(f"Use my guide: {cap.guide_title(path.read_text(encoding='utf-8'))}",
                                  f"mine:{relative(path)}"))
        choices += [Choice("Yes, I have a guideline file", "file"), Choice("I'll type what I want", "type"), back()]
        model_name = label(cap.BASE_MODELS, settings.base_model).split(" (")[0]

        def is_file(text: str):
            return not text.strip() or clean_path(text).is_file() or "That file doesn't exist."

        while True:
            choice = self.ui.select(f"Do you have a captioning guideline for {model_name}?", choices)
            if choice == BACK:
                return BACK
            guide, instruction, guideline = builtin, "", None
            if choice.startswith("mine:"):
                guide = choice.removeprefix("mine:")
            elif choice == "type":
                instruction = self.ui.text("What should the captions do? One line (Enter alone goes back):").strip()
                if not instruction:
                    continue
            elif choice == "file":
                text = self.ui.path("Drag the guideline file here and press Enter (Enter alone goes back):",
                                    validate=is_file, only_directories=False)
                if not text.strip():
                    continue
                guideline = clean_path(text)
            settings.guide, settings.instruction, self.pending_guideline = guide, instruction, guideline
            return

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
        guide = None
        try:
            converter = self.converter(settings)
            if converter:
                self.ui.say(f"  Turning {path.name} into a guide with {converter.label}...")
                try:
                    guide = cap.convert_guideline(converter, raw)
                finally:
                    cap.release(converter)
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

    def converter(self, settings: cap.Settings):
        """Who turns a guideline into a guide: the Claude API or the biggest local model.

        An agent such as Claude Code follows a guideline as it is, so it needs no conversion.
        """
        if settings.writer in agents.AGENTS:
            return None
        if settings.writer == "claude":
            return cap.open_model("claude", settings.model)
        models = cap.vision_models(self.client) if self.ensure_ollama() else []
        return cap.open_model("local", models[0][0], ollama_client=self.client) if models else None

    def ask_writer(self, settings: cap.Settings):
        """Who writes. Back from a follow-up question, or a writer that can't be used, asks this again."""
        while True:
            choices = [
                Choice("A model on this computer (Ollama)   free, and the images stay here", "local"),
                *agent_choices("write them"),
                Choice("Claude API, pay per use   runs on its own", "claude"),
                Choice("Codex", "later", disabled="coming soon"),
                back(),
            ]
            kind = self.ui.select("Who should write the captions?", choices,
                                  default=settings.writer if settings.writer in offered(choices) else None)
            if kind == BACK:
                return BACK
            if kind == "local":
                if self.ask_local_model(settings) != BACK:
                    settings.writer = "local"
                    return
            elif kind in agents.AGENTS:
                model = self.ask_agent_model(kind, settings.model if settings.writer == kind else "")
                if model != BACK:
                    settings.writer, settings.model = kind, model
                    if settings.checker == kind:  # it already looks at every image while writing
                        settings.checker, settings.check_model = "none", ""
                    return
            else:
                model = self.ask_claude_model("write", settings.model if settings.writer == "claude" else "")
                if model != BACK and self.ensure_claude(model):
                    settings.writer, settings.model = "claude", model
                    return

    def ask_checker(self, settings: cap.Settings):
        """Whether another model checks the captions against the images, and if so, who."""
        while True:
            wanted = self.ui.select("Should another model check the captions against the images?", [
                Choice("No   words the guide leaves out are still flagged, for free", "no"),
                Choice("Yes", "yes"),
                back(),
            ], default="no" if settings.checker == "none" else "yes")
            if wanted == BACK:
                return BACK
            if wanted == "no":
                settings.checker, settings.check_model = "none", ""
                return
            if self.ask_who_checks(settings) != BACK:
                return

    def ask_who_checks(self, settings: cap.Settings):
        while True:
            choices = [
                *agent_choices("look at every image", leave_out=settings.writer),  # the writer already did
                Choice("Claude API, pay per use   runs on its own", "claude"),
                Choice("Codex", "later", disabled="coming soon"),
                back(),
            ]
            kind = self.ui.select("Who should check the captions?", choices,
                                  default=settings.checker if settings.checker in offered(choices) else None)
            if kind == BACK:
                return BACK
            if kind in agents.AGENTS:
                model = self.ask_agent_model(kind, settings.check_model if settings.checker == kind else "")
                if model != BACK:
                    settings.checker, settings.check_model = kind, model
                    return
            else:
                model = self.ask_claude_model("check", settings.check_model if settings.checker == "claude" else "")
                if model != BACK and self.ensure_claude(model):
                    settings.checker, settings.check_model = "claude", model
                    return

    def ask_agent_model(self, kind: str, current: str) -> str:
        agent = agents.AGENTS[kind]
        choices = [Choice(f"{name}   {note}" if note else name, model) for model, (name, note) in agent.models.items()]
        return self.ui.select(f"Which model should {agent.name} use?", [*choices, back()],
                              default=current if current in agent.models else agent.default_model)

    def ask_claude_model(self, job: str, current: str) -> str:
        notes = {"claude-opus-5-5": "most accurate", "claude-haiku-5-5": "fastest, costs the least"}
        choices = [Choice(f"{name}   {notes[model]}" if model in notes else name, model)
                   for model, name in online.CLAUDE_MODELS.items()]
        task = "write" if job == "write" else "check"
        return self.ui.select(f"Which Claude model should {task} the captions?", [*choices, back()],
                              default=current if current in online.CLAUDE_MODELS else online.DEFAULT_CLAUDE)

    def ensure_claude(self, model: str) -> bool:
        """Check the Claude API sign-in, and offer to paste a key when there is none."""
        while True:
            try:
                online.ClaudeModel(model).check_access()
                return True
            except cap.CaptionError as error:
                self.ui.say(f"  {error}")
            choice = self.ui.select("What now?", [Choice("Paste an API key", "key"),
                                                  Choice("Choose something else", BACK)])
            if choice == BACK:
                return False
            key = (self.ui.password("API key (starts with sk-ant-):") or "").strip()
            if not key:
                continue
            online.use_key(key)
            try:
                online.ClaudeModel(model).check_access()
            except cap.CaptionError as error:
                self.ui.say(f"  {error}")
                online.use_key(None)
                continue
            if self.ui.confirm("Remember this key on this computer, so you don't have to paste it again?"):
                self.ui.say(f"  Saved in {short(online.save_key(key))}, readable only by you.")
            return True

    def ask_local_model(self, settings: cap.Settings):
        """The Ollama model that writes: one it has, or a new download. BACK to pick another writer."""
        if not self.ensure_ollama():
            return BACK
        while True:
            models = cap.vision_models(self.client)
            if not models:
                self.ui.say("  There's no model on this computer that can read images yet.")
                answer = self.download_model()
            else:
                names = [name for name, _ in models]
                self.ui.say("  Bigger models write more accurate captions; smaller ones are faster.")
                choices = [Choice(f"{name}   {size / 1e9:.0f} GB", name) for name, size in models]
                choices += [Choice("Download another model", DOWNLOAD), back()]
                default = settings.model if settings.model in names else names[0]
                answer = self.ui.select("Which model should write the captions?", choices, default=default)
                if answer == DOWNLOAD:
                    answer = self.download_model()
                    if answer == BACK:
                        continue  # back to the models on this computer
            if answer == BACK:
                return BACK
            settings.model = answer
            return

    def download_model(self) -> str:
        """Download a model that can read images, from the tested ones or any on ollama.com. Its name, or BACK."""
        while True:
            have = {name for name, _ in cap.vision_models(self.client)}
            choices = [Choice(f"{name}   {note}", name) for name, note in TESTED_MODELS.items() if name not in have]
            choices += [Choice("Find one on ollama.com   opens Ollama's list of vision models in your browser", FIND),
                        back()]
            choice = self.ui.select("Which model do you want to download?", choices)
            if choice == BACK:
                return BACK
            name = choice
            if choice == FIND:
                open_page(OLLAMA_VISION_MODELS)
                self.ui.say(f"  Ollama's vision models: {OLLAMA_VISION_MODELS}")
                typed = self.ui.text("Type the name of the one you want, for example qwen3.8:27b "
                                     "(Enter alone goes back):").strip()
                if not typed:
                    continue
                name = typed.split()[-1]  # "ollama run qwen3.8:27b", copied from the page, works too
            try:
                self.download(name)
            except Exception as error:  # a name Ollama doesn't know, no connection, ...
                self.ui.say(f"  Couldn't download {name}: {error}")
                continue
            name = name if ":" in name else f"{name}:latest"
            if name in {have for have, _ in cap.vision_models(self.client)}:
                self.ui.say(f"  Downloaded {name}.")
                return name
            self.ui.say(f"  {name} can't read images, so it can't write captions. Choose one with the vision tag. "
                        f"(To delete it: ollama rm {name})")

    def ask_trigger(self, settings: cap.Settings):
        choices = [Choice("[trigger] placeholder, AI-Toolkit fills it in (recommended)", cap.DEFAULT_TRIGGER),
                   Choice("My own trigger word", "own"), Choice("No trigger word", ""), back()]
        current = settings.trigger if settings.trigger in (cap.DEFAULT_TRIGGER, "") else "own"
        choice = self.ui.select("How should each caption start?", choices, default=current)
        if choice == BACK:
            return BACK
        if choice != "own":
            settings.trigger = choice
            return
        suggestion = settings.trigger if current == "own" else cap.suggest_trigger(settings.images_dir.name)
        settings.trigger = self.ui.text("Trigger word:", default=suggestion, validate=not_empty).strip()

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

    def open(self, kind: str, name: str, job: str):
        """The model that writes or checks, ready to use."""
        if kind == "local":
            if not self.ensure_ollama():
                raise cap.CaptionError("Ollama isn't running, so the model on this computer can't be used.")
            return cap.open_model("local", name, job, ollama_client=self.client)
        return cap.open_model(kind, name, job)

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


def open_page(url: str) -> None:
    webbrowser.open(url)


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
    return (f"{label(cap.BASE_MODELS, settings.base_model).split(' (')[0]} · {settings.learns} · "
            f"{doer(settings.writer, settings.model)}")


def doer(kind: str, model: str) -> str:
    """A short name for who writes or checks."""
    if kind in agents.AGENTS:
        name = agents.AGENTS[kind].name
        return f"{name} ({agents.model_name(kind, model)})" if model else name
    if kind == "claude":
        return online.model_name(model)
    return model


def agent_choices(what: str, leave_out: str = "") -> list[Choice]:
    """A choice for each agent, except the one that already wrote; one that isn't installed says so."""
    choices = []
    for kind, agent in agents.AGENTS.items():
        if kind == leave_out:
            continue
        if agents.installed(kind):
            choices.append(Choice(f"{agent.name}, with {agent.account}   opens here to {what}", kind))
        else:
            choices.append(Choice(f"{agent.name}, with {agent.account}", kind, disabled=f"install {agent.name} first"))
    return choices


def offered(choices: list[Choice]) -> list[str]:
    return [choice.value for choice in choices if not choice.disabled]


def back() -> Choice:
    return Choice("Back", BACK)


def who(kind: str, model: str) -> str:
    if kind in agents.AGENTS:
        return f"{doer(kind, model)}, with {agents.AGENTS[kind].account}"
    if kind == "claude":
        return f"{online.model_name(model)}, Claude API"
    return f"{model} on this computer"


def not_empty(text: str):
    return bool(text.strip()) or "Type something, or press Ctrl+C to quit."


def main() -> int:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("The app asks questions, so it needs a terminal. "
              "For scripts and agents, use the command line: python3 describe_images.py --help")
        return 2
    online.load_saved_key()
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
