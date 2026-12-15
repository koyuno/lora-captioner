"""The terminal app, driven by scripted answers. DEFAULT means pressing Enter."""

import os

import pytest
import yaml

import app as app_module
import agents
import captioner as cap
import online
from app import BACK, App, clean_path
from conftest import DEFAULT, GOOD, FakeClient, FakeSession, ScriptedUI

HAIKU = "claude-haiku-5-5"


def start(client, *answers, session=None):
    ui = ScriptedUI(*answers)
    App(ui, connect=lambda: client, session=session or FakeSession()).run()
    ui.done()
    return ui


def first_run(images, *, base=DEFAULT, learns=DEFAULT, guide="builtin", writer=("local", DEFAULT),
              checker=(DEFAULT,), trigger=DEFAULT, end=("done",)):
    """Answers for a first run: folder, the questions, Start, save, then the results menu."""
    return [str(images), base, learns, guide, *writer, *checker, trigger, "start", DEFAULT, *end]


@pytest.fixture(autouse=True)
def no_side_effects(monkeypatch):
    opened = []
    monkeypatch.setattr(app_module, "open_folder", opened.append)
    monkeypatch.setattr(agents, "installed", lambda kind: True)
    return opened


def caption_missing(job, folder, text=f"[trigger], {GOOD}"):
    """What an agent does when asked to write: a caption for every image that has none."""
    for image in cap.list_images(folder):
        if not (folder / f"{image.stem}.txt").exists():
            (folder / f"{image.stem}.txt").write_text(text)


def test_first_run_with_defaults(images):
    client = FakeClient()
    ui = start(client, *first_run(images))
    out = images.parent / "odysseus_captioned"
    assert (out / "a.txt").read_text() == f"[trigger], {GOOD}"
    assert len(client.captions) == 3
    assert client.captions[0].model == "qwen3.8:27b" and client.captions[0].think is False  # biggest model suggested
    last, presets = cap.load_presets()
    assert last == "odysseus" and presets["odysseus"].folder == str(images.resolve())
    assert (presets["odysseus"].writer, presets["odysseus"].model, presets["odysseus"].checker) == \
        ("local", "qwen3.8:27b", "none")
    assert "3 images found" in ui.said and "Ready to caption 3 images" in ui.said
    assert "Checked by   nobody" in ui.said
    assert "guides/flux2.md" in ui.said and "guides/README.md" in ui.said  # the guide question shows an example
    assert "Codex" in ui.offered["Who should write the captions?"]  # shown, but not yet available


def test_repeat_run_is_one_key_press_and_only_captions_new_images(images):
    client = FakeClient()
    start(client, *first_run(images))
    ui = start(client, "again", DEFAULT, "results", "done")  # nothing new: just show the results
    assert len(client.captions) == 3 and "3 images, 0 new" in str(ui.transcript)
    (images / "d.png").write_bytes(b"new")
    start(client, "again", DEFAULT, "start", "done")
    assert len(client.captions) == 4 and (images.parent / "odysseus_captioned" / "d.txt").exists()


def test_flagged_captions_can_be_redone(images):
    client = FakeClient(caption=lambda n, m: "A painterly tower." if n == 1 else GOOD)
    ui = start(client, *first_run(images, end=("redo", "done")))
    assert "a.txt: painterly" in ui.said
    redo = client.captions[-1]
    assert "Never use these words: painterly." in redo.messages[0]["content"]
    assert (images.parent / "odysseus_captioned" / "a.txt").read_text() == f"[trigger], {GOOD}"


def test_character_lora_with_typed_instruction(images):
    client = FakeClient()
    start(client, str(images), DEFAULT, "character", "type", "Mention the time of day.", "local", DEFAULT,
          DEFAULT, DEFAULT, "start", DEFAULT, "done")
    system = client.captions[0].messages[0]["content"]
    assert "Don't describe the character's face" in system and "Mention the time of day." in system


def test_guideline_file_is_turned_into_a_guide(images, tmp_path):
    raw = tmp_path / "lumen.txt"
    raw.write_text("Cookie settings | Sign in\nStart every caption with the subject. Never say anime.")
    guide = "# Lumen captions\n\nPlain.\n\n## Write\n\n- Subject first.\n\n## Leave out\n\n- Style: anime\n\n## Examples\n\nA dog."
    client = FakeClient(converted=guide)
    ui = start(client, str(images), DEFAULT, DEFAULT, "file", str(raw), "local", DEFAULT, DEFAULT, DEFAULT,
               True, "start", DEFAULT, "done")  # True: use the converted guide, asked after the questions
    converter = client.calls[0]
    assert converter.model == "qwen3.8:27b" and "Start every caption with the subject" in converter.messages[1]["content"]
    saved = cap.MY_GUIDES_DIR / "lumen.md"
    assert saved.read_text().startswith("# Lumen captions") and "# Lumen captions" in client.captions[0].messages[0]["content"]
    assert cap.load_presets()[1]["odysseus"].guide == str(saved)
    assert "Turning lumen.txt into a guide with qwen3.8:27b" in ui.said


def test_claude_turns_the_guideline_into_a_guide_when_it_writes(images, tmp_path, claude):
    raw = tmp_path / "lumen.txt"
    raw.write_text("Start every caption with the subject.")
    claude.converted = "# Lumen\n\nPlain.\n\n## Write\n\n- Subject first.\n\n## Examples\n\nA dog."
    ui = start(FakeClient(), str(images), DEFAULT, DEFAULT, "file", str(raw), "claude", HAIKU, DEFAULT, DEFAULT,
               True, "start", DEFAULT, "done")
    assert "Turning lumen.txt into a guide with Claude Haiku 5.5" in ui.said
    assert (cap.MY_GUIDES_DIR / "lumen.md").read_text().startswith("# Lumen")


def test_guideline_that_cant_be_converted_is_used_as_it_is(images, tmp_path):
    raw = tmp_path / "notes.txt"
    raw.write_text("Write short captions.")
    client = FakeClient(converted="Sure! Here are some tips.")
    ui = start(client, str(images), DEFAULT, DEFAULT, "file", str(raw), "local", DEFAULT, DEFAULT, DEFAULT,
               "start", DEFAULT, "done")
    assert (cap.MY_GUIDES_DIR / "notes.md").read_text() == "Write short captions."
    assert "Using notes.txt as it is" in ui.said


def test_a_ready_made_guide_file_is_not_converted(images, tmp_path):
    ready = tmp_path / "ready.md"
    ready.write_text("# Ready\n\n## Write\n\n- x\n\n## Examples\n\ny")
    client = FakeClient()
    start(client, str(images), DEFAULT, DEFAULT, "file", str(ready), "local", DEFAULT, DEFAULT, DEFAULT,
          "start", DEFAULT, "done")
    assert len(client.calls) == len(client.captions) == 3  # no conversion call
    ui = start(client, "new", str(images), DEFAULT, DEFAULT, "builtin",
               BACK, BACK, BACK, BACK, "", "quit")  # back through every question, then Enter alone: home
    assert "Use my guide: Ready" in ui.offered["Do you have a captioning guideline for FLUX.2?"]  # offered next time
    assert len(client.captions) == 3  # nothing more ran


def test_no_model_yet_offers_a_download(images):
    client = FakeClient(models={"qwen:latest": (2, ["completion"])})
    ui = start(client, *first_run(images, writer=("local", True)))
    assert client.pulled == [cap.DEFAULT_MODEL] and client.captions[0].model == cap.DEFAULT_MODEL
    assert f"Captions will be written by {cap.DEFAULT_MODEL}" in ui.said


def test_declining_the_download_lets_you_pick_another_writer(images):
    client = FakeClient(models={})
    start(client, *first_run(images, writer=("local", False, "claude-code", DEFAULT)),
          session=FakeSession(caption_missing))
    assert not client.pulled and not client.captions
    assert cap.load_presets()[1]["odysseus"].writer == "claude-code"


def test_ollama_missing_shows_where_to_get_it(images, monkeypatch):
    monkeypatch.setattr(app_module, "ollama_installed", lambda: False)
    ui = start(FakeClient(up=False), *first_run(images, writer=("local", False, "claude-code", DEFAULT)),
               session=FakeSession(caption_missing))
    assert "https://ollama.com/download" in ui.said and "Done: 3 captions" in ui.said


def test_ollama_installed_but_not_running_is_started(images, monkeypatch):
    client = FakeClient(up=False)
    monkeypatch.setattr(app_module, "ollama_installed", lambda: True)
    monkeypatch.setattr(app_module, "start_ollama", lambda: setattr(client, "up", True))
    monkeypatch.setattr(app_module, "wait_for", lambda c, seconds=20: app_module.server_up(c))
    ui = start(client, *first_run(images))
    assert "Starting Ollama" in ui.said and len(client.captions) == 3


def test_claude_writes_and_claude_checks(images, claude):
    def reply(model, text, image):
        if "Caption to check" in text:
            return f"{GOOD} A crow sits on the tower." if "fix me" in text else "OK"
        return "Wide Shot of a tower, fix me." if image == "a.png" else GOOD
    claude.reply = reply
    client = FakeClient()
    ui = start(client, *first_run(images, writer=("claude", HAIKU), checker=("yes", "claude", HAIKU),
                                  end=("changes", "done")))
    assert not client.captions  # Ollama wasn't used
    writes, checks = claude.calls_by(HAIKU, "low"), claude.calls_by(HAIKU, "medium")
    assert len(writes) == 3 and len(checks) == 3
    assert "Claude Haiku 5.5 checked 3 caption(s) and fixed 1." in ui.said
    assert "before: Wide Shot of a tower, fix me." in ui.said
    assert "Written by   Claude Haiku 5.5, Claude API (under $0.01)" in ui.said
    saved = cap.load_presets()[1]["odysseus"]
    assert (saved.writer, saved.model, saved.checker, saved.check_model) == ("claude", HAIKU, "claude", HAIKU)
    assert sum(1 for f in (images.parent / "odysseus_captioned").glob("*.txt")
               if "crow" in f.read_text()) == 1


def test_pasting_a_key_when_not_signed_in(images, claude):
    claude.valid_key = "sk-ant-good"
    ui = start(FakeClient(), str(images), DEFAULT, DEFAULT, "builtin", "claude", DEFAULT,
               "key", "sk-ant-wrong",   # rejected
               "key", "sk-ant-good",    # accepted
               True,                    # remember it
               DEFAULT, DEFAULT, "start", DEFAULT, "done")
    assert "ant auth login" in ui.said and online.api_key() == "sk-ant-good"
    assert "ANTHROPIC_API_KEY" not in os.environ  # Claude Code, opened later, mustn't bill this key
    assert online.KEY_FILE.read_text() == "sk-ant-good"
    assert claude.calls_by(online.DEFAULT_CLAUDE)  # Opus 5.5 is the default Claude model


def test_without_claude_access_a_local_model_can_be_picked_instead(images, claude):
    claude.valid_key = "sk-ant-good"
    client = FakeClient()
    start(client, str(images), DEFAULT, DEFAULT, "builtin", "claude", DEFAULT, BACK,  # choose something else
          "local", DEFAULT, DEFAULT, DEFAULT, "start", DEFAULT, "done")
    assert len(client.captions) == 3 and not claude.calls_by(online.DEFAULT_CLAUDE)


def test_checking_captions_that_already_exist(images, claude):
    client = FakeClient()
    start(client, *first_run(images))
    claude.reply = "OK"
    ui = start(client, "again", DEFAULT, "change", "checker", "yes", "claude", HAIKU, "results", "check-all", "done")
    assert len(claude.calls_by(HAIKU, "medium")) == 3
    assert "Claude Haiku 5.5 checked 3 caption(s) and fixed 0." in ui.said
    assert any("Check all 3 captions with Claude Haiku 5.5" in str(t) for t in ui.offered["What next?"])


def test_claude_code_writes_with_your_plan(images):
    session = FakeSession(caption_missing)
    ui = start(FakeClient(), *first_run(images, writer=("claude-code", "haiku"), checker=("yes", BACK, "no")),
               session=session)  # had a look at who could check, then went back and said no
    call = session.calls[0]
    assert (call.kind, call.folder, call.model) == ("claude-code", images.parent / "odysseus_captioned", "haiku")
    assert call.job.startswith("# Caption 3 images") and "these images in this folder: a.png, b.jpg, c.webp" in call.job
    assert 'starting with "[trigger], "' in call.job and "# FLUX.2 style captions" in call.job  # the guide is in the job
    assert "Opening Claude Code to write 3 captions, with your Claude plan." in ui.said
    assert 'press the down arrow to pick "Yes, I trust this folder"' in ui.said and "type /exit to come back" in ui.said
    assert "Done: 3 captions" in ui.said and "Written by   Claude Code (Claude Haiku), with your Claude plan" in ui.said
    saved = cap.load_presets()[1]["odysseus"]
    assert (saved.writer, saved.model) == ("claude-code", "haiku")
    # Claude Code isn't offered as the checker too: it already looked at every image. The other agents are.
    checkers = ui.offered["Who should check the captions?"]
    assert not any("Claude Code" in str(title) for title in checkers)
    assert any("Antigravity CLI" in str(title) for title in checkers)
    assert cap.load_presets()[1]["odysseus"].checker == "none"


def test_antigravity_writes_with_the_model_you_pick(images):
    session = FakeSession(caption_missing)
    ui = start(FakeClient(), *first_run(images, writer=("antigravity", DEFAULT)), session=session)
    call = session.calls[0]
    assert (call.kind, call.model) == ("antigravity", "gemini-4-hydrogen-medium")  # the default: on every plan
    assert call.job.startswith("# Caption 3 images")
    assert "Opening Antigravity CLI to write 3 captions, with your Google account." in ui.said
    assert 'press Enter for "Yes, I trust this folder"' in ui.said
    assert "Written by   Antigravity CLI (Gemini 4 Hydrogen), with your Google account" in ui.said
    models = ui.offered["Which model should Antigravity CLI use?"]
    assert "Gemini 4 Neon   most accurate, paid Google AI plans" in models
    saved = cap.load_presets()[1]["odysseus"]
    assert (saved.writer, saved.model) == ("antigravity", "gemini-4-hydrogen-medium")


def test_unfinished_agent_work_is_reported_and_continued_later(images):
    def caption_one(job, folder):
        (folder / "a.txt").write_text(f"[trigger], {GOOD}")
    session = FakeSession(caption_one)
    ui = start(FakeClient(), *first_run(images, writer=("claude-code", DEFAULT)), session=session)
    assert "b.jpg: no caption yet; run again to finish it" in ui.said
    session.act = caption_missing
    start(FakeClient(), "again", DEFAULT, "start", "done", session=session)
    second = session.calls[1].job
    assert second.startswith("# Caption 2 images") and "a.png" not in second


def test_an_agent_that_doesnt_open_is_reported(images):
    def fail(job, folder):
        raise cap.CaptionError("Antigravity CLI didn't open: no such file")
    ui = start(FakeClient(), *first_run(images, writer=("antigravity", DEFAULT)), session=FakeSession(fail))
    assert "Antigravity CLI didn't open: no such file" in ui.said
    assert "a.png: no caption yet; run again to finish it" in ui.said


def test_claude_code_checks_captions_from_a_local_model(images):
    def fix_b(job, folder):
        (folder / "b.txt").write_text("[trigger], A tower with a crow on top.")
    session = FakeSession(fix_b)
    client = FakeClient()
    ui = start(client, *first_run(images, checker=("yes", "claude-code", DEFAULT), end=("changes", "done")),
               session=session)
    call = session.calls[0]
    assert len(client.captions) == 3 and call.model == "opus"  # the local model wrote, Claude Code (Opus) checked
    assert call.job.startswith("# Check 3 captions") and 'keep "[trigger], " at the start' in call.job
    assert "Claude Code (Claude Opus) checked 3 caption(s) and fixed 1." in ui.said
    assert "after:  A tower with a crow on top." in ui.said


def test_antigravity_checks_what_claude_code_wrote(images):
    def act(job, folder):
        if job.startswith("# Caption"):
            caption_missing(job, folder)
        else:
            (folder / "c.txt").write_text("[trigger], A tower at night.")
    session = FakeSession(act)
    neon = "gemini-4-neon-medium"
    ui = start(FakeClient(), *first_run(images, writer=("claude-code", "haiku"), checker=("yes", "antigravity", neon)),
               session=session)
    assert [(call.kind, call.model) for call in session.calls] == [("claude-code", "haiku"), ("antigravity", neon)]
    assert "Opening Antigravity CLI to check 3 captions, with your Google account." in ui.said
    assert "Antigravity CLI (Gemini 4 Neon) checked 3 caption(s) and fixed 1." in ui.said
    assert "Checked by   Antigravity CLI (Gemini 4 Neon), with your Google account" in ui.said


def test_flagged_captions_are_redone_by_the_agent(images):
    def write(job, folder):
        caption_missing(job, folder, "[trigger], A painterly tower." if len(session.calls) == 1 else f"[trigger], {GOOD}")
    session = FakeSession(write)
    start(FakeClient(), *first_run(images, writer=("claude-code", DEFAULT), end=("redo", "done")), session=session)
    redo = session.calls[1].job
    assert "Never use these words: painterly." in redo and redo.startswith("# Caption 3 images")
    assert (images.parent / "odysseus_captioned" / "a.txt").read_text() == f"[trigger], {GOOD}"


def test_only_installed_agents_are_offered(images, monkeypatch):
    monkeypatch.setattr(agents, "installed", lambda kind: kind == "antigravity")
    with pytest.raises(AssertionError, match=r"'claude-code' isn't offered .*\['local', 'antigravity', 'claude', '__back__'\]"):
        start(FakeClient(), str(images), DEFAULT, DEFAULT, "builtin", "claude-code")
    monkeypatch.setattr(agents, "installed", lambda kind: False)
    ui = start(FakeClient(), *first_run(images))
    writers = ui.offered["Who should write the captions?"]
    assert "An AI agent with your plan (Claude Code, Antigravity CLI)" in writers  # disabled: none installed
    assert not any("with your Claude plan" in str(title) for title in writers)


def test_change_something_before_starting(images):
    client = FakeClient()
    start(client, str(images), DEFAULT, DEFAULT, "builtin", "local", DEFAULT, DEFAULT, DEFAULT,
          "change", "trigger", "own", DEFAULT,  # the suggested trigger word
          "change", "writer", "local", "qwen2.5vl:7b",
          "start", DEFAULT, "done")
    assert (images.parent / "odysseus_captioned" / "a.txt").read_text().startswith("0dy55eus, ")
    assert client.captions[0].model == "qwen2.5vl:7b"


def test_back_goes_to_the_previous_question(images, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "x.png").write_bytes(b"fake image")
    client = FakeClient()
    ui = start(client, str(other), "anime", BACK, BACK,      # back from "What should the LoRA learn?" to the folder
               str(images), "flux2", DEFAULT,
               "type", "",                                # Enter alone: back to the guide question
               "builtin",
               "claude-code", BACK,                       # back from Claude Code's model to "Who should write"
               "local", DEFAULT,
               "yes", BACK, "no",                         # back from "Who should check" to "Should another model..."
               DEFAULT,
               BACK, "",                                  # back from the summary to the last question: no trigger
               "start", DEFAULT, "done")
    saved = cap.load_presets()[1]["odysseus"]
    assert (saved.folder, saved.base_model, saved.instruction) == (str(images.resolve()), "flux2", "")
    assert (saved.writer, saved.checker, saved.trigger) == ("local", "none", "")
    assert (images.parent / "odysseus_captioned" / "a.txt").read_text() == GOOD
    assert ui.transcript.count(("path", "Drag your image folder here and press Enter:", str(images))) == 1


def test_back_returns_home_and_saved_settings_can_be_renamed_and_deleted(images):
    client = FakeClient()
    start(client, *first_run(images))
    start(client, "new", "", "again", DEFAULT, BACK, "quit")  # Enter alone at the folder, Back at the summary: home
    assert len(client.captions) == 3  # nothing ran
    cap.save_presets("odysseus", {"odysseus": cap.load_presets()[1]["odysseus"], "other": cap.Settings(folder="/x")})
    start(client, "saved", "odysseus", "rename", "ody", "saved", "other", "delete", True, "quit")
    last, presets = cap.load_presets()
    assert list(presets) == ["ody"] and last == "ody"


def test_ai_toolkit_config_from_the_results(images):
    client = FakeClient()
    ui = start(client, *first_run(images, end=("ai-toolkit", DEFAULT, "open", "done")))
    path = images.parent / "odysseus_ai-toolkit.yaml"
    config = yaml.safe_load(path.read_text())
    assert config["config"]["process"][0]["trigger_word"] == "0dy55eus"
    assert "set training_folder" in ui.said


def test_anime_uses_tags_and_offers_no_flux_config(images):
    client = FakeClient()
    ui = start(client, *first_run(images, base="anime"))
    assert "# Tag captions" in client.captions[0].messages[0]["content"]
    assert "ai-toolkit" not in [c.value for c in ui.choices]


def test_open_folder(images, no_side_effects):
    start(FakeClient(), *first_run(images, end=("open", "done")))
    assert no_side_effects == [images.parent / "odysseus_captioned"]


def test_hand_edited_settings_and_a_moved_folder(images, tmp_path):
    cap.save_presets("old", {"old": cap.Settings(folder=str(tmp_path / "moved"), base_model="sd15", model="qwen2.5vl:7b")})
    client = FakeClient()
    ui = start(client, "again", str(images), "change", "base", DEFAULT, "start", "done")
    assert "isn't there any more" in ui.said
    assert cap.load_presets()[1]["old"].base_model == "flux2"


def test_folder_question_explains_bad_answers(tmp_path):
    class Capture(ScriptedUI):
        def path(self, message, validate=None, only_directories=True):
            self.validate = validate
            return super().path(message, validate, only_directories)

    (tmp_path / "empty").mkdir()
    ui = Capture(str(tmp_path / "empty"))
    with pytest.raises(AssertionError, match="no images"):
        App(ui, connect=FakeClient).ask_folder(cap.Settings())
    assert ui.validate("") == "Drag a folder here, or type its path."
    assert ui.validate(str(tmp_path / "nope")) == "That folder doesn't exist."


def test_dragged_paths_are_cleaned(tmp_path):
    assert clean_path(" '/a/My Folder' ") == cap.Path("/a/My Folder")
    assert clean_path('"/a/b"') == cap.Path("/a/b")
    assert clean_path("/a/My\\ Folder") == cap.Path("/a/My Folder")
    assert clean_path("~/x") == cap.Path.home() / "x"


def test_without_a_terminal_it_points_to_the_command_line(capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert app_module.main() == 2 and "describe_images.py --help" in capsys.readouterr().out
