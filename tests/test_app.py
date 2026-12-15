"""The terminal app, driven by scripted answers. DEFAULT means pressing Enter."""

import pytest
import yaml

import app as app_module
import captioner as cap
from app import BACK, App, clean_path
from conftest import DEFAULT, GOOD, FakeClient, ScriptedUI


def start(client, *answers):
    ui = ScriptedUI(*answers)
    App(ui, connect=lambda: client).run()
    ui.done()
    return ui


def first_run(images, *, base=DEFAULT, learns=DEFAULT, guide="builtin", writer=DEFAULT, trigger=DEFAULT, end=("done",)):
    """Answers for a first run: folder, the five questions, Start, save, then the results menu."""
    return [str(images), base, learns, guide, writer, trigger, "start", DEFAULT, *end]


@pytest.fixture(autouse=True)
def no_side_effects(monkeypatch):
    opened = []
    monkeypatch.setattr(app_module, "open_folder", opened.append)
    return opened


def test_first_run_with_defaults(images):
    client = FakeClient()
    ui = start(client, *first_run(images))
    out = images.parent / "odysseus_captioned"
    assert (out / "a.txt").read_text() == f"[trigger], {GOOD}"
    assert len(client.captions) == 3
    assert client.captions[0].model == "qwen3.8:27b" and client.captions[0].think is False  # biggest model suggested
    last, presets = cap.load_presets()
    assert last == "odysseus" and presets["odysseus"].folder == str(images.resolve())
    assert presets["odysseus"].model == "qwen3.8:27b"
    assert "3 images found" in ui.said and "Ready to caption 3 images" in ui.said
    assert "guides/flux2.md" in ui.said and "guides/README.md" in ui.said  # the guide question shows an example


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
    start(client, str(images), DEFAULT, "character", "type", "Mention the time of day.", DEFAULT, DEFAULT,
          "start", DEFAULT, "done")
    system = client.captions[0].messages[0]["content"]
    assert "Don't describe the character's face" in system and "Mention the time of day." in system


def test_guideline_file_is_turned_into_a_guide(images, tmp_path):
    raw = tmp_path / "lumen.txt"
    raw.write_text("Cookie settings | Sign in\nStart every caption with the subject. Never say anime.")
    guide = "# Lumen captions\n\nPlain.\n\n## Write\n\n- Subject first.\n\n## Leave out\n\n- Style: anime\n\n## Examples\n\nA dog."
    client = FakeClient(converted=guide)
    ui = start(client, str(images), DEFAULT, DEFAULT, "file", str(raw), DEFAULT, True, DEFAULT, "start", DEFAULT, "done")
    converter = client.calls[0]
    assert converter.model == "qwen3.8:27b" and "Start every caption with the subject" in converter.messages[1]["content"]
    saved = cap.MY_GUIDES_DIR / "lumen.md"
    assert saved.read_text().startswith("# Lumen captions") and "# Lumen captions" in client.captions[0].messages[0]["content"]
    assert cap.load_presets()[1]["odysseus"].guide == str(saved)
    assert "Turning lumen.txt into a guide" in ui.said


def test_guideline_that_cant_be_converted_is_used_as_it_is(images, tmp_path):
    raw = tmp_path / "notes.txt"
    raw.write_text("Write short captions.")
    client = FakeClient(converted="Sure! Here are some tips.")
    ui = start(client, str(images), DEFAULT, DEFAULT, "file", str(raw), DEFAULT, DEFAULT, "start", DEFAULT, "done")
    assert (cap.MY_GUIDES_DIR / "notes.md").read_text() == "Write short captions."
    assert "Using notes.txt as it is" in ui.said


def test_a_ready_made_guide_file_is_not_converted(images, tmp_path):
    ready = tmp_path / "ready.md"
    ready.write_text("# Ready\n\n## Write\n\n- x\n\n## Examples\n\ny")
    client = FakeClient()
    start(client, str(images), DEFAULT, DEFAULT, "file", str(ready), DEFAULT, DEFAULT, "start", DEFAULT, "done")
    assert len(client.calls) == len(client.captions) == 3  # no conversion call
    ui = start(client, "new", str(images), DEFAULT, DEFAULT, "builtin", DEFAULT, DEFAULT, BACK, "quit")
    assert "Use my guide: Ready" in ui.offered["Do you have a captioning guideline for FLUX.2?"]  # offered next time


def test_no_model_yet_offers_a_download(images):
    client = FakeClient(models={"qwen:latest": (2, ["completion"])})
    ui = start(client, str(images), DEFAULT, DEFAULT, "builtin", True, DEFAULT, "start", DEFAULT, "done")
    assert client.pulled == [cap.DEFAULT_MODEL] and client.captions[0].model == cap.DEFAULT_MODEL
    assert f"Captions will be written by {cap.DEFAULT_MODEL}" in ui.said


def test_declining_the_download_stops_without_saving(images):
    client = FakeClient(models={})
    start(client, str(images), DEFAULT, DEFAULT, "builtin", False)
    assert not client.captions and cap.load_presets() == ("", {})


def test_ollama_missing_shows_where_to_get_it(images, monkeypatch):
    monkeypatch.setattr(app_module, "ollama_installed", lambda: False)
    ui = start(FakeClient(up=False), str(images), DEFAULT, DEFAULT, "builtin", False)
    assert "https://ollama.com/download" in ui.said


def test_ollama_installed_but_not_running_is_started(images, monkeypatch):
    client = FakeClient(up=False)
    monkeypatch.setattr(app_module, "ollama_installed", lambda: True)
    monkeypatch.setattr(app_module, "start_ollama", lambda: setattr(client, "up", True))
    monkeypatch.setattr(app_module, "wait_for", lambda c, seconds=20: app_module.server_up(c))
    ui = start(client, *first_run(images))
    assert "Starting Ollama" in ui.said and len(client.captions) == 3


def test_change_something_before_starting(images):
    client = FakeClient()
    start(client, str(images), DEFAULT, DEFAULT, "builtin", DEFAULT, DEFAULT,
          "change", "trigger", "own", DEFAULT,  # the suggested trigger word
          "change", "writer", "qwen2.5vl:7b",
          "start", DEFAULT, "done")
    assert (images.parent / "odysseus_captioned" / "a.txt").read_text().startswith("0dy55eus, ")
    assert client.captions[0].model == "qwen2.5vl:7b"


def test_back_returns_home_and_saved_settings_can_be_renamed_and_deleted(images):
    client = FakeClient()
    start(client, *first_run(images))
    start(client, "new", str(images), DEFAULT, DEFAULT, "builtin", DEFAULT, DEFAULT, BACK, "quit")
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
        App(ui, connect=FakeClient).ask_folder()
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
