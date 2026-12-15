"""The command line (describe_images.py), as scripts and the agent skill use it."""

import pytest

import captioner as cap
import describe_images as cli
from conftest import GOOD, FakeClient


@pytest.fixture
def client(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(cap, "connect", lambda: fake)
    return fake


def run(capsys, *argv):
    try:
        code = cli.main(list(argv))
    except SystemExit as stop:  # sys.exit("message") prints the message and exits with 1
        code = stop.code if isinstance(stop.code, int) else 1
        if isinstance(stop.code, str):
            print(stop.code)
    output = capsys.readouterr()
    return code, output.out + output.err


def test_a_folder_of_images_goes_next_to_it(client, images, capsys):
    code, out = run(capsys, "--input", str(images))
    assert code == 0 and "3 captioned" in out
    assert (images.parent / "odysseus_captioned" / "a.txt").read_text() == f"[trigger], {GOOD}"
    assert client.captions[0].model == cap.DEFAULT_MODEL and client.captions[0].think is None


def test_output_option_is_the_folder_itself(client, images, tmp_path, capsys):
    run(capsys, "--input", str(images), "--output", str(tmp_path / "here"))
    assert (tmp_path / "here" / "a.txt").exists()


def test_dataset_folders_go_to_output(client, tmp_path, capsys):
    (tmp_path / "in" / "one").mkdir(parents=True)
    (tmp_path / "in" / "one" / "x.png").write_bytes(b"x")
    (tmp_path / "in" / "empty").mkdir()
    code, out = run(capsys, "--input", str(tmp_path / "in"), "--output", str(tmp_path / "out"))
    assert code == 0 and (tmp_path / "out" / "one" / "x.txt").exists() and "empty: no images, skipped." in out


def test_images_directly_in_the_default_input_folder_go_to_output(client, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cap, "ROOT", tmp_path)
    (tmp_path / "input").mkdir()
    (tmp_path / "input" / "x.png").write_bytes(b"x")
    run(capsys)
    assert (tmp_path / "output" / "x.txt").exists()


def test_options(client, images, capsys):
    run(capsys, "--input", str(images), "--trigger", "", "--guide", "tags", "--instruction", "Mention hats.")
    out = images.parent / "odysseus_captioned"
    assert (out / "a.txt").read_text() == GOOD
    system = client.captions[0].messages[0]["content"]
    assert "# Tag captions" in system and "Mention hats." in system
    run(capsys, "--input", str(images), "--trigger", "0dy55eus,", "--overwrite")
    assert (out / "a.txt").read_text() == f"0dy55eus, {GOOD}"


def test_preset_supplies_folder_and_settings_and_options_override(client, images, capsys):
    cap.save_presets("ody", {"ody": cap.Settings(folder=str(images), learns="character", model="qwen3.8:27b",
                                                 trigger="0dy55eus")})
    code, _ = run(capsys, "--preset", "ody")
    assert code == 0 and (images.parent / "odysseus_captioned" / "a.txt").read_text().startswith("0dy55eus, ")
    first = client.captions[0]
    assert first.model == "qwen3.8:27b" and first.think is False  # thinking is turned off
    assert "Don't describe the character's face" in first.messages[0]["content"]
    run(capsys, "--preset", "ody", "--overwrite", "--trigger", "")
    assert (images.parent / "odysseus_captioned" / "a.txt").read_text() == GOOD


def test_clear_messages_when_something_is_wrong(client, images, tmp_path, capsys):
    assert "No saved settings called 'x'" in run(capsys, "--preset", "x")[1]
    assert "Built-in guides: flux2, natural, tags" in run(capsys, "--input", str(images), "--guide", "flx2")[1]
    assert "not found" in run(capsys, "--input", str(tmp_path / "missing"))[1]
    assert "not found" in run(capsys, "--input", str(images), "--dataset", "nope")[1]
    (tmp_path / "bare").mkdir()
    assert "Put each dataset in its own folder" in run(capsys, "--input", str(tmp_path / "bare"))[1]
    assert "ollama pull nope" in run(capsys, "--input", str(images), "--model", "nope")[1]
    assert "can't read images" in run(capsys, "--input", str(images), "--model", "qwen:latest")[1]
    assert not client.captions


def test_failures_and_flags_are_reported(monkeypatch, images, capsys):
    fake = FakeClient(caption=lambda n, m: RuntimeError("boom") if n == 1 else "A painterly tower.")
    monkeypatch.setattr(cap, "connect", lambda: fake)
    code, out = run(capsys, "--input", str(images))
    assert code == 1 and "[error] a.png: boom" in out and "1 image(s) failed" in out
    assert "b.txt uses words the guide says to leave out: painterly" in out
