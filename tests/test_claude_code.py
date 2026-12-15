"""Opening Claude Code with the user's plan: the command and the job it gets."""

from types import SimpleNamespace

import captioner as cap
import claude_code


def test_claude_code_opens_in_the_folder_with_the_skill_loaded(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(claude_code.shutil, "which", lambda name: "/usr/local/bin/claude")

    def run(command, cwd, check):
        seen.update(command=command, cwd=cwd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(claude_code.subprocess, "run", run)
    assert claude_code.open_session("THE JOB", tmp_path, "haiku") == 0
    assert seen["command"] == ["/usr/local/bin/claude", "--plugin-dir", str(cap.ROOT), "--permission-mode",
                               "acceptEdits", "--disallowedTools", "Bash", "--model", "haiku", "THE JOB"]
    assert seen["cwd"] == tmp_path


def test_the_writing_job():
    job = claude_code.write_prompt(["a.png", "b.jpg"], "# Guide\n\n## Write", "Mention hats.", "[trigger]")
    assert job.startswith("Use the lora-captioner skill") and "don't ask about them" in job
    assert "Caption these 2 images in this folder: a.png, b.jpg" in job
    assert 'starting with "[trigger], "' in job and "<guide>\n# Guide" in job
    assert "<extra_instructions>\nMention hats.\n</extra_instructions>" in job
    assert "subagent" not in job and job.endswith("type /exit to go back to lora-captioner.")
    big = claude_code.write_prompt([f"{n}.png" for n in range(25)], "# G", "", "")
    assert "give each group to a subagent" in big and "with nothing before the caption" in big


def test_the_checking_job():
    job = claude_code.check_prompt(["a.png"], "# G", "", "0dy55eus")
    assert "Check these 1 images" in job and 'keep "0dy55eus, " at the start' in job
    assert "Leave correct captions as they are" in job and "list the captions you changed" in job
    assert 'keep "' not in claude_code.check_prompt(["a.png"], "# G", "", "")


def test_model_names():
    assert claude_code.model_name("haiku") == "Claude Haiku" and claude_code.DEFAULT_MODEL == "opus"
