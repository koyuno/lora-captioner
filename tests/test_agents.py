"""Opening the user's own agent: the command for each one, the job file, and the jobs it gets."""

import json
import os
import signal
import time
from pathlib import Path

import pytest

import agents
import captioner as cap


@pytest.fixture
def opened(monkeypatch):
    """Record how each agent would be started, instead of starting it."""
    seen = {}
    monkeypatch.setattr(agents.shutil, "which", lambda program: f"/bin/{program}")

    class Process:
        def __init__(self, command, cwd):
            policy = command[command.index("--policy") + 1] if "--policy" in command else None
            seen.update(command=command, cwd=cwd, job=(cwd / agents.JOB_FILE).read_text(),
                        policy=Path(policy).read_text() if policy else None, policy_path=policy)

        def wait(self):
            seen["ctrl_c_while_open"] = signal.getsignal(signal.SIGINT)
            return 0

    monkeypatch.setattr(agents.subprocess, "Popen", Process)
    return seen


def test_claude_code_opens_with_edits_allowed_and_no_shell(opened, tmp_path):
    assert agents.open_session("claude-code", "THE JOB", tmp_path, "haiku") == 0
    assert opened["command"] == ["/bin/claude", "--disallowedTools", "Bash", "--permission-mode", "acceptEdits",
                                 "--model", "haiku", agents.REQUEST]
    assert opened["cwd"] == tmp_path and opened["job"] == "THE JOB"


def test_gemini_cli_trusts_the_folder_for_this_session_and_has_no_shell(opened, tmp_path):
    agents.open_session("gemini-cli", "THE JOB", tmp_path)
    command = opened["command"]
    assert command[:5] == ["/bin/gemini", "--skip-trust", "--approval-mode", "auto_edit", "--policy"]
    assert command[6:] == ["--prompt-interactive", agents.REQUEST]  # no --model: the one chosen in Gemini CLI
    assert 'toolName = "run_shell_command"' in opened["policy"] and 'decision = "deny"' in opened["policy"]
    assert not Path(opened["policy_path"]).exists()  # removed afterwards


def test_antigravity_allows_edits_and_no_commands(opened, tmp_path):
    agents.open_session("antigravity", "THE JOB", tmp_path)
    assert opened["command"][:4] == ["/bin/agy", "--mode", "accept-edits", "--settings"]
    assert json.loads(opened["command"][4]) == {"permissions": {"deny": ["command(*)"]}}
    assert opened["command"][5:] == ["--prompt-interactive", agents.REQUEST]


def test_the_job_file_is_removed_and_ctrl_c_belongs_to_the_agent_meanwhile(opened, tmp_path):
    before = signal.getsignal(signal.SIGINT)
    agents.open_session("claude-code", "THE JOB", tmp_path, "opus")
    assert opened["ctrl_c_while_open"] == signal.SIG_IGN  # Ctrl+C stops the agent's work, not the app
    assert signal.getsignal(signal.SIGINT) == before
    assert not (tmp_path / agents.JOB_FILE).exists()
    assert agents.JOB_FILE in agents.REQUEST and "don't ask" in agents.REQUEST


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP on Windows")
def test_closing_the_terminal_still_removes_the_job_file(monkeypatch, tmp_path):
    class Process:
        def __init__(self, command, cwd):
            pass

        def wait(self):
            os.kill(os.getpid(), signal.SIGHUP)  # the terminal window was closed
            time.sleep(1)
            return 0

    monkeypatch.setattr(agents.subprocess, "Popen", Process)
    before = signal.getsignal(signal.SIGHUP)
    with pytest.raises(SystemExit):
        agents.open_session("antigravity", "THE JOB", tmp_path)
    assert not (tmp_path / agents.JOB_FILE).exists() and signal.getsignal(signal.SIGHUP) == before


def test_an_agent_that_cant_start(monkeypatch, tmp_path):
    def missing(command, cwd):
        raise FileNotFoundError(2, "No such file or directory", command[0])
    monkeypatch.setattr(agents.subprocess, "Popen", missing)
    with pytest.raises(cap.CaptionError, match="Gemini CLI didn't open"):
        agents.open_session("gemini-cli", "THE JOB", tmp_path)
    assert not (tmp_path / agents.JOB_FILE).exists()


def test_the_writing_job():
    job = agents.write_job(["a.png", "b.jpg"], "# Guide\n\n## Write", "Mention hats.", "[trigger]")
    assert job.startswith("# Caption 2 images") and "these images in this folder: a.png, b.jpg" in job
    assert 'starting with "[trigger], " (write [trigger] as it is' in job and "<guide>\n# Guide" in job
    assert "<extra_instructions>\nMention hats.\n</extra_instructions>" in job
    assert "terminal commands are turned off" in job and "skill" not in job
    assert "subagent" not in job and job.endswith("type /exit to go back to lora-captioner.\n")
    big = agents.write_job([f"{n}.png" for n in range(25)], "# G", "", "")
    assert "give each group to a subagent" in big and "with nothing before the caption" in big


def test_the_checking_job():
    job = agents.check_job(["a.png"], "# G", "", "0dy55eus")
    assert job.startswith("# Check 1 captions") and 'keep "0dy55eus, " at the start' in job
    assert "Leave correct captions as they are" in job and "list the captions you changed" in job
    assert 'keep "' not in agents.check_job(["a.png"], "# G", "", "")


def test_models():
    assert agents.model_name("claude-code", "haiku") == "Claude Haiku"
    assert agents.AGENTS["claude-code"].default_model == "opus"
    assert not agents.AGENTS["gemini-cli"].models and not agents.AGENTS["antigravity"].models
