"""Opening the user's own agent: the command for each one, the job file, and the jobs it gets."""

import json
import os
import signal
import time
import pytest

import agents
import captioner as cap
import online


@pytest.fixture
def opened(monkeypatch):
    """Record how each agent would be started, instead of starting it."""
    seen = {}
    monkeypatch.setattr(agents.shutil, "which", lambda program: f"/bin/{program}")

    class Process:
        def __init__(self, command, cwd):
            seen.update(command=command, cwd=cwd, job=(cwd / agents.JOB_FILE).read_text())

        def wait(self):
            seen["ctrl_c_while_open"] = signal.getsignal(signal.SIGINT)
            return 0

    monkeypatch.setattr(agents.subprocess, "Popen", Process)
    return seen


def test_claude_code_opens_with_edits_allowed_and_no_shell(opened, tmp_path):
    assert agents.open_session("claude-code", "THE JOB", tmp_path, "haiku") == 0
    assert opened["command"] == ["/bin/claude", "--disallowedTools", "Bash", "PowerShell", "--permission-mode",
                                 "acceptEdits", "--model", "haiku", agents.REQUEST]
    assert opened["cwd"] == tmp_path and opened["job"] == "THE JOB"


def test_antigravity_allows_edits_and_no_commands(opened, tmp_path):
    agents.open_session("antigravity", "THE JOB", tmp_path, "gemini-4-hydrogen-medium")
    assert opened["command"][:4] == ["/bin/agy", "--mode", "accept-edits", "--settings"]
    assert json.loads(opened["command"][4]) == {"permissions": {"deny": ["command(*)"]}}
    assert opened["command"][5:] == ["--model", "gemini-4-hydrogen-medium", "--prompt-interactive", agents.REQUEST]


def test_agents_never_get_the_apps_api_key(opened, tmp_path):
    online.use_key("sk-ant-the-apps-key")
    agents.open_session("claude-code", "THE JOB", tmp_path, "opus")
    assert "ANTHROPIC_API_KEY" not in os.environ  # so Claude Code uses the plan, as the app says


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
    with pytest.raises(cap.CaptionError, match="Antigravity CLI didn't open"):
        agents.open_session("antigravity", "THE JOB", tmp_path)
    assert not (tmp_path / agents.JOB_FILE).exists()


def test_the_writing_job():
    job = agents.write_job(["a.png", "b.jpg"], "# Guide\n\n## Write", "Mention hats.", "[trigger]")
    assert job.startswith("# Caption 2 images") and "these images in this folder: a.png, b.jpg" in job
    assert 'starting with "[trigger], " (write [trigger] as it is' in job and "<guide>\n# Guide" in job
    assert "<extra_instructions>\nMention hats.\n</extra_instructions>" in job
    assert "terminal commands are turned off" in job and "skill" not in job
    assert "subagent" not in job and job.endswith("end with this line: Type /exit to go back to lora-captioner.\n")
    big = agents.write_job([f"{n}.png" for n in range(25)], "# G", "", "")
    assert "give each group to a subagent" in big and "with nothing before the caption" in big


def test_the_checking_job():
    job = agents.check_job(["a.png"], "# G", "", "0dy55eus")
    assert job.startswith("# Check 1 captions") and 'keep "0dy55eus, " at the start' in job
    assert "Leave correct captions as they are" in job and "list the captions you changed" in job
    assert job.endswith("end with this line: Type /exit to go back to lora-captioner.\n")
    assert 'keep "' not in agents.check_job(["a.png"], "# G", "", "")


def test_models():
    assert agents.model_name("claude-code", "haiku") == "Claude Haiku"
    assert agents.AGENTS["claude-code"].default_model == "opus"
    assert agents.model_name("antigravity", "gemini-4-hydrogen-medium") == "Gemini 4 Hydrogen"
    assert agents.AGENTS["antigravity"].default_model == "gemini-4-hydrogen-medium"  # works on every plan
    assert list(agents.AGENTS) == ["claude-code", "antigravity"]
