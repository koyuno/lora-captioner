"""The AI agent the user already has, with their own plan: Claude Code, Gemini CLI or Antigravity CLI.

The app writes the job to a file in the captions folder, then opens the agent in this terminal,
in that folder, and asks it to do the job. The user watches it work and types /exit to come back.
It's the user's own session of the agent's own app, signed in their own way. The app never runs
an agent in the background: Anthropic doesn't allow third-party tools to use a Claude plan like
that, and people should see what runs on their plan. (To caption without watching, use the
Claude API: see online.py.)

Every agent may edit files in the folder without asking, and none can run terminal commands, so
all it can do is look at the images and write their captions.
"""

from __future__ import annotations

import json
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from captioner import CaptionError, trigger_prefix

JOB_FILE = "lora-captioner-job.md"  # in the captions folder while the agent works
REQUEST = f"Do the captioning job in {JOB_FILE} in this folder. Its settings are final, so don't ask about them."
GROUP_SIZE = 10  # images per subagent in big folders, so the agent's own context stays small
# Gemini CLI takes its rules from policy files: this one removes its shell tool for the session.
GEMINI_NO_SHELL = '[[rule]]\ntoolName = "run_shell_command"\ndecision = "deny"\npriority = 900\n'
ANTIGRAVITY_NO_COMMANDS = json.dumps({"permissions": {"deny": ["command(*)"]}})


@dataclass(frozen=True)
class Agent:
    name: str
    program: str
    account: str  # what it runs on
    trust: str  # what to press when it asks whether you trust the folder; empty when it doesn't ask
    models: dict[str, str] = field(default_factory=dict)  # none: it uses the model chosen in the agent
    default_model: str = ""


AGENTS = {
    "claude-code": Agent("Claude Code", "claude", "your Claude plan",
                         'press the down arrow to pick "Yes, I trust this folder", then Enter',
                         {"opus": "Claude Opus", "sonnet": "Claude Sonnet", "haiku": "Claude Haiku"}, "opus"),
    "gemini-cli": Agent("Gemini CLI", "gemini", "your Google account", ""),
    "antigravity": Agent("Antigravity CLI", "agy", "your Google account", 'press Enter for "Yes, I trust this folder"'),
}


def installed(kind: str) -> bool:
    return shutil.which(AGENTS[kind].program) is not None


def model_name(kind: str, model: str) -> str:
    return AGENTS[kind].models.get(model, model)


def _rules(guide: str, instruction: str) -> str:
    rules = f"<guide>\n{guide.strip()}\n</guide>"
    if instruction.strip():
        rules += f"\n\n<extra_instructions>\n{instruction.strip()}\n</extra_instructions>"
    return rules


def _split_note(count: int) -> str:
    if count <= 20:
        return ""
    return (f" There are {count} images: if you can, split them into groups of about {GROUP_SIZE} and give each "
            "group to a subagent with these same instructions, so your own context stays small.")


def write_job(images: list[str], guide: str, instruction: str, trigger: str) -> str:
    prefix = trigger_prefix(trigger)
    start = f'starting with "{prefix}"' if prefix else "with nothing before the caption"
    if "[trigger]" in prefix:
        start += " (write [trigger] as it is: the trainer puts the trigger word there)"
    return (
        f"# Caption {len(images)} images\n\n"
        f"Caption these images in this folder: {', '.join(images)}\n\n"
        "For each image, look at it, write its caption following the guide below (the extra instructions win "
        "where they disagree), and save it next to the image as a .txt file with the same name: one line, "
        f"{start}. Keep the captions consistent: the same structure, and the same words for the same things. "
        "Use your file tools to look at the images and write the files; terminal commands are turned off."
        f"{_split_note(len(images))}\n\n"
        f"{_rules(guide, instruction)}\n\n"
        "When every image has its caption, say how many you wrote. I'll then type /exit to go back to lora-captioner.\n"
    )


def check_job(images: list[str], guide: str, instruction: str, trigger: str) -> str:
    prefix = trigger_prefix(trigger)
    keep = f' and keep "{prefix}" at the start' if prefix else ""
    return (
        f"# Check {len(images)} captions\n\n"
        "Check these images in this folder against their captions (the .txt file with the same name): "
        f"{', '.join(images)}\n\n"
        "Look at every image next to its caption. If the caption is wrong (the subject, how many there are, the "
        "shot size, the angle, positions, actions, details that are not in the image, or words the guide says to "
        f"leave out), fix its .txt file: change only what is wrong{keep}. Leave correct captions as they are. "
        "Use your file tools to look at the images and edit the files; terminal commands are turned off."
        f"{_split_note(len(images))}\n\n"
        "The captions were written to follow this guide (the extra instructions win where they disagree):\n\n"
        f"{_rules(guide, instruction)}\n\n"
        "When you're done, list the captions you changed. I'll then type /exit to go back to lora-captioner.\n"
    )


def command(kind: str, model: str, scratch: Path) -> list[str]:
    """The command that opens the agent with the request typed in. `scratch` holds files it reads at start."""
    agent = AGENTS[kind]
    line = [shutil.which(agent.program) or agent.program]
    if kind == "claude-code":
        line += ["--disallowedTools", "Bash", "--permission-mode", "acceptEdits"]
    elif kind == "gemini-cli":
        policy = scratch / "no-shell.toml"
        policy.write_text(GEMINI_NO_SHELL, encoding="utf-8")
        # It works only in the captions folder the app made, so that folder is trusted for this session.
        line += ["--skip-trust", "--approval-mode", "auto_edit", "--policy", str(policy)]
    else:
        line += ["--mode", "accept-edits", "--settings", ANTIGRAVITY_NO_COMMANDS]
    if model:
        line += ["--model", model]
    return line + ([REQUEST] if kind == "claude-code" else ["--prompt-interactive", REQUEST])


def open_session(kind: str, job: str, folder: Path, model: str = "") -> int:
    """Open the agent in this terminal, in `folder`, with the job ready. Returns when the user exits it."""
    job_file = folder / JOB_FILE
    job_file.write_text(job, encoding="utf-8")
    try:
        with tempfile.TemporaryDirectory() as scratch:
            try:
                process = subprocess.Popen(command(kind, model, Path(scratch)), cwd=folder)
            except OSError as error:
                raise CaptionError(f"{AGENTS[kind].name} didn't open: {error}") from error
            # While the agent runs, Ctrl+C is for the agent (to stop what it's doing), not for the app.
            # If the terminal is closed, stop too, but tidy up first.
            handlers = {signal.SIGINT: signal.SIG_IGN}
            if hasattr(signal, "SIGHUP"):  # not on Windows
                handlers[signal.SIGHUP] = _closed
            previous = {number: signal.signal(number, handler) for number, handler in handlers.items()}
            try:
                return process.wait()
            finally:
                for number, handler in previous.items():
                    signal.signal(number, handler)
    finally:
        job_file.unlink(missing_ok=True)


def _closed(number, frame):
    raise SystemExit(128 + number)
