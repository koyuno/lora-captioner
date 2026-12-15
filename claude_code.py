"""Claude Code with the user's own Claude plan.

The app opens Claude Code in the terminal, in the captioned folder, with the lora-captioner
skill loaded and the job already typed in. The user watches it work and types /exit to come
back. It's the user's own Claude Code session, with a plugin doing what plugins do. The app
never calls Claude in the background with a Claude plan: Anthropic doesn't allow third-party
tools to use a plan that way (an API key is the way for that, see online.py).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from captioner import ROOT, trigger_prefix

MODELS = {"opus": "Claude Opus", "sonnet": "Claude Sonnet", "haiku": "Claude Haiku"}
DEFAULT_MODEL = "opus"
GROUP_SIZE = 10  # images per subagent in big folders, so the main session's context stays small


def installed() -> bool:
    return shutil.which("claude") is not None


def model_name(model: str) -> str:
    return MODELS.get(model, model)


def _rules(guide: str, instruction: str) -> str:
    rules = f"<guide>\n{guide.strip()}\n</guide>"
    if instruction.strip():
        rules += f"\n\n<extra_instructions>\n{instruction.strip()}\n</extra_instructions>"
    return rules


def _split_note(count: int) -> str:
    if count <= 20:
        return ""
    return (f" There are {count} images, so split them into groups of about {GROUP_SIZE} and give each group "
            "to a subagent with these same instructions, so your own context stays small.")


def write_prompt(images: list[str], guide: str, instruction: str, trigger: str) -> str:
    prefix = trigger_prefix(trigger)
    start = f'starting with "{prefix}"' if prefix else "with nothing before the caption"
    return (
        "Use the lora-captioner skill to caption images yourself. These settings are final, so don't ask about them.\n\n"
        f"Caption these {len(images)} images in this folder: {', '.join(images)}\n\n"
        "For each image, look at it, write its caption following the guide below (the extra instructions win "
        "where they disagree), and save it next to the image as a .txt file with the same name: one line, "
        f"{start}. Keep the captions consistent: the same structure, and the same words for the same things."
        f"{_split_note(len(images))}\n\n"
        f"{_rules(guide, instruction)}\n\n"
        "When every image has its caption, say how many you wrote. I'll then type /exit to go back to lora-captioner."
    )


def check_prompt(images: list[str], guide: str, instruction: str, trigger: str) -> str:
    prefix = trigger_prefix(trigger)
    keep = f' and keep "{prefix}" at the start' if prefix else ""
    return (
        "Use the lora-captioner skill to check captions. These settings are final, so don't ask about them.\n\n"
        f"Check these {len(images)} images in this folder against their captions (the .txt file with the same "
        f"name): {', '.join(images)}\n\n"
        "Look at every image next to its caption. If the caption is wrong (the subject, how many there are, the "
        "shot size, the angle, positions, actions, details that are not in the image, or words the guide says to "
        f"leave out), fix its .txt file: change only what is wrong{keep}. Leave correct captions as they are."
        f"{_split_note(len(images))}\n\n"
        "The captions were written to follow this guide (the extra instructions win where they disagree):\n\n"
        f"{_rules(guide, instruction)}\n\n"
        "When you're done, list the captions you changed. I'll then type /exit to go back to lora-captioner."
    )


def open_session(prompt: str, folder: Path, model: str = DEFAULT_MODEL) -> int:
    """Open Claude Code in this terminal, in `folder`, with the skill loaded and the job typed in.

    It may edit files in the folder without asking (the captions), and has no shell: it reads and
    writes with its file tools only, so it never stops to ask permission for a command.
    """
    command = [shutil.which("claude") or "claude", "--plugin-dir", str(ROOT), "--permission-mode", "acceptEdits",
               "--disallowedTools", "Bash"]
    if model:
        command += ["--model", model]
    return subprocess.run([*command, prompt], cwd=folder, check=False).returncode
