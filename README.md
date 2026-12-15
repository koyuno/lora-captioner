# lora-captioner

A simple captioning tool for LoRA trainers. Point it at a folder of images, answer a few questions, and get a copy of the folder with a `.txt` caption next to each image: the dataset format [AI-Toolkit](https://github.com/ostris/ai-toolkit), kohya_ss, OneTrainer and most other trainers read. The captions are written by a vision model on your computer ([Ollama](https://ollama.com)) or by Claude, and Claude can check them if you like.

![Six images in six different styles, each with the caption lora-captioner wrote for it](docs/showcase.jpg)

*Captions written by `qwen3.8:27b` with the built-in FLUX.2 guide: they describe what's in each picture and leave the style out.*

## Why

Vision models like to describe the art style: *"a majestic, painterly illustration with a dramatic atmosphere"*. For a LoRA that gets in the way, because whatever the captions leave out is what the trigger word learns. So lora-captioner gives the model a caption guide that keeps style words out, and flags the captions where some slip in. In a small test with seven images, style and mood words went from 28 to 2.

## Get started

You need [Python 3.11 or newer](https://www.python.org/downloads/), and something to write the captions: [Ollama](https://ollama.com/download) on your computer, [Claude Code](https://claude.com/claude-code) with your Claude plan, or the [Claude API](#online).

1. Get this repo: `git clone https://github.com/koyuno/lora-captioner.git`, or **Code → Download ZIP** on GitHub.
2. Open it:
   - **Windows:** double-click `start.bat`
   - **macOS:** double-click `start.command` (if macOS blocks it, open **System Settings → Privacy & Security** and click **Open Anyway**)
   - **Linux:** run `./start.sh` (not tested yet)
3. Answer the questions. The first time, it sets itself up (about a minute) and offers to download a captioning model.

```text
? Drag your image folder here and press Enter: ~/Desktop/odysseus
  48 images found.
? Which model are you training on? FLUX.2 (klein or dev)
? What should the LoRA learn? A style
? Do you have a captioning guideline for FLUX.2? No, use the built-in guide: FLUX.2 style captions
? Who should write the captions? A model on this computer (Ollama)
? Which model should write the captions? qwen3.8:27b
? Should another model check the captions against the images? Yes
? Who should check the captions? Claude Code, with your Claude plan
? Which model should Claude Code use? Claude Haiku
? How should each caption start? [trigger] placeholder, AI-Toolkit fills it in (recommended)

  Ready to caption 48 images
    Folder       ~/Desktop/odysseus
    Training     FLUX.2 (klein or dev) · a style
    Captions     FLUX.2 style captions · start with [trigger]
    Written by   qwen3.8:27b on this computer
    Checked by   Claude Code (Claude Haiku), with your Claude plan
    Saved to     ~/Desktop/odysseus_captioned
```

Your answers are saved, so next time it's one key press: **Caption again with "odysseus"**. Images that already have a caption are skipped, so you can stop any time and continue later.

## Or ask your AI agent

Install the skill once, then ask in plain words, for example: *"Caption the images in ~/Desktop/odysseus for a style LoRA."* The agent asks the same questions, sets up the tool, captions the images with your local model (or by itself, for small sets), then checks the captions against the pictures and fixes mistakes. To check them it looks at some of your images, so those go to your agent's AI provider.

| Agent | Install |
|---|---|
| Claude Code | `/plugin install lora-captioner --marketplace koyuno/lora-captioner` |
| Codex, Cursor, GitHub Copilot and [many more](https://github.com/vercel-labs/skills) | `npx skills add koyuno/lora-captioner -g` |

## Build and run it yourself

To change the code, or to run it without the launchers:

```bash
git clone https://github.com/koyuno/lora-captioner.git
cd lora-captioner
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen2.5vl:7b           # or any Ollama model that can read images

python3 app.py                     # the guided app
python3 describe_images.py --help  # the command line, for scripts and agents
```

| File | What it is |
|---|---|
| `app.py` | The guided terminal app |
| `describe_images.py` | The command line |
| `captioner.py` | The engine both use: guides, captioning, checking, saved settings |
| `online.py` | Claude, through the Claude API |
| `agents.py` | Opens Claude Code with the job |
| `guides/` | The built-in caption guides |
| `skills/lora-captioner/` | The agent skill |
| `start.bat`, `start.command`, `start.sh` | Launchers: set up `.venv` the first time, then open the app |

## Caption guides

A guide tells the model how to write captions. The app picks one from the model you're training on:

| Guide | What you get | Picked for |
|---|---|---|
| [`flux2`](guides/flux2.md) | One literal paragraph: shot size and angle, subject, pose, face details, setting. No style words. | FLUX.2, Qwen-Image, Z-Image |
| [`natural`](guides/natural.md) | Two to four plain sentences | FLUX.1, SDXL, Wan, LTX and others |
| [`tags`](guides/tags.md) | Comma-separated booru tags | Illustrious, NoobAI, Pony |

The `flux2` guide follows the method Black Forest Labs describes in its [FLUX.2 [klein] style-training example](https://docs.bfl.ai/flux_2/flux2_klein_training_example): describe only what is in the image and leave the style out, so the trigger word learns it.

Have a model maker's captioning guideline? Save it as a text file and choose **Yes, I have a guideline file**: the app turns it into a guide with your biggest model and shows it to you first. To write a guide yourself, or to see what each part of a guide does, read [guides/README.md](guides/README.md).

## Command line

```bash
python3 describe_images.py --input ~/Desktop/odysseus      # captions go to ~/Desktop/odysseus_captioned
python3 describe_images.py --preset odysseus               # settings you saved in the app
python3 describe_images.py --input ~/Desktop/odysseus --checker claude --check-model claude-haiku-5-5
```

| Option | Default | What it does |
|---|---|---|
| `--preset NAME` | none | Use settings saved by the app; the other options override them |
| `--input DIR` | `input/` | A folder of images, or a folder of dataset folders |
| `--output DIR` | `<folder>_captioned` | Where the captioned copy goes. Dataset folders inside `--input` go to `output/` |
| `--dataset NAME` | all | Caption only this folder inside `--input` |
| `--writer local\|claude` | `local` | Who writes the captions: Ollama on this computer, or the Claude API. (Claude Code works from the app.) |
| `--model NAME` | `qwen2.5vl:7b`, or `claude-opus-5-5` for Claude | The writer's model |
| `--checker none\|claude` | `none` | Who checks the captions against the images afterwards |
| `--check-model NAME` | `claude-opus-5-5` | The checker's model |
| `--guide NAME_OR_FILE` | `flux2` | A built-in guide name, or the path to your own |
| `--instruction TEXT` | none | Extra directions for the model; they win over the guide |
| `--trigger TEXT` | `[trigger]` | Put before every caption, followed by `, `. Use `--trigger=""` for none |
| `--overwrite` | off | Write new captions even where a `.txt` already exists |

If Ollama runs on another computer, set `OLLAMA_HOST`, for example `OLLAMA_HOST=http://192.168.1.20:11434`.

## Saved settings

The app keeps your answers in `presets.toml`. You can edit it by hand, and deleting it starts you over. It isn't in git.

```toml
last = "odysseus"

[presets.odysseus]
folder = "/Users/you/Desktop/odysseus"
base_model = "flux2"
learns = "style"
guide = "flux2"
instruction = ""
writer = "local"
model = "qwen3.8:27b"
checker = "claude"
check_model = "claude-haiku-5-5"
trigger = "[trigger]"
```

`writer` is `local`, `claude-code` or `claude` (the Claude API). `checker` is `none`, `claude-code` or `claude`.

## Models

Any Ollama model that can read images works. The app lists the ones you have, biggest first, and can download more: the two we've tested (`qwen2.5vl:7b`, about 6 GB, and `qwen3.8:27b`, about 18 GB), or any vision model from [ollama.com](https://ollama.com/search?c=vision). Each model has its own license, so check its page before commercial use.

Bigger models usually write better captions. In our test, `qwen3.8:27b` caught mistakes `qwen2.5vl:7b` made, such as wrong shot sizes and miscounted objects. On models that can think before answering, thinking is turned off: in testing it made each caption about four times slower. When the captions are done, the app tells Ollama to free the model's memory.

Having a second local model check the captions didn't help in our tests (a model approves its own mistakes), so checking is done online.

## Online

Claude can write the captions, check them, or both. When it checks, it looks at each image again next to its caption and fixes only what's wrong.

- **Claude Code, with your Claude plan.** The app opens [Claude Code](https://claude.com/claude-code) in your terminal with the job ready. You watch it work, then type `/exit` to come back. It writes the caption files without asking, and can't run terminal commands.
- **The Claude API, paid per use.** It runs on its own, four images at a time. It needs an [API key](https://platform.claude.com/keys/api-keys) or `ant auth login`. You can paste a key in the app and let it remember it, in `~/.config/lora-captioner/` (on Windows, `%APPDATA%\lora-captioner\`); delete the file there to forget it. Anthropic lists its [prices](https://platform.claude.com/docs/en/about-claude/pricing).

Images you caption or check online are sent to Anthropic.

There's no Gemini or other Google option: Google's [terms](https://policies.google.com/terms) don't allow "using AI-generated content from our services to develop machine learning models", and a LoRA is one. Anthropic allows Claude's output to train models that don't compete with its own, and models you run in Ollama follow their own licenses.

## Training with AI-Toolkit

Point the dataset in your [AI-Toolkit](https://github.com/ostris/ai-toolkit) config at the captioned folder and set `trigger_word`; AI-Toolkit replaces `[trigger]` in every caption with it. When you train FLUX.2, the app can write the config for you (**Make an AI-Toolkit config** after captioning), with sample prompts taken from your own captions. [examples/ai-toolkit-flux2-klein-9b.yaml](examples/ai-toolkit-flux2-klein-9b.yaml) is the template. It trains FLUX.2 [klein] Base 9B, which is under the [FLUX Non-Commercial License](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B), and so is a LoRA trained on it. For paid or client work, switch to the Apache 2.0 [klein] Base 4B; the template's comments say how.

With other trainers, choose your own trigger word (or pass `--trigger your_word`) so it's written into the captions directly.

## Good to know

- Read the captions before you train. The app flags captions that use words the guide says to leave out, but it can't catch every misread picture.
- Images are copied as they are, including any metadata inside them. ComfyUI, for example, saves its whole workflow and prompt in every PNG. Strip it before you share a dataset publicly.
- Only images directly inside the folder are captioned (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`). Subfolders are ignored.

## Trademarks

lora-captioner is an independent project. It isn't made, endorsed or sponsored by Anthropic, Google, Black Forest Labs, or the makers of Ollama or AI-Toolkit. Claude and Claude Code are trademarks of Anthropic, PBC, and Gemini is a trademark of Google LLC; other product names belong to their owners.

## License

[MIT](LICENSE)
