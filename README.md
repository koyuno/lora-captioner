# lora-captioner

Caption LoRA training images with a vision model on your own computer ([Ollama](https://ollama.com)), or online with the AI agent you already use (Claude Code or Antigravity CLI) or the Claude API. Another model can check the captions against the pictures if you like.

Point it at a folder of images, answer a few questions, and get the same images back with a `.txt` caption beside each one. That's the dataset format [AI-Toolkit](https://github.com/ostris/ai-toolkit), kohya_ss, OneTrainer and most other LoRA trainers read.

![Six images in six different styles, each with the caption lora-captioner wrote for it](docs/showcase.jpg)

*Captions written by `qwen3.8:27b` with the built-in FLUX.2 guide. Whatever the style, they describe what's in the picture and leave the style out.*

## Why

Ask a vision model to "describe this image" and it describes the art style: *"a majestic, painterly illustration with a dramatic atmosphere"*. For a LoRA that's exactly wrong. Whatever the captions don't mention is what the trigger word learns, so the style has to stay out of them.

In our test on seven images, the plain request gave 28 style and mood words. lora-captioner's guide brought that down to 2, and every caption followed the same order: shot size, subject, setting. It also flags the captions that still slip, and can redo them.

## Get started

You need [Python 3.11 or newer](https://www.python.org/downloads/), and something to write the captions: [Ollama](https://ollama.com/download) on your computer, [your AI agent](#with-your-ai-agent-claude-code-or-antigravity-cli) (Claude Code or Antigravity CLI) with your plan, or the [Claude API](#with-the-claude-api-pay-per-image).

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

Changed your mind? Every question has **Back**. Your answers are saved, so next time it's one key press: **Caption again with "odysseus"**. Images that already have a caption are skipped, so you can stop any time and continue later.

## Or ask your AI agent

Install the skill once, then ask in plain words, for example: *"Caption the images in ~/Desktop/odysseus for a style LoRA."* The agent asks the same questions, sets up the tool, captions the images with your local model (or by itself, for small sets), then checks the captions against the pictures and fixes mistakes. To check them it looks at some of your images, so those go to your agent's AI provider.

| Agent | Install |
|---|---|
| Claude Code | `/plugin install lora-captioner --marketplace koyuno/lora-captioner` |
| Codex, Cursor, Gemini CLI, GitHub Copilot and [many more](https://github.com/vercel-labs/skills) | `npx skills add koyuno/lora-captioner -g` |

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
| `agents.py` | Opens your AI agent (Claude Code or Antigravity CLI) with the job |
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
| `--writer local\|claude` | `local` | Who writes the captions: Ollama on this computer, or the Claude API. (Your AI agent works from the app.) |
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

`writer` is `local`, `claude-code`, `antigravity` or `claude` (the Claude API). `checker` is `none` or any of those but `local`.

## Models

Any Ollama model that can read images works; browse them on [ollama.com](https://ollama.com/search?c=vision). `qwen2.5vl:7b` is the default download (6 GB). The app lists the models you have, biggest first. Each model has its own license, so check its page before commercial use: `qwen2.5vl:7b` is Apache 2.0, while the 3B size, for example, is for non-commercial use only.

Bigger models write noticeably better captions. In our test, `qwen3.8:27b` flagged all seven captions `qwen2.5vl:7b` wrote, catching wrong shot sizes, miscounted objects and a beard described as "no facial hair". If you can run a bigger model, let it write. On models that can think before answering, thinking is turned off: in testing it made each caption about four times slower.

Having a second local model check the captions didn't pay off in testing: the same model approved its own mistakes, and a bigger one took as long as letting it write in the first place. That's why checking is done online.

## Online

An online model can write the captions, check them, or both. To check, it looks at every image again next to its caption, and fixes only what's wrong.

In our test, Claude Haiku checked the seven captions from `qwen2.5vl:7b` in 15 seconds and fixed all six mistakes we'd found: a full-body shot called a close-up, a high angle called top-down, a miscounted tool rack, a bow described as aimed, "low-poly" slipping in, and a beard described as "no facial hair". Captions from a strong model mostly got an OK or a small edit.

There are two ways: the AI agent you already use, with your plan, or the Claude API, paid per image.

### With your AI agent (Claude Code or Antigravity CLI)

Choose your agent, and when it's time, the app opens it right there in your terminal, in the captioned folder, and asks it to do the job the app wrote to `lora-captioner-job.md` there. You watch it work, then type `/exit` to come back to the app's results. The job file is removed afterwards.

| Agent | Uses | The first time in a folder |
|---|---|---|
| [Claude Code](https://claude.com/claude-code) | Your Claude plan, with the model you pick: Opus, Sonnet or Haiku | It asks whether you trust the folder. Press the down arrow to pick **Yes, I trust this folder**, then Enter (the highlighted answer is No). |
| [Antigravity CLI](https://antigravity.google) | Your Google account, with the model you pick: Gemini 4 Neon, Carbon or Hydrogen | It asks whether you trust the folder. Press Enter (**Yes, I trust this folder** is highlighted). |

- The agent writes the caption files without asking each time, and its terminal commands are turned off: it can only read and edit files.
- It uses your plan's usage. For big folders, it splits the images across subagents where it can.
- With Antigravity, Gemini 4 Hydrogen is the default: it uses the least of your plan and works on every plan, while Neon and Carbon need a paid Google AI plan. In our test, Hydrogen wrote three captions in about 40 seconds, as accurate as Neon's, which took over two minutes.
- One agent can check another's captions. In our test, Antigravity checked three captions Claude Haiku had written in Claude Code and fixed two real mistakes: pointed ears called a horn, and a second horse head left out.
- It's your own session of the agent, signed in your own way: the app never sees your sign-in, and never runs an agent in the background with your plan. (Anthropic doesn't let other apps route requests through a Claude plan; see its [rules](https://code.claude.com/docs/en/legal-and-compliance#authentication-and-credential-use).)

### With the Claude API (pay per image)

Choose **Claude API** for a run that needs no watching, or if you don't use an agent. It works on four images at a time.

| Model | Writing 100 images | Checking 100 images |
|---|---|---|
| Claude Opus 5.5 (most accurate) | about $3.60 | about $5.50 |
| Claude Sonnet 5.5 | about $1.80 | about $2.75 |
| Claude Haiku 5.5 (fastest) | about $0.09 | about $0.14 |

These are estimates from the token counts we measured; see [current prices](https://platform.claude.com/docs/en/about-claude/pricing).

It needs a Claude API sign-in, which is separate from a Claude plan:

- **Sign in:** `ant auth login` (on macOS, install it with `brew install anthropics/tap/ant`), or
- **API key:** create one at [platform.claude.com](https://platform.claude.com/keys/api-keys) and set `ANTHROPIC_API_KEY`. The app can also take a pasted key and remember it for you, readable only by you.

A key you give the app is saved in `~/.config/lora-captioner/anthropic-api-key` (on Windows, in `%APPDATA%\lora-captioner`); delete that file to forget it. The app keeps the key to itself, so Claude Code, when the app opens it, still uses your plan. If you sign in with `ant auth login` and also use Claude Code: when Claude Code's own login expires, it can use that sign-in and bill your Console account until you run `/login` in it.

Max, Ultra and Team plans include monthly API credits.

Whichever way you choose, images you caption or check online are sent to the service you use: Anthropic for Claude Code and the Claude API, Google for Antigravity. Anthropic doesn't train models on Claude API requests, and with a Claude plan it does only if your account's privacy setting allows it. Google may use what you send through Antigravity to improve its products, and people may review it, unless you change that in Antigravity's settings.

## Training with AI-Toolkit

Point the dataset in your AI-Toolkit config at the captioned folder and set `trigger_word`; AI-Toolkit replaces `[trigger]` in every caption with it. When you train FLUX.2, the app can write the config for you (**Make an AI-Toolkit config** after captioning), with sample prompts taken from your own captions. [examples/ai-toolkit-flux2-klein-9b.yaml](examples/ai-toolkit-flux2-klein-9b.yaml) is the template. It trains FLUX.2 [klein] Base 9B, which is under the [FLUX Non-Commercial License](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B), and so is a LoRA trained on it. For paid or client work, switch to the Apache 2.0 [klein] Base 4B; the template's comments say how.

With other trainers, choose your own trigger word (or pass `--trigger your_word`) so it's written into the captions directly.

## Good to know

- Read the captions before you train. The app flags captions that use words the guide says to leave out, but it can't catch every misread picture.
- Images are copied as they are, including any metadata inside them. ComfyUI, for example, saves its whole workflow and prompt in every PNG. Strip it before you share a dataset publicly.
- Only images directly inside the folder are captioned (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`). Subfolders are ignored.

## Trademarks

lora-captioner is an independent project. It isn't made, endorsed or sponsored by Anthropic, Google, Black Forest Labs, or the makers of Ollama or AI-Toolkit. Claude and Claude Code are trademarks of Anthropic, PBC, and Gemini is a trademark of Google LLC; other product names belong to their owners.

## License

[MIT](LICENSE)
