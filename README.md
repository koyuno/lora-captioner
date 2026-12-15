# lora-captioner

Caption LoRA training images with a vision model that runs on your own computer through [Ollama](https://ollama.com).

Put a folder of images in `input/`, run one command, and get the same images in `output/` with a `.txt` caption beside each one. That's the dataset format [AI-Toolkit](https://github.com/ostris/ai-toolkit), kohya_ss, OneTrainer and most other LoRA trainers read.

![Six images in six different styles, each with the caption lora-captioner wrote for it](docs/showcase.jpg)

*Captions written by `qwen3.8:27b` with the default `flux2` guide.*

## Features

- **Runs locally.** From the command line, your images never leave your machine, and there's nothing to pay for.
- **Caption guides.** Built-in guides for FLUX.2-style dense captions, short natural language and booru tags, or write your own in plain Markdown.
- **Extra instructions** from the command line, such as `--instruction "Don't describe the character's face"`.
- **Trigger word placeholder.** Captions start with `[trigger]`, which AI-Toolkit swaps for your trigger word when it trains.
- **Resumable.** Images that already have a caption are skipped, so you can stop and start again any time.

## Easiest: ask your AI agent

Install the skill once, then ask in plain words, for example: *"Caption the images in ~/Desktop/odysseus for a style LoRA."* The agent sets up the tool, captions the images with your local model (or by itself, for small sets), checks the captions against the pictures and fixes mistakes. To check them, it looks at some of your images, so those go to your agent's AI provider.

| Agent | Install |
|---|---|
| Claude Code | `/plugin install lora-captioner --marketplace koyuno/lora-captioner` |
| Codex, Cursor, Gemini CLI, GitHub Copilot and [many more](https://github.com/vercel-labs/skills) | `npx skills add koyuno/lora-captioner -g` |

## Quick start (command line)

You need Python 3.10 or newer and [Ollama](https://ollama.com/download).

```bash
git clone https://github.com/koyuno/lora-captioner.git
cd lora-captioner
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen2.5vl:7b
```

Put each dataset in its own folder inside `input/`, then run:

```bash
python describe_images.py
```

```text
input/                  output/
└── my_style/           └── my_style/
    ├── 001.png             ├── 001.png
    └── 002.jpg             ├── 001.txt
                            ├── 002.jpg
                            └── 002.txt
```

## Caption guides

A guide tells the model how to write captions. Choose one with `--guide`:

| Guide | What you get | Good for |
|---|---|---|
| `flux2` (default) | One dense, literal paragraph: shot size and angle, subject, pose, face details, setting. No style words. | Style LoRAs for FLUX.2, and other models that read long natural-language prompts |
| `natural` | Two to four plain sentences | Most natural-language models: FLUX, Qwen-Image, SD 3.5, Wan |
| `tags` | Comma-separated booru tags | SDXL anime models: Pony, Illustrious, NoobAI |

The `flux2` guide follows the method Black Forest Labs describes in its [FLUX.2 [klein] style-training example](https://docs.bfl.ai/flux_2/flux2_klein_training_example): describe only what is in the image and leave the style out, so the trigger word learns it.

### Write your own guide

A guide is a Markdown or text file of instructions for the model. Copy one from [`guides/`](guides), change it, and pass its path:

```bash
python describe_images.py --guide my_guide.md
```

You can also paste a model maker's captioning guidelines into a file and use that.

### Add instructions on the fly

`--instruction` adds directions on top of the guide. When the two disagree, the instruction wins.

```bash
# Character LoRA: leave the character's fixed look to the trigger word
python describe_images.py --instruction "Don't describe the character's face, hair or body. Describe clothing, pose and background."

# Object LoRA
python describe_images.py --guide natural --instruction "Always call the product 'the bottle' and don't describe its label."
```

## Options

| Option | Default | What it does |
|---|---|---|
| `--input DIR` | `input/` | Folder that holds your dataset folders, or a single folder of images |
| `--output DIR` | `output/` | Where captioned datasets are written |
| `--dataset NAME` | all | Caption only this folder inside `--input` |
| `--model NAME` | `qwen2.5vl:7b` | Any Ollama model that can read images |
| `--guide NAME_OR_FILE` | `flux2` | A built-in guide name, or the path to your own |
| `--instruction TEXT` | none | Extra directions for the model |
| `--trigger TEXT` | `[trigger]` | Put before every caption, followed by `, `. Use `--trigger=""` for none |
| `--overwrite` | off | Write new captions even where a `.txt` already exists |

If Ollama runs on another computer, set `OLLAMA_HOST`, for example `OLLAMA_HOST=http://192.168.1.20:11434`.

### Models

Any Ollama model with vision works; browse them on [ollama.com](https://ollama.com/search?c=vision). `qwen2.5vl:7b` is the default and a 6 GB download. If you have more memory, try a newer or larger model such as `qwen3-vl:8b` or `qwen3.8:27b`. On models that can think before answering, thinking is turned off: in testing it made each caption about four times slower.

## Training with AI-Toolkit

Point the dataset in your AI-Toolkit config at the output folder and set `trigger_word`. AI-Toolkit replaces `[trigger]` in every caption with it. [examples/ai-toolkit-flux2-klein-9b.yaml](examples/ai-toolkit-flux2-klein-9b.yaml) is a complete config for a FLUX.2 [klein] 9B style LoRA.

With other trainers, pass `--trigger your_word` to write the trigger word into the captions directly.

## Good to know

- Read the captions before you train. Vision models still slip in the odd style word or misread a subject.
- Images are copied as they are, including any metadata inside them. ComfyUI, for example, saves its whole workflow and prompt in every PNG. Strip it before you share a dataset publicly.
- Only images directly inside each dataset folder are captioned (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`). Subfolders are ignored.

## License

[MIT](LICENSE)
