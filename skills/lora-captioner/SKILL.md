---
name: lora-captioner
description: Caption images for LoRA training. Writes a .txt caption beside each image in the style the LoRA needs (FLUX.2-style prose, plain sentences or booru tags), with a local vision model through Ollama or by looking at the images itself, then checks the captions against the pictures and fixes mistakes. Use when someone wants to caption, re-caption, check or fix the captions of a LoRA or fine-tuning image dataset, or get images ready for AI-Toolkit, kohya_ss or OneTrainer.
license: MIT
---

# LoRA captioner

Captioning should take no effort from the user. They say where the images are; you do everything else. Ask as little as you can, explain only what they need, and finish by telling them where the captions are.

## 1. Confirm the plan in one message

You need the image folder and what the LoRA is for. Count the images, then confirm in one short message with defaults the user can accept by saying "go":

> I'll caption the 48 images in `~/Desktop/odysseus` for a **style** LoRA, with FLUX-style captions that start with the `[trigger]` placeholder. Anything different?

Pick the settings from the answer:

| The LoRA is for | Guide | Instruction |
|---|---|---|
| A style (default) | `flux2` | none |
| A character or person | `flux2` | Don't describe the character's face, hair, body or other features that never change. Describe clothing, pose, expression and setting. |
| An object or product | `natural` | Always call it "the <object>" and don't describe its fixed design. |

- For SDXL anime models (Pony, Illustrious, NoobAI), use the `tags` guide with the same instruction.
- Keep the `[trigger]` placeholder: AI-Toolkit replaces it with the `trigger_word` from its config. If the user trains with something else, use their trigger word instead. A made-up token such as `0dy55eus` works better than a real word the base model already knows.

## 2. Choose who writes the captions

- **The local model**, when Ollama is installed (`ollama --version` works). Free, private, any number of images.
- **You**, when Ollama isn't installed or the user asks. Fine for up to about 40 images; say that it uses their agent usage, then go to step 4b.

## 3. Get the tool ready (local model only)

1. Find the tool folder: two levels above this skill's folder if `describe_images.py` is there, otherwise `~/lora-captioner`. If neither has it, run `git clone https://github.com/koyuno/lora-captioner ~/lora-captioner`.
2. If the tool folder has no `.venv`, set one up inside it: `python3 -m venv .venv`, then `.venv/bin/pip install -r requirements.txt`. On Windows: `py -m venv .venv`, then `.venv\Scripts\pip install -r requirements.txt`.
3. Pick the model. Use `qwen2.5vl:7b` if `ollama list` shows it. Otherwise use another installed model whose `ollama show <model>` lists `vision`, and say which. If there is none, ask before running `ollama pull qwen2.5vl:7b` (a 6 GB download).

## 4a. Caption with the local model

Run this from the tool folder (on Windows, `.venv\Scripts\python`):

```bash
.venv/bin/python describe_images.py --input "<image folder>" --output "<parent of image folder>/captioned" --model <model> --guide <guide> --instruction "<instruction>"
```

- Pass only what differs from the defaults: guide `flux2`, trigger `[trigger]`, model `qwen2.5vl:7b`. Add `--trigger "<word>"` for a real trigger word, or `--trigger=""` for none.
- If the images are already in the tool's `input/` folder, leave out `--output`.
- The result is `<parent>/captioned/<folder name>/`: every image with its `.txt` caption.
- If it says it can't reach Ollama, start it (open the Ollama app, or run `ollama serve` in the background) and run the command again.
- Images that already have a caption are skipped. To redo some, delete their `.txt` files and run the same command again.
- Big folders take a while. Run it, and keep the user posted.

## 4b. Caption the images yourself

1. Read the guide: `guides/<guide>.md` in the tool folder, or https://raw.githubusercontent.com/koyuno/lora-captioner/main/guides/<guide>.md. Follow it exactly, together with the instruction.
2. For each image, look at it and write its caption. Save `<trigger>, <caption>` (just the caption if there is no trigger) to `<parent>/captioned/<folder name>/<image name>.txt`, and copy the image next to it.
3. Keep the captions consistent: the same structure, and the same words for the same things.

## 5. Check the captions

Small models make mistakes, so check before you hand over:

1. Search the captions for the words the guide lists under "Leave out".
2. Look at the images next to their captions: all of them for up to 20 images; for bigger sets, every flagged one plus 10 spread across the set.
3. Fix what's wrong directly in the `.txt` files, keeping the trigger at the start: a wrong subject or count, invented details or actions, a wrong shot size (a full-body shot called a close-up), leave-out words.
4. If the same mistake shows up in many captions, delete those `.txt` files and run again with an `--instruction` that prevents it.

For captions you wrote yourself, step 1 is enough.

## 6. Hand over

In a few lines: where the captioned folder is, how many images, and what you fixed. Then offer one next step: "Want an AI-Toolkit config for this dataset?"

If they do, copy `examples/ai-toolkit-flux2-klein-9b.yaml` from the tool folder next to the dataset. Set `name`, `folder_path` (the captioned folder) and `trigger_word` (for `[trigger]` captions, suggest a made-up token), point `training_folder` at their AI-Toolkit output folder (ask if you don't know it), and start each sample prompt with the trigger word. FLUX.2 [klein] 9B is licensed for non-commercial use only; mention this if their plans sound commercial.
