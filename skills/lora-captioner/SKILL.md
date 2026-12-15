---
name: lora-captioner
description: Caption images for LoRA training. Writes a .txt caption beside each image in the style the LoRA and its base model need (FLUX.2-style prose, plain sentences or booru tags, or the model maker's own guideline), with a local vision model through Ollama or by looking at the images itself, then checks the captions against the pictures and fixes mistakes. Use when someone wants to caption, re-caption, check or fix the captions of a LoRA or fine-tuning image dataset, or get images ready for AI-Toolkit, kohya_ss or OneTrainer.
license: MIT
---

# LoRA captioner

Captioning should take no effort from the user. They say where the images are; you do everything else. Ask as little as you can, explain only what they need, and finish by telling them where the captions are.

## When the lora-captioner app opened you

The app can open you (Claude Code or Antigravity CLI) in a captioned folder and ask you to do the job in `lora-captioner-job.md`, whose settings are final. Then skip steps 1 to 3 and the tool: do only the writing or checking it asks for, on the files in the current folder, exactly as written. Don't mention the steps you skipped or how this differs from the usual workflow. End with the short summary it asks for.

## 1. Ask once, with defaults

Count the images in the folder, then ask everything you still need in one short message. Skip what the user already told you; "go" accepts the defaults:

> I found 48 images in `~/Desktop/odysseus`. Before I start (say "go" to accept):
> 1. Model you're training on: **FLUX.2**?
> 2. What the LoRA should learn: **a style**? (or a character, or an object)
> 3. A captioning guideline for that model: give me a link or a file, or I'll use the **built-in guide**.
> 4. Captions start with the **`[trigger]`** placeholder?

If the user says "use my odysseus settings", skip the questions and run with `--preset odysseus` (saved settings live in `presets.toml` in the tool folder).

**The model they train on picks the guide:**

| Base model | Guide |
|---|---|
| FLUX.2, Qwen-Image, Z-Image | `flux2` |
| FLUX.1, SDXL, Wan, LTX, anything else | `natural` |
| Illustrious, NoobAI, Pony (anime) | `tags` |

**What the LoRA learns picks the instruction**, because whatever the captions leave out is what the trigger word learns:

| Learns | Instruction |
|---|---|
| A style | none |
| A character or person | Don't describe the character's face, hair, body or other features that never change. Describe clothing, pose, expression and setting. |
| An object or product | Name the main object only by what it is (for example "the bottle") and don't describe its fixed design. Describe how it is placed, what is around it and the setting. |

**Trigger:** keep `[trigger]`, which AI-Toolkit replaces with the `trigger_word` from its config. If they train with something else, use their trigger word. A made-up token such as `0dy55eus` works better than a real word the base model already knows.

## 2. A guideline from the user

If they give a link or a file, turn it into a guide before captioning:

1. Read it, and read `guides/README.md` in the tool folder for the format.
2. Write `my-guides/<name>.md` in the tool folder in that format: `## Write` (the rules, in order), `## Leave out` (`- kind of word: word, word`), `## Examples` (copy two or three of its example captions exactly, without any trigger token; write some that follow its rules if it has none). Captions need all three parts: in testing, the rules set the structure and the examples set the length.
3. Show the user the guide in a few lines, then caption with `--guide my-guides/<name>.md`.

## 3. Get the tool ready

1. Find the tool folder: two levels above this skill's folder if `describe_images.py` is there, otherwise `~/lora-captioner`. If neither has it, run `git clone https://github.com/koyuno/lora-captioner ~/lora-captioner`.
2. If the tool folder has no `.venv`, set one up inside it: `python3 -m venv .venv`, then `.venv/bin/pip install -r requirements.txt`. On Windows: `py -m venv .venv`, then `.venv\Scripts\pip install -r requirements.txt`. It needs Python 3.11 or newer.
3. Choose who writes the captions:
   - **A local model**, when Ollama is installed (`ollama --version` works). Free, private, any number of images. Use the biggest installed model whose `ollama show <model>` lists `vision`: in testing, bigger models made far fewer mistakes. If there is none, ask before running `ollama pull qwen2.5vl:7b` (a 6 GB download).
   - **You**, when Ollama isn't installed or the user asks. Fine for up to about 40 images; say that it uses their agent usage, then go to step 4b.
   - **Claude through the Claude API**, when the user asks for it and has a Claude API sign-in (`ant auth login`) or `ANTHROPIC_API_KEY`. Add `--writer claude` to the command in step 4a: Claude Opus 5.5 by default, or `--model claude-haiku-5-5` to keep it cheap (about $0.09 per 100 images). A Claude Pro or Max plan can't be used for this; it has to be the API.

## 4a. Caption with the local model

Run this from the tool folder (on Windows, `.venv\Scripts\python`):

```bash
.venv/bin/python describe_images.py --input "<image folder>" --model <model> --guide <guide> --instruction "<instruction>"
```

- Pass only what differs from the defaults: guide `flux2`, trigger `[trigger]`, model `qwen2.5vl:7b`. Add `--trigger "<word>"` for a real trigger word, or `--trigger=""` for none.
- The result is `<image folder>_captioned`, next to the images: every image with its `.txt` caption.
- At the end it lists captions that use words the guide says to leave out. Start your check (step 5) with those.
- If it says it can't reach Ollama, start it (open the Ollama app, or run `ollama serve` in the background) and run the command again.
- Images that already have a caption are skipped. To redo some, delete their `.txt` files and run the same command again.
- Big folders take a while. Run it, and keep the user posted.

## 4b. Caption the images yourself

1. Read the guide: `guides/<guide>.md` in the tool folder, or https://raw.githubusercontent.com/koyuno/lora-captioner/main/guides/<guide>.md. Follow it exactly, together with the instruction.
2. For each image, look at it and write its caption. Save `<trigger>, <caption>` (just the caption if there is no trigger) to `<image folder>_captioned/<image name>.txt`, and copy the image next to it.
3. Keep the captions consistent: the same structure, and the same words for the same things.

## 5. Check the captions

Small models make mistakes, and the same model checking its own work misses them. You are the second pair of eyes. (For big sets, the tool can also have Claude check every caption through the Claude API: add `--checker claude --check-model claude-haiku-5-5` to the command, which costs about $0.14 per 100 images.)

1. Start with the captions the tool flagged for leave-out words.
2. Look at the images next to their captions: all of them for up to 20 images; for bigger sets, every flagged one plus 10 spread across the set.
3. Fix what's wrong directly in the `.txt` files, keeping the trigger at the start: a wrong subject or count, invented details or actions, a wrong shot size (a full-body shot called a close-up), leave-out words.
4. If the same mistake shows up in many captions, delete those `.txt` files and run again with an `--instruction` that prevents it.

For captions you wrote yourself, step 1 is enough.

## 6. Hand over

In a few lines: where the captioned folder is, how many images, and what you fixed. Offer to save the settings to `presets.toml` (fields: folder, base_model, learns, guide, instruction, writer, model, checker, check_model, trigger) so the app and `--preset` can reuse them. Then offer one next step: "Want an AI-Toolkit config for this dataset?"

If they do, copy `examples/ai-toolkit-flux2-klein-9b.yaml` from the tool folder next to the dataset. Set `name`, `folder_path` (the captioned folder) and `trigger_word` (for `[trigger]` captions, suggest a made-up token), point `training_folder` at their AI-Toolkit output folder (ask if you don't know it), and replace the sample prompts with the first sentence of a few of their captions. FLUX.2 [klein] 9B is under the FLUX Non-Commercial License, and so is a LoRA trained on it; Black Forest Labs says paid or client work needs its commercial license. If their plans sound commercial, say so and offer the Apache 2.0 [klein] Base 4B instead (`name_or_path: "black-forest-labs/FLUX.2-klein-base-4B"`, `arch: "flux2_klein_4b"`).
