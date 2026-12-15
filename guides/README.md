# Caption guides

A guide tells the captioning model how to write captions. The whole guide is sent with every image, so the model reads all of it each time.

[flux2.md](flux2.md) is the best one to copy.

## Format

```markdown
# Title

One sentence: what kind of captions these are and what they're for.

## Write

- What to describe, in order. One rule per line.

## Leave out

- A kind of word: word, word, word

## Examples

Two or three example captions, each its own paragraph.
```

## What each part does

We tested this on seven images with `qwen2.5vl:7b`. Compared with the plain request "Describe this image in detail", a guide cut style and mood words from 28 to 2 and stopped every caption from starting with "The image shows…".

| The guide had | Captions starting with the shot size | Average length |
|---|---|---|
| Write + Leave out + Examples | 7 of 7 | 65 words |
| Write + Leave out only | 7 of 7 | 49 words |
| Examples only | 3 of 7 | 20 words |

- **Write** sets the structure. The model follows these rules more than it copies the examples.
- **Examples** set the length and amount of detail.
- **Leave out** keeps words out of the captions. The app also flags any caption that still uses one, so list them after a colon: `- Art style: painterly, watercolor`.

So give your guide all three parts.

## Turn a guideline into a guide

Model makers sometimes publish captioning guidelines. Copy one into a text file, then in the app choose **Yes, I have a guideline file**. Your biggest local model rewrites it in this format, keeping its rules and example captions and dropping the rest of the web page. You see the result before it's used, and it's saved in `my-guides/` so you can edit it.

## Share a guide

Guides for other models are welcome as pull requests. Write them in your own words, and don't copy text or example captions from someone else's documentation.
