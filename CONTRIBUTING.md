# Contributing to Hinglish Transcriber

Thanks for your interest in improving this project! It started as a personal
tool and is shared in the hope it's useful to others working with code-mixed
Hindi–English (Hinglish) audio.

## Ground rules

> [!IMPORTANT]
> **Never commit audio, transcripts, or logs.** They are private by nature and are excluded in `.gitignore`. Double-check `git status` before every commit.

- **Keep your `corrections.json` and domain prompt out of git** if they contain
  private or organization-specific jargon. Ship only generic examples.
- Be respectful and constructive in issues and pull requests.

## Development setup

```bash
# 1. Fork and clone the repo
git clone https://github.com/YOUR_USERNAME/hinglish-transcriber.git
cd hinglish-transcriber

# 2. Create a virtual environment and install the right PyTorch wheel for your
#    platform first (see the README "Installation" section), then:
pip install -r requirements.txt

# 3. Make your change on a feature branch
git checkout -b my-feature-branch
```

## What makes a good pull request

- One focused change per PR, with a clear description of *why*.
- Preserve the existing pipeline behavior unless the PR is explicitly about
  changing it (and then explain the accuracy/speed tradeoff).
- Keep the code style consistent with `transcribe.py` (readable, commented,
  standard library first).
- If you add a dependency, justify it and pin a version.

## Good first issues / ideas

See the **Roadmap** section of the README for a prioritized list of
improvements (batched inference, quantization, config file, tests, packaging,
subtitle/SRT export, and more). Picking one of those is a great way to start.

## Reporting bugs

Open an issue with: your OS, Python version, `pip freeze` output for the ML
packages, the exact command you ran, and the error (with any sensitive content
removed).
