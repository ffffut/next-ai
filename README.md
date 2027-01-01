# Next AI

Next AI is an extensible, multilingual AI project. The first milestone is a small text/code model trained from scratch with PyTorch, exposed through a browser UI and a Go CLI. Training automatically uses CUDA when available, so the same project can run on a configured cloud GPU.

This is a learning-scale character-level GRU, not a production foundation model. It only learns from the text you provide; it does not yet generate images, music, or video. Those need separate datasets, model architectures, and training jobs and can be added as later milestones.

## Requirements

- Python 3.10+
- Go 1.21+
- PyTorch 2.6+ (install the build matching your cloud GPU/CUDA environment)

## Run the web app

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python server.py
```

Open <http://127.0.0.1:8080>, paste a text/code training corpus, and train. Use a licensed dataset that you have permission to use. Training can take a while and currently runs as one synchronous job.

## Deploy the browser page

Pushing to `main` automatically deploys the contents of `web/` to GitHub Pages. In repository settings, enable Pages with **GitHub Actions** as the source.

GitHub Pages hosts the static interface only. Training and generation require the Python server, so run `python server.py` for the full app.

## Use the Go CLI

Start `server.py` in one terminal, then use another:

```sh
go run ./cmd/nextai status
go run ./cmd/nextai train --file ./training.txt --epochs 5
go run ./cmd/nextai generate --prompt "func main"
```

Set `NEXT_AI_SERVER` to use a different API URL. Model artifacts are stored locally under `artifacts/`; do not commit private training data or model files.

## Current scope

- Python: training, model inference, and local HTTP API
- Go: command-line client for training, generation, and status
- Browser: minimal UI for entering a corpus and generating continuations
- Training starts with random weights and the submitted corpus. Outputs are experimental and may be incoherent; this model does not reliably follow instructions.
