import json
from pathlib import Path

ARTIFACT_PATH = Path(__file__).parent / "artifacts" / "text-model.pt"
SEQUENCE_LENGTH = 64
MAX_CORPUS_CHARACTERS = 500_000
MAX_EPOCHS = 50


class DependencyError(RuntimeError):
    pass


class ModelUnavailableError(RuntimeError):
    pass


def _torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise DependencyError(
            "PyTorch is required. Install requirements.txt with a build "
            "matching your GPU environment."
        ) from exc
    return torch, nn


def status():
    return {
        "trained": ARTIFACT_PATH.is_file(),
        "artifact": "artifacts/text-model.pt" if ARTIFACT_PATH.is_file() else None,
    }


def train(corpus, epochs=5):
    if not isinstance(corpus, str) or len(corpus.strip()) < 200:
        raise ValueError("Training text must contain at least 200 non-whitespace characters.")
    if len(corpus) > MAX_CORPUS_CHARACTERS:
        raise ValueError(f"Training text must not exceed {MAX_CORPUS_CHARACTERS} characters.")
    if not isinstance(epochs, int) or isinstance(epochs, bool) or not 1 <= epochs <= MAX_EPOCHS:
        raise ValueError(f"epochs must be an integer from 1 to {MAX_EPOCHS}.")

    torch, nn = _torch()
    chars = sorted(set(corpus))
    if len(chars) < 2:
        raise ValueError("Training text must contain at least two distinct characters.")

    class CharGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(len(chars), 64)
            self.gru = nn.GRU(64, 128, batch_first=True)
            self.output = nn.Linear(128, len(chars))

        def forward(self, tokens):
            embedded = self.embedding(tokens)
            hidden, _ = self.gru(embedded)
            return self.output(hidden)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CharGRU().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()
    char_to_id = {char: index for index, char in enumerate(chars)}
    tokens = torch.tensor([char_to_id[char] for char in corpus], dtype=torch.long)
    starts = range(0, len(tokens) - SEQUENCE_LENGTH - 1, 16)
    batches = [
        start
        for start in starts
    ]
    if not batches:
        raise ValueError(f"Training text must contain more than {SEQUENCE_LENGTH + 1} characters.")

    model.train()
    final_loss = 0.0
    for _ in range(epochs):
        epoch_loss = 0.0
        steps = 0
        for offset in range(0, len(batches), 64):
            selected = batches[offset : offset + 64]
            inputs = torch.stack([tokens[start : start + SEQUENCE_LENGTH] for start in selected]).to(device)
            targets = torch.stack([tokens[start + 1 : start + SEQUENCE_LENGTH + 1] for start in selected]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = loss_fn(logits.reshape(-1, len(chars)), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            steps += 1
        final_loss = epoch_loss / steps

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"chars": chars, "state_dict": model.cpu().state_dict()},
        ARTIFACT_PATH,
    )
    return {
        "trained": True,
        "device": str(device),
        "epochs": epochs,
        "loss": round(final_loss, 4),
        "characters": len(corpus),
    }


def generate(prompt, max_new_characters=300):
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt must be a non-empty string.")
    if not isinstance(max_new_characters, int) or isinstance(max_new_characters, bool) or not 1 <= max_new_characters <= 1000:
        raise ValueError("max_new_characters must be an integer from 1 to 1000.")
    if not ARTIFACT_PATH.is_file():
        raise ModelUnavailableError("No trained model found. Train a model first.")

    torch, nn = _torch()
    checkpoint = torch.load(ARTIFACT_PATH, map_location="cpu", weights_only=True)
    chars = checkpoint["chars"]
    char_to_id = {char: index for index, char in enumerate(chars)}

    class CharGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(len(chars), 64)
            self.gru = nn.GRU(64, 128, batch_first=True)
            self.output = nn.Linear(128, len(chars))

        def forward(self, tokens):
            hidden, _ = self.gru(self.embedding(tokens))
            return self.output(hidden)

    model = CharGRU()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    context = [char_to_id[char] for char in prompt if char in char_to_id]
    if not context:
        context = [0]
    output = list(prompt)
    with torch.no_grad():
        for _ in range(max_new_characters):
            tokens = torch.tensor([context[-SEQUENCE_LENGTH:]], dtype=torch.long)
            logits = model(tokens)[0, -1]
            probabilities = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probabilities, num_samples=1).item()
            context.append(next_id)
            output.append(chars[next_id])
    return {"text": "".join(output)}
