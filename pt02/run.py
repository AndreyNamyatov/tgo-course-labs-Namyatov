"""Обучение небольшого причинного трансформера на «Войне и мире»."""
import argparse
import csv
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"
END = "</w>"
PROMPT = "князь андрей"
SEED = 42


def words_from(text):
    return re.findall(r"[а-я]+(?:-[а-я]+)*", text.lower().replace("ё", "е"))


class BPE:
    def __init__(self, path):
        merges = json.loads(path.read_text(encoding="utf-8"))["merges"]
        self.ranks = {}
        vocab = set("абвгдежзийклмнопрстуфхцчшщъыьэюя-") | {END}
        for rank, (left, right) in enumerate(merges):
            self.ranks.setdefault((left, right), rank)
            vocab.add(left + right)
        self.merges = len(merges)
        self.symbols = sorted(vocab)
        self.ids = {symbol: i for i, symbol in enumerate(self.symbols)}
        self.cache = {}

    def encode_word(self, word):
        if word in self.cache:
            return self.cache[word]
        parts = list(word) + [END]
        while True:
            candidates = ((self.ranks[pair], i)
                          for i, pair in enumerate(zip(parts, parts[1:]))
                          if pair in self.ranks)
            best = min(candidates, default=None)
            if best is None:
                break
            _, i = best
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        ids = [self.ids[part] for part in parts]
        self.cache[word] = ids
        return ids

    def encode(self, words):
        return [token for word in words for token in self.encode_word(word)]

    def decode(self, ids):
        return "".join(self.symbols[i] for i in ids).replace(END, " ").strip()


class CausalAttention(nn.Module):
    def __init__(self, width, heads, context):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.register_buffer("future", torch.ones(context, context, dtype=torch.bool).triu(1))

    def forward(self, x):
        batch, length, width = x.shape
        shape = (batch, length, self.heads, self.head_width)
        q = self.query(x).reshape(shape).transpose(1, 2)
        k = self.key(x).reshape(shape).transpose(1, 2)
        v = self.value(x).reshape(shape).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_width)
        scores = scores.masked_fill(self.future[:length, :length], float("-inf"))
        mixed = (F.softmax(scores, dim=-1) @ v).transpose(1, 2)
        return self.output(mixed.reshape(batch, length, width))


class Block(nn.Module):
    def __init__(self, width, heads, context, d_ff):
        super().__init__()
        self.attn_norm = nn.LayerNorm(width)
        self.attention = CausalAttention(width, heads, context)
        self.ff_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(nn.Linear(width, d_ff), nn.GELU(), nn.Linear(d_ff, width))

    def forward(self, x):
        x = x + self.attention(self.attn_norm(x))
        return x + self.feedforward(self.ff_norm(x))


class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, context):
        super().__init__()
        self.context = context
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.position = nn.Embedding(context, d_model)
        self.blocks = nn.Sequential(*(Block(d_model, n_heads, context, d_ff)
                                      for _ in range(n_layers)))
        self.norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size)
        nn.init.normal_(self.output.weight, std=0.02)
        nn.init.zeros_(self.output.bias)

    def forward(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.embedding(ids) + self.position(positions)
        return self.output(self.norm(self.blocks(x)))


class Generator:
    def __init__(self, model, bpe, device):
        self.model = model
        self.bpe = bpe
        self.device = device
        self.rng = torch.Generator(device=device).manual_seed(SEED + 2)

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens, temperature=1.0, top_p=None):
        ids = self.bpe.encode(words_from(prompt))
        prompt_length = len(ids)
        if not ids:
            raise ValueError("Затравка должна содержать русское слово")
        for _ in range(max_new_tokens):
            window = torch.tensor([ids[-self.model.context:]], device=self.device)
            logits = self.model(window)[0, -1]
            if temperature == 0:
                token = logits.argmax()
            elif top_p is None:
                token = torch.multinomial(F.softmax(logits / temperature, dim=-1), 1,
                                          generator=self.rng)
            else:
                sorted_logits, order = (logits / temperature).sort(descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                # Оставляем и токен, на котором накопленная масса достигла p.
                keep = probs.cumsum(0) - probs < top_p
                selected = torch.multinomial(probs.masked_fill(~keep, 0), 1, generator=self.rng)
                token = order[selected]
            ids.append(token.item())
        return self.bpe.decode(ids), ids[prompt_length:]


def first_repeat(ids):
    seen = set()
    for i in range(len(ids) - 3):
        group = tuple(ids[i:i + 4])
        if group in seen:
            return i
        seen.add(group)
    return None


def windows(stream, starts, context):
    offsets = torch.arange(context + 1, device=stream.device)
    batch = stream[starts[:, None] + offsets]
    return batch[:, :-1], batch[:, 1:]


def window_loss(model, batch):
    x, y = batch
    logits = model(x)
    return F.cross_entropy(logits.flatten(0, 1), y.reshape(-1))


def train(model, generator, train_ids, val_ids, config, fast):
    context = model.context
    device = train_ids.device
    sampling = torch.Generator(device=device).manual_seed(SEED + 1)
    val_starts = torch.linspace(0, len(val_ids) - context - 1, 20, device=device).long()
    val_batch = windows(val_ids, val_starts, context)

    def train_batch():
        starts = torch.randint(len(train_ids) - context, (config["batch"],),
                               generator=sampling, device=device)
        return windows(train_ids, starts, context)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                                  fused=device.type == "cuda")
    curve, samples = [], []
    total_steps = config["steps"]
    sample_steps = {0, 50, 100, total_steps} if fast else {0, 100, 500, total_steps}
    interval = 25 if fast else 100
    started = perf_counter()

    @torch.no_grad()
    def record(step, train_loss):
        model.eval()
        val_loss = window_loss(model, val_batch).item()
        curve.append((step, train_loss, val_loss))
        print(f"Шаг {step:4d}/{total_steps}: train {train_loss:.4f}, val {val_loss:.4f}",
              flush=True)
        if step in sample_steps:
            text, _ = generator.generate(PROMPT, 60, 0.8)
            samples.append(dict(step=step, text=text))
        model.train()

    with torch.no_grad():
        record(0, window_loss(model, train_batch()).item())
    interval_loss = torch.zeros((), device=device)
    for step in range(1, total_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = window_loss(model, train_batch())
        loss.backward()
        optimizer.step()
        interval_loss += loss.detach()
        if step % interval == 0:
            record(step, interval_loss.item() / interval)
            interval_loss.zero_()
    config["train_minutes"] = (perf_counter() - started) / 60
    return curve, dict(prompt=PROMPT, temperature=0.8, samples=samples)


@torch.inference_mode()
def evaluate(model, bpe, train_words, val_words, device):
    counts = Counter(train_words)
    pairs = Counter(zip(train_words, train_words[1:]))
    alpha = 0.01
    bigram = sum(math.log(counts[a] + alpha * len(counts)) - math.log(pairs[a, b] + alpha)
                 for a, b in zip(val_words, val_words[1:]))

    ids = torch.tensor(bpe.encode(val_words), device=device)
    tiny = 0.0
    # Для каждой цели берём до context предыдущих токенов без доступа к будущему.
    warmup = min(model.context, len(ids) - 1)
    logits = model(ids[:warmup][None])[0]
    tiny += F.cross_entropy(logits, ids[1:warmup + 1], reduction="sum").item()
    offsets = torch.arange(model.context, device=device)
    for start in range(warmup + 1, len(ids), 32):
        targets = torch.arange(start, min(start + 32, len(ids)), device=device)
        context = ids[targets[:, None] - model.context + offsets]
        logits = model(context)[:, -1]
        tiny += F.cross_entropy(logits, ids[targets], reduction="sum").item()

    def stats(tokens, nats):
        per_word = nats / len(val_words)
        return dict(tokens=tokens, nats_total=nats, nats_per_word=per_word,
                    ppl_per_word=math.exp(per_word))

    return dict(words=len(val_words), bigram=dict(alpha=alpha, **stats(len(val_words) - 1, bigram)),
                tiny=stats(len(ids) - 1, tiny))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="200 шагов для проверки")
    parser.add_argument("--bpe", type=Path, default=Path("../pt01/artifacts/bpe.json"))
    args = parser.parse_args()
    bpe = BPE(HERE / args.bpe)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"Устройство: {device}. Скачивание корпуса.", flush=True)
    with urlopen(URL, timeout=60) as response:
        words = words_from(response.read().decode("utf-8-sig"))
    cut = len(words) * 9 // 10
    train_words, val_words = words[:cut], words[cut:]
    train_ids = torch.tensor(bpe.encode(train_words), device=device)
    val_ids = torch.tensor(bpe.encode(val_words), device=device)
    shape = dict(vocab_size=len(bpe.symbols), d_model=128, n_layers=4, n_heads=4,
                 d_ff=512, context=128)
    model = Decoder(**shape).to(device)
    config = dict(**shape, n_params=sum(p.numel() for p in model.parameters()),
                  steps=200 if args.fast else 2000, batch=16 if args.fast else 32,
                  lr=0.001, seed=SEED, train_tokens=len(train_ids), val_tokens=len(val_ids),
                  bpe_merges=bpe.merges, device=str(device))
    generator = Generator(model, bpe, device)
    curve, samples = train(model, generator, train_ids, val_ids, config, args.fast)
    model.eval()
    max_new = 40 if args.fast else 80
    runs = []
    for name, temperature, top_p in (("greedy", 0.0, None), ("t0.7", 0.7, None),
                                     ("t1.5", 1.5, None), ("top_p0.9", 1.0, 0.9)):
        text, ids = generator.generate(PROMPT, max_new, temperature, top_p)
        run = dict(name=name, temperature=temperature, top_p=top_p, text=text,
                   ids=ids, n_tokens=len(ids))
        if name == "greedy":
            run["loop_start"] = first_repeat(ids)
        runs.append(run)
    generation = dict(model="tiny", prompt=PROMPT, max_new_tokens=max_new, runs=runs)
    evaluation = evaluate(model, bpe, train_words, val_words[:300 if args.fast else 2000], device)
    output = HERE / "artifacts"
    output.mkdir(exist_ok=True)
    for name, data in [("tiny_config", config), ("samples", samples),
                       ("generation", generation), ("eval", evaluation)]:
        (output / (name + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "train_curve.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("step", "train_loss", "val_loss"))
        writer.writerows(curve)
    print(f"Результаты сохранены в {output}", flush=True)


if __name__ == "__main__":
    main()
