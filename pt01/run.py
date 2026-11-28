"""Биграммная модель и BPE на тексте «Войны и мира»."""
import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"
HERE = Path(__file__).resolve().parent
END = "</w>"


class Bigram:
    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def fit(self, words):
        self.counts = Counter(words)
        self.pairs = Counter(zip(words, words[1:]))
        self.vocab = sorted(self.counts)
        return self

    def prob(self, v, w):
        return (self.pairs[v, w] + self.alpha) / (
            self.counts[v] + self.alpha * len(self.vocab))

    def logprob(self, words):
        return sum(math.log(self.prob(v, w)) for v, w in zip(words, words[1:]))

    def generate(self, start, temperature, rng, length=30):
        words = [start]
        for _ in range(length - 1):
            # Общий знаменатель строки сокращается при нормировке весов.
            weights = [(self.pairs[words[-1], w] + self.alpha) ** (1 / temperature)
                       for w in self.vocab]
            words.extend(rng.choices(self.vocab, weights=weights))
        return " ".join(words)


def evaluate(words):
    cut = len(words) * 9 // 10
    val = words[cut:]
    model = Bigram().fit(words[:cut])
    perplexity = {}
    for alpha in (1, 0.1, 0.01):
        model.alpha = alpha
        perplexity[str(alpha)] = math.exp(-model.logprob(val) / (len(val) - 1))
    model.alpha = 0.01
    rng = random.Random(42)
    sentence = val[:12]
    shuffled = sentence.copy()
    rng.shuffle(shuffled)
    return dict(corpus=URL, words=len(words), train_words=cut, val_words=len(val),
                vocab_size=len(model.vocab), top20=Counter(words).most_common(20),
                perplexity=perplexity, likelihood=dict(
                    sentence=" ".join(sentence), shuffled=" ".join(shuffled),
                    alpha=model.alpha, logprob_sentence=model.logprob(sentence),
                    logprob_shuffled=model.logprob(shuffled),
                    unseen_pairs_in_sentence=sum(p not in model.pairs
                                                 for p in zip(sentence, sentence[1:]))),
                generation=[dict(temperature=t, start=s, text=model.generate(s, t, rng))
                            for t in (0.5, 1, 2) for s in ("князь", "она")])


def join_pair(parts, pair):
    result = []
    i = 0
    while i < len(parts):
        if parts[i:i+2] == pair:
            result.append(pair[0] + pair[1])
            i += 2
        else:
            result.append(parts[i])
            i += 1
    return tuple(result)


def train_merges(counts, limit):
    parts = {}
    totals = Counter()
    owners = defaultdict(set)

    def update(word, direction):
        for pair in zip(parts[word], parts[word][1:]):
            totals[pair] += direction * counts[word]
            if direction > 0:
                owners[pair].add(word)
            else:
                owners[pair].discard(word)
                if totals[pair] == 0:
                    del totals[pair]

    for word, count in counts.items():
        if count >= 3:
            parts[word] = (*word, END)
            update(word, 1)
    merges = []
    for _ in range(limit):
        # Лексикографическое правило разрешает ничьи воспроизводимо.
        highest = max(totals.values())
        pair = min(p for p, n in totals.items() if n == highest)
        merges.append(pair)
        for word in tuple(owners[pair]):
            update(word, -1)
            parts[word] = join_pair(parts[word], pair)
            update(word, 1)
    return merges


def encode(word, ranks):
    parts = (*word, END)
    while len(parts) > 1:
        candidates = (p for p in zip(parts, parts[1:]) if p in ranks)
        pair = min(candidates, key=ranks.get, default=None)
        if pair is None:
            break
        parts = join_pair(parts, pair)
    return parts


def tokenizer(words, limit):
    counts = Counter(words)
    merges = train_merges(counts, limit)
    ranks = {p: i for i, p in enumerate(merges)}
    tokens = sum(len(encode(w, ranks)) * n for w, n in counts.items())
    chars = sum(len(w) * n for w, n in counts.items())
    vocab = set("".join(counts)) | {END} | {a + b for a, b in merges}
    return dict(num_merges=len(merges), vocab_size=len(vocab), merges=merges,
                stats=dict(chars=chars, words=len(words), tokens_bpe=tokens,
                           tokens_per_word=tokens / len(words), compression_vs_chars=chars / tokens),
                examples={w: encode(w, ranks) for w in ("наполеон", "сказала", "неудовольствие")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="обучить 200 слияний вместо 1500")
    args = parser.parse_args()
    with urlopen(URL, timeout=60) as response:
        corpus = response.read().decode("utf-8-sig")
    words = re.findall(r"[а-я]+(?:-[а-я]+)*", corpus.lower().replace("ё", "е"))
    output = HERE / "artifacts"
    output.mkdir(exist_ok=True)
    for name, data in [("bigram", evaluate(words)), ("bpe", tokenizer(words, 200 if args.fast else 1500))]:
        (output / (name + ".json")).write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
