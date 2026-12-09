"""Score next-word candidates with five bigram models."""

import argparse
import csv
from collections import Counter
from itertools import pairwise
from pathlib import Path

DEMO = (
    "we met in the park", "she sat in the room", "he lives in a city",
    "the city itself grew", "we met in the city", "she arrived in a hurry",
)
CANDIDATES = ("the", "a", "itself")
MODELS = ("MLE", "Laplace", "Lidstone", "Stupid Backoff", "Kneser–Ney")


def compare(sentences, context, candidates):
    vocab = set()
    unigrams = Counter()
    bigrams = Counter()
    for words in sentences:
        vocab.update(words)
        unigrams.update(words)
        bigrams.update(pairwise(("<s>", *words, "</s>")))
    vocab.add("</s>")
    unigrams["</s>"] = sum(
        count for (left, _), count in bigrams.items() if left == "<s>"
    )
    valid = vocab | {"<s>"}
    if context not in valid or not set(candidates) <= vocab:
        raise ValueError("Context and candidates must come from the training vocabulary")
    outgoing = Counter({right: count for (left, right), count in bigrams.items()
                        if left == context})
    total = outgoing.total()
    continuation = Counter(right for _, right in bigrams)
    discount, gamma = 0.1, 0.1
    for word in candidates:
        count = outgoing[word]
        mle = count / total if total else 0.0
        lower = continuation[word] / len(bigrams)
        values = (
            mle,
            (count + 1) / (total + len(vocab)),
            (count + gamma) / (total + gamma * len(vocab)),
            mle if count else 0.4 * unigrams[word] / unigrams.total(),
            (max(count - discount, 0) + discount * len(outgoing) * lower) / total
            if total else lower,
        )
        yield (word, *values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brown", action="store_true", help="use the Brown news training split")
    parser.add_argument("--output", type=Path, default=Path("results/demo_scores.csv"))
    args = parser.parse_args()
    sentences = [line.split() for line in DEMO]
    if args.brown:
        from nltk.corpus import brown
        cleaned = [[w.lower() for w in line if w.isalpha()]
                   for line in brown.sents(categories="news")]
        cleaned = [line for line in cleaned if len(line) >= 2]
        sentences = cleaned[:int(.8 * len(cleaned))]
    rows = list(compare(sentences, "in", CANDIDATES))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("candidate", *MODELS))
        writer.writerows((row[0], *(f"{v:.8f}" for v in row[1:])) for row in rows)
    for column, name in enumerate(MODELS, start=1):
        print(f"{name}: in -> {max(rows, key=lambda row: row[column])[0]}")
