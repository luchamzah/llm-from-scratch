#!/usr/bin/env python3
"""A small character-level language model implemented with only the standard library.

This is an educational bigram model: it counts how often each character follows
another character, applies Laplace smoothing, and uses those probabilities to
generate text.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable


DEFAULT_TEXT = (
    "from scratch i build a small language model\n"
    "characters become tokens and tokens become text\n"
    "patterns grow from counts and probabilities\n"
)


class CharacterBigramLM:
    """A character-level bigram language model."""

    def __init__(self, smoothing: float = 0.1) -> None:
        if smoothing < 0:
            raise ValueError("smoothing must be non-negative")

        self.smoothing = smoothing
        self.counts: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.vocabulary: set[str] = set()

    def train(self, text: str) -> None:
        if not text:
            raise ValueError("training text cannot be empty")

        self.vocabulary.update(text)
        for current, following in zip(text, text[1:]):
            self.counts[current][following] += 1

    def probability(self, current: str, following: str) -> float:
        if not self.vocabulary:
            raise RuntimeError("train the model before predicting")
        if following not in self.vocabulary:
            return 0.0

        counts = self.counts[current]
        total = sum(counts.values())
        vocabulary_size = len(self.vocabulary)
        denominator = total + self.smoothing * vocabulary_size
        if denominator == 0:
            return 1.0 / vocabulary_size
        return (counts[following] + self.smoothing) / denominator

    def generate(
        self,
        length: int,
        start: str = "",
        temperature: float = 1.0,
        seed: int | None = None,
    ) -> str:
        if length < 0:
            raise ValueError("length must be non-negative")
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        if not self.vocabulary:
            raise RuntimeError("train the model before generating")

        rng = random.Random(seed)
        output = list(start)

        if not output:
            output.append(rng.choice(sorted(self.vocabulary)))
        elif output[-1] not in self.vocabulary:
            output.append(rng.choice(sorted(self.vocabulary)))

        while len(output) < length:
            current = output[-1]
            characters = sorted(self.vocabulary)
            weights = []
            for character in characters:
                probability = self.probability(current, character)
                if probability > 0:
                    weights.append((character, probability ** (1.0 / temperature)))

            total_weight = sum(weight for _, weight in weights)
            if total_weight == 0:
                break

            threshold = rng.random() * total_weight
            cumulative = 0.0
            chosen = weights[-1][0]
            for character, weight in weights:
                cumulative += weight
                if threshold <= cumulative:
                    chosen = character
                    break
            output.append(chosen)

        return "".join(output)

    def perplexity(self, text: str) -> float:
        if not text or len(text) < 2:
            raise ValueError("text needs at least two characters")

        log_probability = 0.0
        for current, following in zip(text, text[1:]):
            probability = self.probability(current, following)
            if probability == 0:
                return math.inf
            log_probability += math.log(probability)

        return math.exp(-log_probability / (len(text) - 1))

    def save(self, path: str | Path) -> None:
        serializable_counts = {
            current: dict(following_counts)
            for current, following_counts in self.counts.items()
        }
        data = {
            "smoothing": self.smoothing,
            "vocabulary": sorted(self.vocabulary),
            "counts": serializable_counts,
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharacterBigramLM":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(smoothing=data["smoothing"])
        model.vocabulary = set(data["vocabulary"])
        model.counts = defaultdict(
            lambda: defaultdict(int),
            {
                current: defaultdict(int, following_counts)
                for current, following_counts in data["counts"].items()
            },
        )
        return model


def read_training_text(args: argparse.Namespace) -> str:
    if args.file:
        return Path(args.file).read_text(encoding="utf-8")
    if args.text:
        return args.text
    return DEFAULT_TEXT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and sample a small character-level bigram language model."
    )
    parser.add_argument(
        "--file",
        type=str,
        help="UTF-8 text file used for training",
    )
    parser.add_argument(
        "--text",
        type=str,
        help="Training text supplied directly",
    )
    parser.add_argument("--length", type=int, default=200, help="characters to generate")
    parser.add_argument("--start", type=str, default="", help="starting text")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoothing", type=float, default=0.1)
    parser.add_argument("--save", type=str, help="save the trained model as JSON")
    parser.add_argument("--load", type=str, help="load a previously saved model")
    parser.add_argument(
        "--perplexity",
        type=str,
        help="calculate perplexity for this text instead of generating",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        if args.load:
            model = CharacterBigramLM.load(args.load)
        else:
            model = CharacterBigramLM(smoothing=args.smoothing)
            model.train(read_training_text(args))

        if args.save:
            model.save(args.save)

        if args.perplexity is not None:
            print(f"Perplexity: {model.perplexity(args.perplexity):.4f}")
        else:
            print(
                model.generate(
                    length=args.length,
                    start=args.start,
                    temperature=args.temperature,
                    seed=args.seed,
                )
            )
    except (OSError, ValueError, json.JSONDecodeError, RuntimeError, KeyError) as error:
        build_parser().error(str(error))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
