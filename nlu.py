"""Text processing, intent data cleaning and inference shared by training and the server."""
import hashlib
import json
import random
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from nltk.stem import WordNetLemmatizer

ROOT = Path(__file__).resolve().parent
INTENTS_PATH = ROOT / "intents.json"
MODEL_DIR = ROOT / "model"
FALLBACK_REPLY = "I'm sorry, I don't understand. Could you rephrase that?"

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
# A bracketed slot such as "[Product Name]" that was never filled in. Shell tests
# ("[[ -d ]]") and apt's "[arch=amd64]" are real syntax and are kept.
_PLACEHOLDER = re.compile(r"\[(?!arch=)[A-Za-z][^\]]*\]")
_lemmatizer = WordNetLemmatizer()


@lru_cache(maxsize=50_000)
def _lemma(word):
    return _lemmatizer.lemmatize(word)


def tokenize(text):
    return [_lemma(t) for t in _TOKEN.findall(text.lower().replace("\u2019", "'"))]


def bag_of_words(texts, vocabulary, idf):
    """One row per text: words present, weighted by rarity, scaled to unit length.

    `vocabulary` maps a lemma to its column. The weighting matters here because most
    patterns share a question template ("How do I ... in Ubuntu?") and differ in a
    word or two.
    """
    rows = np.zeros((len(texts), len(vocabulary)), dtype="float32")
    for i, text in enumerate(texts):
        for token in tokenize(text):
            column = vocabulary.get(token)
            if column is not None:
                rows[i, column] = idf[column]
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)


def build_vocabulary(patterns):
    words = sorted({t for p in patterns for t in tokenize(p)})
    return {w: i for i, w in enumerate(words)}


def inverse_document_frequency(patterns, vocabulary):
    counts = np.zeros(len(vocabulary), dtype="float32")
    for pattern in patterns:
        for token in set(tokenize(pattern)):
            counts[vocabulary[token]] += 1
    return np.log((1 + len(patterns)) / (1 + counts)) + 1


def clean_intents(raw):
    """Turn the raw {name: {patterns, responses}} mapping into trainable classes.

    - A few intents call their replies "recommendations".
    - Replies with unfilled template slots are dropped, and so are intents left with none.
    - Two intents sharing a pattern with the same bag of words cannot be told apart by
      the model, so they are merged under the name that appears first.
    - Patterns with the same bag of words are kept once, so none can sit in two splits.
    """
    usable = {}
    for name, body in raw.items():
        replies = body.get("responses") or body.get("recommendations") or []
        replies = [r for r in replies if r.strip() and not _PLACEHOLDER.search(r)]
        if replies and body.get("patterns"):
            usable[name] = (body["patterns"], replies)

    parent = {name: name for name in usable}

    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    order = {name: i for i, name in enumerate(usable)}
    owner = {}
    for name, (patterns, _) in usable.items():
        for pattern in patterns:
            key = frozenset(tokenize(pattern))
            if not key:
                continue
            a, b = find(name), find(owner.setdefault(key, name))
            if a != b:
                first, second = sorted((a, b), key=order.get)
                parent[second] = first

    merged, seen = {}, set()
    for name, (patterns, replies) in usable.items():
        intent = merged.setdefault(find(name), {"patterns": [], "responses": []})
        intent["responses"] += [r for r in replies if r not in intent["responses"]]
        for pattern in patterns:
            key = frozenset(tokenize(pattern))
            if key and key not in seen:
                seen.add(key)
                intent["patterns"].append(pattern)
    return {name: body for name, body in merged.items() if body["patterns"]}


def read_raw_intents(path=INTENTS_PATH):
    groups = json.loads(Path(path).read_text(encoding="utf-8"))["intents"]
    return {name: body for group in groups for name, body in group.items()}


def load_intents(path=INTENTS_PATH):
    return clean_intents(read_raw_intents(path))


def file_digest(path):
    # Line endings differ between checkouts, so hash the text rather than the bytes.
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


@dataclass
class Reply:
    text: str
    intent: str | None
    confidence: float


class IntentBot:
    """message -> lemmas -> weighted bag of words -> Keras network -> intent -> reply."""

    def __init__(self, model, words, idf, classes, threshold, intents, rng=None):
        self.model = model
        self.vocabulary = {w: i for i, w in enumerate(words)}
        self.idf = np.asarray(idf, dtype="float32")
        self.classes = classes
        self.threshold = threshold
        self.intents = intents
        self.rng = rng or random.Random()

    @classmethod
    def load(cls, model_dir=MODEL_DIR, intents_path=INTENTS_PATH):
        import keras

        model_dir = Path(model_dir)
        try:
            meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
            model = keras.saving.load_model(model_dir / "intent_model.keras", compile=False)
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"No usable model in {model_dir}. Run: python train.py") from exc
        if meta["intents_sha256"] != file_digest(intents_path):
            raise RuntimeError("intents.json changed since training. Run: python train.py")
        return cls(model, meta["words"], meta["idf"], meta["classes"], meta["threshold"],
                   load_intents(intents_path))

    def classify(self, text):
        """Best intent and its probability; (None, 0.0) if no word is known."""
        row = bag_of_words([text], self.vocabulary, self.idf)
        if not row.any():
            return None, 0.0
        probabilities = np.asarray(self.model(row, training=False))[0]
        best = int(probabilities.argmax())
        return self.classes[best], float(probabilities[best])

    def reply(self, text):
        intent, confidence = self.classify(text)
        if intent is None or confidence < self.threshold:
            return Reply(FALLBACK_REPLY, None, confidence)
        return Reply(self.rng.choice(self.intents[intent]["responses"]), intent, confidence)
