"""Train the intent classifier and save it to model/.

    python train.py

1. Hold out one test and one validation pattern from every intent with three or more.
2. Pick the hidden layer size and epoch count on validation accuracy.
3. Pick the "I don't understand" threshold on validation data: held-out patterns that
   should be answered, and hand-written off-topic messages that should be refused.
4. Measure once on the test data, next to two baselines.
5. Refit on every pattern with the chosen settings and save that model.
"""
import argparse
import json
import os
import random
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "3")

import keras
import numpy as np
import tensorflow as tf

from nlu import (INTENTS_PATH, MODEL_DIR, ROOT, bag_of_words, build_vocabulary,
                 clean_intents, file_digest, inverse_document_frequency, read_raw_intents)

SEED = 42
HIDDEN_SIZES = (128, 256, 512)
MAX_EPOCHS = 100
PATIENCE = 8
BATCH_SIZE = 64
LEARNING_RATE = 0.003
OFF_TOPIC_PATH = ROOT / "eval" / "off_topic.json"


def split_patterns(intents, seed=SEED):
    """Return (train, validation, test) lists of (pattern, class index)."""
    rng = random.Random(seed)
    train, validation, test = [], [], []
    for label, name in enumerate(intents):
        patterns = list(intents[name]["patterns"])
        rng.shuffle(patterns)
        if len(patterns) >= 3:
            test.append((patterns.pop(), label))
            validation.append((patterns.pop(), label))
        train += [(p, label) for p in patterns]
    return train, validation, test


def vectorize(pairs, vocabulary, idf):
    return (bag_of_words([p for p, _ in pairs], vocabulary, idf),
            np.array([label for _, label in pairs]))


def build_model(n_words, n_classes, hidden):
    model = keras.Sequential([
        keras.Input(shape=(n_words,)),
        keras.layers.Dense(hidden, activation="relu"),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def fit(x, y, n_classes, hidden, epochs, validation=None):
    keras.utils.set_random_seed(SEED)
    model = build_model(x.shape[1], n_classes, hidden)
    callbacks = []
    if validation:
        callbacks.append(keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=PATIENCE, restore_best_weights=True))
    history = model.fit(x, y, epochs=epochs, batch_size=BATCH_SIZE,
                        validation_data=validation, callbacks=callbacks, verbose=0)
    return model, history.history


def predict(model, x):
    probabilities = model.predict(x, batch_size=512, verbose=0)
    best = probabilities.argmax(axis=1)
    confidence = probabilities[np.arange(len(x)), best]
    # The server never calls the model for a message with no known word.
    confidence[~x.any(axis=1)] = 0.0
    return best, confidence


def choose_threshold(correct, confidence, off_topic_confidence):
    """Maximise the mean of (in-scope answered correctly) and (off-topic refused)."""
    grid = np.round(np.arange(0.0, 1.0, 0.01), 2)
    scores = [((correct & (confidence >= t)).mean() + (off_topic_confidence < t).mean()) / 2
              for t in grid]
    return float(grid[int(np.argmax(scores))])


def nearest_centroid_accuracy(x_train, y_train, x_test, y_test, n_classes):
    """No network: pick the intent whose average training vector is most similar."""
    centroids = np.zeros((n_classes, x_train.shape[1]), dtype="float32")
    np.add.at(centroids, y_train, x_train)
    centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-9)
    return float(((x_test @ centroids.T).argmax(axis=1) == y_test).mean())


def evaluate(correct, confidence, off_topic_confidence, threshold):
    accepted = confidence >= threshold
    return {
        "top1_accuracy": float(correct.mean()),
        "answered_correctly": float((accepted & correct).mean()),
        "answered_wrongly": float((accepted & ~correct).mean()),
        "refused": float((~accepted).mean()),
        "off_topic_refused": float((off_topic_confidence < threshold).mean()),
    }


def train(intents_path=INTENTS_PATH, out_dir=MODEL_DIR, off_topic_path=OFF_TOPIC_PATH,
          hidden_sizes=HIDDEN_SIZES, max_epochs=MAX_EPOCHS):
    tf.config.experimental.enable_op_determinism()
    raw = read_raw_intents(intents_path)
    intents = clean_intents(raw)
    classes = list(intents)
    off_topic = json.loads(Path(off_topic_path).read_text(encoding="utf-8"))

    train_set, validation_set, test_set = split_patterns(intents)
    train_patterns = [p for p, _ in train_set]
    vocabulary = build_vocabulary(train_patterns)
    idf = inverse_document_frequency(train_patterns, vocabulary)
    x_train, y_train = vectorize(train_set, vocabulary, idf)
    x_val, y_val = vectorize(validation_set, vocabulary, idf)
    x_test, y_test = vectorize(test_set, vocabulary, idf)

    candidates = []
    for hidden in hidden_sizes:
        model, history = fit(x_train, y_train, len(classes), hidden, max_epochs,
                             validation=(x_val, y_val))
        best_epoch = int(np.argmax(history["val_accuracy"]))
        score = history["val_accuracy"][best_epoch]
        print(f"hidden={hidden}: validation accuracy {score:.4f} at epoch {best_epoch + 1}")
        candidates.append((score, -hidden, best_epoch + 1, model))
    _, negative_hidden, epochs, model = max(candidates, key=lambda c: c[:2])
    hidden = -negative_hidden

    def scored(x, y, off_topic_messages):
        labels, confidence = predict(model, x)
        _, off_confidence = predict(model, bag_of_words(off_topic_messages, vocabulary, idf))
        return labels == y, confidence, off_confidence

    threshold = choose_threshold(*scored(x_val, y_val, off_topic["validation"]))
    test_metrics = evaluate(*scored(x_test, y_test, off_topic["test"]), threshold)
    majority = np.bincount(y_train).argmax()

    # The shipped model also learns from the held-out patterns. Its own accuracy on
    # them would be meaningless, so the test figures above describe the split model.
    everything = [(p, i) for i, name in enumerate(classes) for p in intents[name]["patterns"]]
    all_patterns = [p for p, _ in everything]
    vocabulary = build_vocabulary(all_patterns)
    idf = inverse_document_frequency(all_patterns, vocabulary)
    x_all, y_all = vectorize(everything, vocabulary, idf)
    final, _ = fit(x_all, y_all, len(classes), hidden, epochs)
    _, shipped_off = predict(final, bag_of_words(off_topic["test"], vocabulary, idf))

    metrics = {
        "data": {
            "raw_intents": len(raw), "raw_patterns": sum(len(v["patterns"]) for v in raw.values()),
            "intents": len(classes), "patterns": len(everything), "vocabulary": len(vocabulary),
            "train": len(train_set), "validation": len(validation_set), "test": len(test_set),
            "off_topic_validation": len(off_topic["validation"]),
            "off_topic_test": len(off_topic["test"]),
        },
        "settings": {"seed": SEED, "hidden": hidden, "epochs": epochs, "threshold": threshold},
        "test": test_metrics,
        "baselines": {
            "majority_class_accuracy": float((y_test == majority).mean()),
            "nearest_centroid_accuracy": nearest_centroid_accuracy(
                x_train, y_train, x_test, y_test, len(classes)),
        },
        "shipped_model": {
            "off_topic_refused": float((shipped_off < threshold).mean()),
            "training_accuracy": float((predict(final, x_all)[0] == y_all).mean()),
        },
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Optimiser state would triple the file size and the server never needs it.
    final.compiled = False
    final.optimizer = None
    final.save(out_dir / "intent_model.keras")
    meta = {"words": list(vocabulary), "idf": [round(float(v), 6) for v in idf], "classes": classes, "threshold": threshold,
            "intents_sha256": file_digest(intents_path)}
    (out_dir / "meta.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=MODEL_DIR, help="output folder (default: model/)")
    print(json.dumps(train(out_dir=parser.parse_args().out), indent=2))
