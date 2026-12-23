import json

import pytest

from nlu import (FALLBACK_REPLY, INTENTS_PATH, ROOT, IntentBot, clean_intents, load_intents,
                 tokenize)
from train import choose_threshold, split_patterns, train


def test_tokenize_lemmatises():
    assert tokenize("How do I copy FILES?") == ["how", "do", "i", "copy", "file"]


def test_cleaning():
    cleaned = clean_intents({
        "a": {"patterns": ["Copy a file", "copy a FILE!"], "responses": ["Use cp."]},
        "a_again": {"patterns": ["copy a file", "duplicate a file"], "responses": ["cp a b"]},
        "phone": {"patterns": ["cheap phone"], "recommendations": ["Here are some."]},
        "slot": {"patterns": ["free trial"], "responses": ["Try [Product Name] now."]},
        "shell": {"patterns": ["test a dir"], "responses": ["Use [[ -d x ]]."]},
    })
    assert set(cleaned) == {"a", "phone", "shell"}
    assert cleaned["a"] == {"patterns": ["Copy a file", "duplicate a file"],
                            "responses": ["Use cp.", "cp a b"]}


def test_splits_share_no_pattern():
    intents = load_intents()
    train_set, validation_set, test_set = split_patterns(intents)
    keys = [{frozenset(tokenize(p)) for p, _ in part}
            for part in (train_set, validation_set, test_set)]
    assert not keys[0] & keys[1] and not keys[0] & keys[2] and not keys[1] & keys[2]
    assert {label for _, label in train_set} == set(range(len(intents)))


def test_threshold_separates_in_scope_from_off_topic():
    import numpy as np
    threshold = choose_threshold(np.array([True, True]), np.array([0.9, 0.8]), np.array([0.3, 0.2]))
    assert 0.3 < threshold <= 0.8


def test_committed_model_beats_baselines():
    metrics = json.loads((ROOT / "model" / "metrics.json").read_text(encoding="utf-8"))
    test, baselines = metrics["test"], metrics["baselines"]
    assert test["top1_accuracy"] > 50 * baselines["majority_class_accuracy"]
    assert test["top1_accuracy"] > baselines["nearest_centroid_accuracy"]


def test_committed_model_classifies_its_patterns(bot):
    # Fails if the saved weights, vocabulary or class list are out of step with each other.
    pairs = [(p, name) for name, body in bot.intents.items() for p in body["patterns"]][::20]
    correct = sum(bot.classify(p)[0] == name for p, name in pairs)
    assert correct / len(pairs) > 0.7


def test_replies_come_from_the_predicted_intent(bot):
    reply = bot.reply("Hello")
    assert reply.intent == "greeting"
    assert reply.text in bot.intents["greeting"]["responses"]


@pytest.mark.parametrize("message", ["qwzx vbnmp", "", "!!! ???"])
def test_unknown_words_get_the_fallback(bot, message):
    assert bot.reply(message).text == FALLBACK_REPLY


def test_missing_model_says_how_to_fix_it(tmp_path):
    with pytest.raises(RuntimeError, match="python train.py"):
        IntentBot.load(tmp_path)


def test_train_save_load_round_trip(tmp_path):
    topics = ["greeting", "goodbye", "thanks"]
    raw = json.loads(INTENTS_PATH.read_text(encoding="utf-8"))["intents"][0]
    small = tmp_path / "intents.json"
    small.write_text(json.dumps({"intents": [{t: raw[t] for t in topics}]}), encoding="utf-8")
    off_topic = tmp_path / "off.json"
    off_topic.write_text('{"validation": ["qqq"], "test": ["zzz"]}', encoding="utf-8")

    train(small, tmp_path / "model", off_topic, hidden_sizes=(16,), max_epochs=30)
    bot = IntentBot.load(tmp_path / "model", small)
    assert bot.classes == topics
    assert bot.classify(raw["thanks"]["patterns"][0])[0] in topics

    small.write_text(small.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed since training"):
        IntentBot.load(tmp_path / "model", small)
