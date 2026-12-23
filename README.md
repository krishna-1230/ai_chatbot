# AI chatbot

A Flask chatbot backed by a small TensorFlow Keras intent model, trained on the hand-built
`intents.json` dataset (mostly Ubuntu and Linux help, plus small talk, travel and product
support questions). It picks a pre-written reply; it does not generate text.

![Chat page background](static/builtin/chat.png)

## How it works

1. The message is lowercased, tokenised and lemmatised with NLTK (WordNet).
2. It becomes a bag of words: one column per known word, weighted by how rare the word is,
   scaled to unit length.
3. A Keras network (one ReLU layer, dropout, softmax) scores every intent.
4. If the best probability is below the threshold, or no word is known, the bot says it does
   not understand. Otherwise it returns one of that intent's replies.

Accounts (hashed passwords), chats and history are stored in SQLite under `instance/`.
Every form carries a CSRF token.

## Run it

Needs Python 3.10 or newer. The trained model is in `model/`, so no training is needed.

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python nltk_download.py        # once, downloads WordNet
python main.py                 # http://127.0.0.1:5000
```

On Windows, `run_chatbot.bat` starts it once the steps above are done.

The contact form sends mail only if `GMAIL_USER` and `GMAIL_PASS` are set; copy
`.env.example` to `.env`. Without them it says the message was not sent.

This runs Flask's development server and is meant for local use. There is no rate limiting.

## Train

```bash
python train.py
```

Takes about a minute on a desktop CPU. It overwrites `model/`. Run it after editing
`intents.json`; the server refuses to start with a model that does not match the file.

### Data cleaning

The raw file has 1,523 intents and 5,907 patterns. Before training, `nlu.clean_intents`
drops replies containing unfilled slots such as `[Product Name]` (and intents left with no
reply), and merges intents that share a pattern the model could not tell apart. That leaves
1,248 intents and 5,076 patterns, about 4 per intent.

## Results

From `python train.py` (seed 42); the full numbers are in `model/metrics.json`. One pattern
per intent (where it has at least three) was held out for testing and one for validation:
2,594 train, 1,241 validation, 1,241 test. Model settings and the threshold (0.68) were
chosen on validation data.

| On 1,241 held-out patterns               | Result |
| ---------------------------------------- | ------ |
| Right intent ranked first                | 47.6%  |
| Baseline: nearest average bag of words   | 37.7%  |
| Baseline: always the most common intent  | 0.1%   |
| With the threshold: answered correctly   | 35.2%  |
| With the threshold: answered wrongly     | 17.3%  |
| With the threshold: "I don't understand" | 47.5%  |

On 30 off-topic test messages written by hand (`eval/off_topic.json`), 87% were refused.

The shipped model is then refitted on all 5,076 patterns with the same settings, so the
held-out figures describe the model trained on the split, not the shipped weights. The
shipped model refuses 80% of the same off-topic messages.

## Known limits

- **Accuracy is low.** With about two training patterns per intent in the split, the model
  gets fewer than half of unseen paraphrases right. More patterns per intent, or merging
  overlapping intents by hand, matters more than a bigger network.
- Many intents overlap ("monitor system logs" and "view system logs" are separate), which
  counts against accuracy even when the reply would be acceptable.
- The test patterns come from the same dataset and phrasing style as the training ones. Real
  users would likely do worse.
- A bag of words ignores word order and does not know synonyms or typos.
- Each message is handled on its own; there is no conversation context.
- The replies come with the dataset and have not been fact-checked, including shell commands.

## Test

```bash
pytest
```

No network or credentials needed (WordNet must already be downloaded). It checks the data
cleaning and splits, that the committed model classifies its own patterns and beats the
baselines, a small train/save/load round trip, and the web flows.

## Files

```
main.py          web app
nlu.py           cleaning, bag of words, inference
train.py         training and evaluation
storage.py       SQLite accounts and messages
mailer.py        contact form email
model/           trained model, vocabulary, metrics
eval/            off-topic messages for the threshold
templates/       pages
tests/           pytest suite
```
