# Sentiment Analysis Tool

Classify text reviews as positive, negative, or neutral. A
lexicon-based classifier scores sentiment words, boosts them with
intensifiers ("very", "extremely") and flips them with negations
("not good" reads as negative). Single reviews and whole batches
(one review per line) are supported, with an explanation of which
words drove the result. Standard library only.

## Web app

```bash
cd sentiment-analysis-tool
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 in your browser. The web app covers
everything the CLI does: classify single reviews, batch analysis,
save and delete reviews. Set the `PORT` environment variable to run
on a different port.

## Setup

```bash
cd sentiment-analysis-tool
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Requirements

- Python 3.12+
- Flask (for the web app only; see `requirements.txt`)

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests in `tests/` cover the service layer in `sentiment.py`:
positive/negative/neutral classification, negation flipping,
intensifier boosting, batch summaries, validation errors, saving,
deleting, stats and corrupted data files.

## Architecture

- `sentiment.py` — the service layer: sentiment lexicon, scoring
  with intensifiers and negations, batch analysis and review storage
  (typed functions, `SentimentError` on bad input). The `cmd_*`
  functions at the bottom are thin command-line wrappers around it.
- `app.py` — the Flask web UI: thin routes that validate HTTP input
  and call the service. No sentiment rules live in the routes.
- `templates/` + `static/` — the web pages and the shared design
  system (same layout, colors and components as the other projects).
- `reviews.json` — the data file (created on first use).

## Command line

```bash
cd sentiment-analysis-tool
python3 sentiment.py --help
```

## Commands

### Classify one review (no save)

```bash
python3 sentiment.py classify "I loved this product — amazing quality!"
python3 sentiment.py classify "Terrible service, never again."
```

### Classify and save a review

```bash
python3 sentiment.py add "The food was not good at all."
```

### Batch-classify a file (one review per line)

```bash
python3 sentiment.py batch reviews.txt
```

### List and delete saved reviews

```bash
python3 sentiment.py list
python3 sentiment.py delete 1
```

## Data

Reviews are saved in `reviews.json` in this folder, each with its
text, label, score, positive/negative words and creation date.
