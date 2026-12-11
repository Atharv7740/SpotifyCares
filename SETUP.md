# Setup

For running the demo, the [README](README.md#run-it) is enough. This page covers rebuilding the data.

## Rebuild the search data

The processed data is already in the repo, so this is only needed if you change it.

1. Download [Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter) (about 500 MB unzipped) and save the file as `data/raw/twcs.csv`.
2. Run:

```bash
python -m src.ingest      # build the conversations
python -m src.intents     # label them with the 8 message types
python -m src.retrieve    # build the search index
```

## Check the LLM connection

```bash
python -m src.llm
```

## Run one message from the terminal

```bash
python run.py --tweet "my premium won't play any music today"
```

## Shortcuts (macOS and Linux)

| Command | What it does |
|---|---|
| `make setup` | create the environment and install packages |
| `make ui` | start the demo |
| `make test` | run the tests |
| `make eval-quick` | evaluate on 20 messages |
| `make eval` | evaluate on all labelled messages |
