# SpotifyCares

An AI support agent. It reads a customer's message, drafts a reply based on how Spotify answered similar messages before, and decides whether the reply is safe to send or needs a human.

**[Try the live demo](https://spotifycares.onrender.com)** (it may take up to a minute to wake up)

![A refund request: the agent drafts a reply, but the rules send it to a human](assets/demo.gif)

## What it does

1. **Understands the message.** An LLM sorts it into one of 8 types, such as login, billing, playback or refund.
2. **Finds similar cases.** It searches 40,834 past conversations between customers and Spotify support.
3. **Drafts a reply.** The LLM writes a reply from the 3 closest cases and lists which ones it used.
4. **Decides what happens next.** Fixed rules mark the reply as safe to send, or pass the message to a human and say why.

## When a human takes over

| Situation | Rule |
|---|---|
| The message is unclear or off-topic | `unknown_intent` |
| The AI isn't sure what the customer wants | `low_classifier_confidence` |
| Nothing similar was found | `no_similar_past_case` |
| It mentions refunds, legal action, fraud, hacked accounts or children | `sensitive_keyword` |
| The AI isn't confident in its reply | `low_draft_confidence` |

These are plain Python rules rather than another LLM call, so the same input always gives the same decision and every decision has a reason.

## How it works

```mermaid
flowchart LR
    A[Customer message] --> B[Classify]
    B --> C[Find 3 similar cases]
    C --> D[Draft reply]
    D --> E{Rules}
    E -->|safe| F[Ready to send]
    E -->|risky or unsure| G[Human]
    H[(40,834 past<br/>conversations)] --> C
```

- **Search:** each message becomes a 384-number embedding (MiniLM) and is matched by cosine similarity in NumPy. At this size, a vector database isn't needed.
- **Small server:** the demo computes embeddings in the visitor's browser, so the app fits in 512 MB of memory.
- **LLM calls:** responses are cached in SQLite, with tokens and response time logged for each call.

## Results

Tested on 100 real customer messages:

| | Understands the message | Macro F1 |
|---|---:|---:|
| **SpotifyCares** | **79%** | **0.78** |
| Keyword search (BM25) | 48% | 0.49 |

Reply quality, escalation and speed are in [EVALUATION.md](EVALUATION.md).

## Run it

You need Python 3.12+ and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/Atharv7740/SpotifyCares.git
cd SpotifyCares
cp .env.example .env              # add your GROQ_API_KEY
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python serve.py                   # open http://127.0.0.1:8000
```

Run the tests with `python -m pytest tests`. To rebuild the search data or rerun the evaluation, see [SETUP.md](SETUP.md).

## Project structure

```
src/      classify, retrieve, draft, decide
eval/     scoring and comparisons
data/     labelled messages and the search index
ui/       demo page
serve.py  FastAPI server
```

**Built with** Python, FastAPI, NumPy, MiniLM embeddings and GPT-OSS models on Groq.

## Credits

Conversations come from [Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter) (CC BY-NC-SA 4.0).

Built by [Atharv Tripathi](https://github.com/Atharv7740). Not affiliated with Spotify.
