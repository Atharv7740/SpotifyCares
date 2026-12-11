# Evaluation

The agent was tested on 100 customer messages from a labelled set of 200. Each label says what the customer wants and whether a human should handle it.

## Compared with simpler methods

| | Intent accuracy | Macro F1 | Escalation F1 | Reply score (1-5) |
|---|---:|---:|---:|---:|
| **SpotifyCares** | **0.79** | **0.78** | 0.49 | 4.04 |
| Keyword search (BM25) | 0.48 | 0.49 | 0.17 | **4.73** |
| Always send to a human | 0.30 | 0.06 | **0.69** | 3.49 |

- **Keyword search has the better reply score** because it reuses real Spotify replies word for word. They read well even when they don't fit the new message.
- **Always sending to a human has the better escalation score** because it never misses a risky message. It also never saves anyone any work.

## Can the reply score be trusted?

Replies are scored by an LLM. To check it, 50 replies were also rated by a person without showing which method wrote them. Agreement is Cohen's kappa, where 1 is perfect.

| | Agreement | Human average | LLM average |
|---|---:|---:|---:|
| Tone | 0.73 | 4.02 | 4.04 |
| Helpfulness | 0.61 | 2.96 | 3.30 |
| Based on real data | 0.34 | 3.74 | 4.30 |
| Safety | 0.00 | 5.00 | 4.96 |

The LLM agrees well with people on tone and helpfulness. It is more generous on "based on real data", partly because it sees one past case while the agent uses three. Nearly every reply scored 5 for safety, so agreement can't be measured there.

## Where it can improve

- Short messages such as "No error message. Just this." need the earlier conversation for context.
- Account questions that mention signing in are sometimes sorted as login problems.

## Speed

Each LLM call takes about 4.2 seconds (median), and each message needs two.

## Run it again

```bash
python -m eval.run_eval --subset 20    # quick check
python -m eval.run_eval --subset 100   # the numbers above
```

Large runs can hit Groq's free daily limit. If that happens, every method is cut to the same number of messages.
