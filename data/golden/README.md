# Labelled messages

`golden_set.jsonl` has 200 real customer messages, labelled and sampled across the 8 message types.

| Field | Meaning |
|---|---|
| `customer_text` | the customer's message |
| `gold_intent` | what the customer wants |
| `should_escalate` | whether a human should handle it |
| `escalation_reason_if_yes` | why |
| `gold_reply_key_points` | what a good reply should cover |
| `notes` | reasoning for unclear cases |

A message is marked for a human if it mentions refunds, legal action or hacking, needs account access, shares personal details, isn't in English, or comes from a customer who already tried the usual fixes.
