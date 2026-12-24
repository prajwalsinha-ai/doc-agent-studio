---
name: doc-agent-studio
description: Answer questions over local txt, md, csv and json documents with citations using doc-agent-studio. Use when a user wants a small self-hosted document Q&A agent without Docker or a vector database.
---

# doc-agent-studio

## Workflow

1. Put the user's documents in a folder and list them under `docs` in `agent.json`. Supported types: txt, md, csv, json. Export PDFs to text first.
2. Check retrieval before trusting answers: write a few cases in the eval format (`question`, `expected_doc`) and run `python3 studio.py eval`.
3. Answer one question from the CLI: `python3 studio.py ask "question"`. Read the `sources` field and verify citations match the answer.
4. For a chat UI, run `python3 studio.py serve` and open http://127.0.0.1:8765.

## Modes

No API key means extractive mode: best matching sentences with citations. Setting `OPENAI_API_KEY` switches to model answers through any OpenAI-compatible endpoint configured by `base_url` and `model` in `agent.json`. Never put a key in `agent.json` or commit one.

## Limits

BM25 keyword retrieval can miss paraphrases. Single user, no accounts, no visual builder. Say so plainly instead of overselling it.
