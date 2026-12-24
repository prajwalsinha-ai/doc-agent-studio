# doc-agent-studio

A small self-hostable document Q&A agent. Point it at your txt, md, csv or json files, and it answers questions over them with citations.

It is a lite, original take on tools like Dify, built for learning and small projects. One Python file, standard library only, no Docker, no database.

## Quick start

```bash
python3 studio.py ask "How long do I have to request a refund?"
python3 studio.py eval
python3 studio.py serve
```

Then open http://127.0.0.1:8765 and chat with the demo agent. The demo uses the sample handbook and pricing files in `examples/`.

## How it works

1. Ingest: reads txt, md, csv and json files listed in `agent.json`.
2. Chunk: splits documents into overlapping chunks.
3. Retrieve: BM25 search finds the most relevant chunks for a question.
4. Answer: with no API key, it returns the best matching sentences with citations like `[handbook.md#0]`. With a key, it sends the retrieved chunks to any OpenAI-compatible endpoint and asks the model to answer with citations.

Every answer includes the sources it used and a small step trace (retrieve, then answer), so you can see what the workflow did.

## Use your own documents

Edit `agent.json`:

```json
{
  "name": "My Support Agent",
  "system_prompt": "Answer using only the provided documents and cite sources.",
  "docs": ["docs/handbook.md", "docs/pricing.csv"],
  "top_k": 4,
  "model": "gpt-4o-mini",
  "base_url": "https://api.openai.com/v1"
}
```

For model answers, set your key in the environment. It is never stored in the config file.

```bash
export OPENAI_API_KEY=your-key-here
python3 studio.py serve
```

Any OpenAI-compatible provider works. Change `base_url` and `model` in `agent.json`.

## API

- `GET /` chat UI
- `GET /api/health` status and chunk count
- `GET /api/agent` agent name, docs and mode
- `POST /api/chat` with `{"question": "..."}` returns answer, sources and steps

## Eval

`examples/eval.json` holds sample questions with the document each answer should come from. `python3 studio.py eval` reports the retrieval hit rate. On the demo data it is 5 of 5.

Write your own cases the same way to check retrieval quality on your documents before trusting the answers.

## Tests

```bash
python3 -m pytest test_studio.py -v
```

11 tests cover chunking, csv and json ingestion, BM25 ranking, cited extractive answers, the agent workflow, eval hit rate and config round trip.

## Honest limits vs Dify

Dify is a full platform. This is not. There is no visual workflow builder, no user accounts, no plugin marketplace, no support for hundreds of model providers, and no vector database. Retrieval is BM25 keyword search, not embeddings, so it can miss paraphrases. PDF files are not read directly yet, export them to text or markdown first. It is single user and meant to run locally or on a small server you control.

What you get instead: one readable Python file you can understand end to end, zero dependencies, and a working document agent in minutes.

## License

MIT
