#!/usr/bin/env python3
"""doc-agent-studio: a small self-hostable document Q&A agent.

Ingest txt/md/csv/json files, chunk them, retrieve with BM25, and answer
with citations. Works with no API key in extractive mode, or with any
OpenAI-compatible endpoint when a key is set. Standard library only.
"""
import argparse
import csv
import io
import json
import math
import os
import re
import sys
import urllib.request
from collections import Counter
from dataclasses import dataclass, field, asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+")
SUPPORTED = {".txt", ".md", ".csv", ".json"}


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


@dataclass
class Chunk:
    doc: str
    index: int
    text: str

    @property
    def citation(self):
        return f"[{self.doc}#{self.index}]"


@dataclass
class AgentConfig:
    name: str = "Doc Agent"
    system_prompt: str = "Answer using only the provided documents. Cite sources."
    docs: list = field(default_factory=list)
    top_k: int = 4
    chunk_size: int = 800
    overlap: int = 100
    model: str = "gpt-4o-mini"
    base_url: str = "https://api.openai.com/v1"

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def read_document(path):
    """Return plain text for txt/md/csv/json files."""
    p = Path(path)
    if p.suffix.lower() not in SUPPORTED:
        raise ValueError(f"unsupported file type: {p.suffix} (use txt, md, csv, json)")
    raw = p.read_text(encoding="utf-8", errors="replace")
    if p.suffix.lower() == ".csv":
        rows = list(csv.reader(io.StringIO(raw)))
        if not rows:
            return ""
        header = rows[0]
        lines = []
        for row in rows[1:]:
            lines.append(", ".join(f"{h}: {v}" for h, v in zip(header, row)))
        return "\n".join(lines)
    if p.suffix.lower() == ".json":
        data = json.loads(raw)
        if isinstance(data, list):
            return "\n".join(json.dumps(item, ensure_ascii=False) for item in data)
        return json.dumps(data, indent=2, ensure_ascii=False)
    return raw


def chunk_text(doc, text, size=800, overlap=100):
    """Split text into overlapping chunks, preferring paragraph breaks."""
    text = text.strip()
    if not text:
        return []
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            brk = text.rfind("\n\n", start, end)
            if brk > start + size // 2:
                end = brk
        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(doc=doc, index=len(chunks), text=piece))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


class BM25Index:
    """Small BM25 retriever over chunks. No embeddings, no dependencies."""

    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.tokens = [tokenize(c.text) for c in self.chunks]
        self.lengths = [len(t) for t in self.tokens]
        self.avg_len = sum(self.lengths) / len(self.lengths) if self.lengths else 0
        df = Counter()
        for toks in self.tokens:
            df.update(set(toks))
        n = len(self.chunks)
        self.idf = {
            term: math.log(1 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def search(self, query, top_k=4):
        terms = tokenize(query)
        if not terms or not self.chunks:
            return []
        scored = []
        for i, toks in enumerate(self.tokens):
            freq = Counter(toks)
            score = 0.0
            for term in terms:
                if term not in freq:
                    continue
                tf = freq[term]
                denom = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avg_len or 1))
                score += self.idf.get(term, 0) * tf * (self.k1 + 1) / denom
            if score > 0:
                scored.append((score, self.chunks[i]))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[:top_k]


def build_index(config, base_dir="."):
    chunks = []
    for doc in config.docs:
        path = Path(base_dir) / doc
        text = read_document(path)
        chunks.extend(chunk_text(Path(doc).name, text, config.chunk_size, config.overlap))
    return BM25Index(chunks)


def extractive_answer(question, hits):
    """No-key mode: return the most relevant sentences with citations."""
    if not hits:
        return "I could not find anything about that in the documents."
    terms = set(tokenize(question))
    picked = []
    for _score, chunk in hits:
        sentences = re.split(r"(?<=[.!?])\s+", chunk.text.replace("\n", " "))
        best = max(sentences, key=lambda s: len(terms & set(tokenize(s))), default="")
        if best.strip():
            picked.append(f"{best.strip()} {chunk.citation}")
    return " ".join(picked) if picked else "I could not find anything about that in the documents."


def llm_answer(config, question, hits, api_key):
    context = "\n\n".join(f"{c.citation} {c.text}" for _s, c in hits)
    payload = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": config.system_prompt},
            {"role": "user", "content": f"Documents:\n{context}\n\nQuestion: {question}\nCite sources like [file.md#0]."},
        ],
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        config.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode())
    return data["choices"][0]["message"]["content"].strip()


class Agent:
    """Workflow: retrieve -> answer. Each run returns a step trace."""

    def __init__(self, config, index, api_key=None):
        self.config = config
        self.index = index
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")

    def ask(self, question):
        steps = []
        hits = self.index.search(question, top_k=self.config.top_k)
        steps.append({"step": "retrieve", "hits": [c.citation for _s, c in hits]})
        if self.api_key and hits:
            answer = llm_answer(self.config, question, hits, self.api_key)
            mode = "llm"
        else:
            answer = extractive_answer(question, hits)
            mode = "extractive"
        steps.append({"step": "answer", "mode": mode})
        return {
            "agent": self.config.name,
            "question": question,
            "answer": answer,
            "sources": [
                {"citation": c.citation, "doc": c.doc, "score": round(s, 3), "text": c.text[:300]}
                for s, c in hits
            ],
            "steps": steps,
        }


def evaluate(agent, cases):
    """Hit rate: does the expected document appear in retrieved sources?"""
    results = []
    for case in cases:
        out = agent.ask(case["question"])
        docs = [s["doc"] for s in out["sources"]]
        results.append({"question": case["question"], "expected": case["expected_doc"],
                        "got": docs, "hit": case["expected_doc"] in docs})
    hits = sum(1 for r in results if r["hit"])
    return {"total": len(results), "hits": hits,
            "hit_rate": round(hits / len(results), 3) if results else 0.0, "results": results}


UI_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>doc-agent-studio</title>
<style>
:root{color-scheme:light dark}*{box-sizing:border-box}
body{font-family:system-ui,sans-serif;margin:0;background:#0d1117;color:#e6edf3}
main{max-width:760px;margin:0 auto;padding:32px 20px}
h1{font-size:28px;margin:0 0 4px}.sub{color:#8b949e;margin:0 0 24px}
#log{display:flex;flex-direction:column;gap:12px;margin-bottom:16px}
.msg{padding:12px 16px;border-radius:14px;line-height:1.5;white-space:pre-wrap}
.me{background:#1f6feb;color:#fff;align-self:flex-end;max-width:85%}
.bot{background:#161b22;border:1px solid #30363d;align-self:flex-start;max-width:92%}
.src{color:#8b949e;font-size:13px;margin-top:8px}
form{display:flex;gap:8px}input{flex:1;padding:12px 14px;border-radius:12px;
border:1px solid #30363d;background:#161b22;color:inherit;font-size:16px}
button{padding:12px 18px;border:0;border-radius:12px;background:#238636;color:#fff;font-size:16px;cursor:pointer}
</style></head><body><main>
<h1 id="name">Doc Agent</h1><p class="sub">Ask questions over your documents. Answers cite their sources.</p>
<div id="log"></div>
<form id="f"><input id="q" placeholder="Ask about your documents" autocomplete="off">
<button>Ask</button></form>
<script>
const log=document.getElementById('log');
fetch('/api/agent').then(r=>r.json()).then(a=>{document.getElementById('name').textContent=a.name});
function add(text,cls,src){const d=document.createElement('div');d.className='msg '+cls;
d.textContent=text;if(src){const s=document.createElement('div');s.className='src';
s.textContent=src;d.appendChild(s)}log.appendChild(d);window.scrollTo(0,document.body.scrollHeight)}
document.getElementById('f').onsubmit=async e=>{e.preventDefault();
const q=document.getElementById('q');const question=q.value.trim();if(!question)return;
add(question,'me');q.value='';
const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({question})});const data=await r.json();
add(data.answer||data.error,'bot',(data.sources||[]).map(s=>s.citation).join('  '))};
</script></main></body></html>"""


def make_handler(agent):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self._send(200, UI_HTML, "text/html; charset=utf-8")
            elif self.path == "/api/health":
                self._send(200, {"ok": True, "chunks": len(agent.index.chunks)})
            elif self.path == "/api/agent":
                self._send(200, {"name": agent.config.name, "docs": agent.config.docs,
                                 "mode": "llm" if agent.api_key else "extractive"})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/chat":
                return self._send(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length) or b"{}")
                question = str(payload.get("question", "")).strip()
                if not question:
                    return self._send(400, {"error": "question is required"})
                self._send(200, agent.ask(question))
            except Exception as exc:  # keep the server up on bad input
                self._send(500, {"error": str(exc)})

        def log_message(self, *args):
            pass

    return Handler


def serve(agent, host="127.0.0.1", port=8765):
    server = ThreadingHTTPServer((host, port), make_handler(agent))
    print(f"{agent.config.name} at http://{host}:{port}  (Ctrl+C to stop)")
    server.serve_forever()


def load_agent(config_path):
    config = AgentConfig.load(config_path)
    base = Path(config_path).resolve().parent
    return Agent(config, build_index(config, base))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="doc-agent-studio")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_init = sub.add_parser("init", help="write a starter agent.json")
    p_init.add_argument("--out", default="agent.json")
    p_ask = sub.add_parser("ask", help="ask one question")
    p_ask.add_argument("question")
    p_ask.add_argument("--config", default="agent.json")
    p_eval = sub.add_parser("eval", help="run hit-rate eval cases")
    p_eval.add_argument("--config", default="agent.json")
    p_eval.add_argument("--cases", default="examples/eval.json")
    p_serve = sub.add_parser("serve", help="start the local web UI")
    p_serve.add_argument("--config", default="agent.json")
    p_serve.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    if args.cmd == "init":
        AgentConfig(docs=["examples/handbook.md", "examples/pricing.csv"]).save(args.out)
        print(f"wrote {args.out}")
    elif args.cmd == "ask":
        print(json.dumps(load_agent(args.config).ask(args.question), indent=2))
    elif args.cmd == "eval":
        cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
        print(json.dumps(evaluate(load_agent(args.config), cases), indent=2))
    elif args.cmd == "serve":
        serve(load_agent(args.config), port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
