import os
import time
import numpy as np
import onnxruntime as ort
import json
import re

class SimpleBPETokenizer:
    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab = dict(data["model"]["vocab"])
        self.id_to_tok = {v: k for k, v in self.vocab.items()}
        for t in data.get("added_tokens", []):
            self.vocab[t["content"]] = t["id"]
            self.id_to_tok[t["id"]] = t["content"]
        self.merges = {}
        for rank, pair in enumerate(data["model"]["merges"]):
            key = tuple(pair) if isinstance(pair, list) else tuple(pair.split(" "))
            self.merges[key] = rank

        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.b2u = {b: chr(c) for b, c in zip(bs, cs)}
        self.u2b = {chr(c): b for b, c in zip(bs, cs)}
        self.pat = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")

    def token_to_id(self, tok):
        return self.vocab.get(tok)

    def _bpe(self, word):
        chars = list(word)
        while len(chars) > 1:
            pairs = [(self.merges.get((chars[i], chars[i+1]), float("inf")), i) for i in range(len(chars)-1)]
            best_rank, idx = min(pairs)
            if best_rank == float("inf"):
                break
            chars = chars[:idx] + [chars[idx] + chars[idx+1]] + chars[idx+2:]
        return chars

    def encode(self, text):
        ids = []
        for part in re.split(r"(<bos>|<eos>|<pad>|<unk>|<mask>)", text):
            if not part:
                continue
            if part in self.vocab:
                ids.append(self.vocab[part])
            else:
                for chunk in self.pat.findall(part):
                    mapped = "".join(self.b2u[b] for b in chunk.encode("utf-8"))
                    for sub in self._bpe(mapped):
                        ids.append(self.vocab.get(sub, self.vocab.get("<unk>", 0)))
        class Enc:
            def __init__(self, i): self.ids = i
        return Enc(ids)

    def decode(self, ids):
        special = {"<pad>", "<bos>", "<eos>", "<unk>", "<mask>"}
        raw = bytearray()
        for i in ids:
            tok = self.id_to_tok.get(i, "")
            if tok in special:
                continue
            for ch in tok:
                if ch in self.u2b:
                    raw.append(self.u2b[ch])
        return raw.decode("utf-8", errors="ignore")

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="Lyka-39M")

# Locate model & tokenizer in current directory
MODEL_PATH = "lyka-39m-int8.onnx" if os.path.exists("lyka-39m-int8.onnx") else "lyka-42m-int8.onnx"
TOKENIZER_PATH = "tokenizer.json"

print(f"Loading {MODEL_PATH}...")
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
tokenizer = SimpleBPETokenizer(TOKENIZER_PATH)
print("Lyka-39M ready!")

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 70
    temperature: float = 0.8
    top_k: int = 40
    rep_penalty: float = 1.15

@app.post("/api/generate")
def generate(req: GenerateRequest):
    t0 = time.time()
    ids = tokenizer.encode(f"<bos>{req.prompt}").ids
    eos_id = tokenizer.token_to_id("<eos>")
    generated = 0

    for _ in range(req.max_tokens):
        inp = np.array([ids[-512:]], dtype=np.int64)
        logits, _ = session.run(None, {"input_ids": inp})
        next_logits = logits[0, -1].copy()

        # Repetition penalty
        for prev_id in set(ids[-64:]):
            if next_logits[prev_id] > 0:
                next_logits[prev_id] /= req.rep_penalty
            else:
                next_logits[prev_id] *= req.rep_penalty

        next_logits /= max(req.temperature, 1e-5)
        top_idx = np.argpartition(next_logits, -req.top_k)[-req.top_k:]
        top_vals = next_logits[top_idx]
        probs = np.exp(top_vals - np.max(top_vals))
        probs /= probs.sum()

        next_id = int(np.random.choice(top_idx, p=probs))
        if next_id == eos_id:
            break
        ids.append(next_id)
        generated += 1

    elapsed = max(time.time() - t0, 1e-4)
    return {
        "text": tokenizer.decode(ids),
        "tokens": generated,
        "tok_per_sec": round(generated / elapsed, 1)
    }

HTML_UI = """<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Talk to Lyka-39M</title>
  <style>
    :root { --orange: #d97757; --black: #1a1a1a; --gray: #555; --light: #8e8e8a; --bg: #fafaf8; --border: #e6e6e1; }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { background: var(--bg); color: var(--black); font-family: Georgia, serif; line-height: 1.7; padding: 2rem 1.2rem 4rem; }
    .wrap { max-width: 640px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px solid var(--border); padding-bottom: 1rem; margin-bottom: 1.5rem; }
    h1 { font-size: 1.25rem; font-weight: 500; }
    h1 span { color: var(--orange); font-style: italic; }
    .status { font-family: monospace; font-size: 0.78rem; color: #4d8b55; }
    .thread { display: flex; flex-direction: column; gap: 1rem; min-height: 220px; margin-bottom: 1.2rem; }
    .msg { padding: 0.75rem 1rem; border-radius: 3px; font-size: 0.95rem; white-space: pre-wrap; }
    .msg.user { background: #f1f0ec; border-left: 2px solid var(--black); }
    .msg.lyka { background: #fff; border: 1px solid var(--border); border-left: 2px solid var(--orange); }
    .role { font-family: monospace; font-size: 0.7rem; text-transform: uppercase; color: var(--light); display: block; margin-bottom: 0.2rem; }
    .presets { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-bottom: 0.75rem; }
    .chip { background: none; border: 1px solid var(--border); padding: 0.25rem 0.6rem; font-family: monospace; font-size: 0.72rem; color: var(--gray); cursor: pointer; }
    .chip:hover { border-color: var(--orange); color: var(--orange); }
    .composer { border: 1px solid var(--border); background: #fff; padding: 0.75rem; }
    textarea { width: 100%; border: none; background: transparent; font-family: Georgia, serif; font-size: 0.95rem; color: var(--black); resize: vertical; }
    textarea:focus { outline: none; }
    .bar { display: flex; justify-content: space-between; align-items: center; border-top: 1px solid var(--border); padding-top: 0.6rem; margin-top: 0.5rem; font-family: monospace; font-size: 0.75rem; color: var(--gray); }
    button.btn { background: var(--black); color: var(--bg); border: none; padding: 0.45rem 1rem; font-family: monospace; cursor: pointer; }
    button.btn:hover:not(:disabled) { background: var(--orange); }
    button.btn:disabled { opacity: 0.35; cursor: not-allowed; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>lyka-39m <span>/ fastapi local</span></h1>
      <div id="status" class="status">ready (cpu)</div>
    </header>
    <div id="thread" class="thread">
      <div class="msg lyka"><span class="role">lyka</span>Give me an opening thought, a stoic reflection, or the start of a story.</div>
    </div>
    <div class="presets">
      <button class="chip" onclick="setP('When you wake up in the morning, tell yourself:')">meditations ii.1</button>
      <button class="chip" onclick="setP('You have power over your mind, not outside events.')">stoic control</button>
      <button class="chip" onclick="setP('Once upon a time, in a quiet village near the sea,')">story starter</button>
    </div>
    <div class="composer">
      <textarea id="prompt" rows="3" placeholder="Write a prompt and press Enter..." onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();send();}"></textarea>
      <div class="bar">
        <div>
          tokens <span id="tl">70</span> <input type="range" id="mt" min="15" max="160" value="70" oninput="tl.textContent=this.value">
          temp <span id="tmpl">0.8</span> <input type="range" id="tp" min="0.2" max="1.3" step="0.1" value="0.8" oninput="tmpl.textContent=this.value">
        </div>
        <div>
          <button class="chip" onclick="thread.innerHTML=''">clear</button>
          <button id="send" class="btn" onclick="send()">send</button>
        </div>
      </div>
    </div>
  </div>
  <script>
    function setP(t) { prompt.value = t; prompt.focus(); }
    function addMsg(role, txt) {
      const d = document.createElement("div"); d.className = "msg " + role;
      d.innerHTML = `<span class="role">${role}</span><span></span>`;
      d.lastChild.textContent = txt; thread.appendChild(d);
      window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
      return d.lastChild;
    }
    async function send() {
      const p = prompt.value.trim(); if (!p) return;
      prompt.value = ""; send.disabled = true; status.textContent = "thinking...";
      addMsg("user", p);
      const out = addMsg("lyka", "...");
      try {
        const res = await fetch("/api/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt: p, max_tokens: +mt.value, temperature: +tp.value })
        });
        const data = await res.json();
        out.textContent = data.text;
        status.textContent = `ready (${data.tok_per_sec} tok/s)`;
      } catch (e) {
        out.textContent = "Error: " + e.message;
        status.textContent = "error";
      }
      send.disabled = false;
    }
  </script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_UI

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
