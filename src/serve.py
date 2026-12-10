"""Phase 10.3: chat with Vehem in a browser.

    .venv\\Scripts\\python.exe -m uvicorn src.serve:app --port 8000     then open http://localhost:8000

POST /chat  {"messages": [{"role": "user"|"assistant", "content": ...}, ...], "temperature": 0.7, ...}
  -> a stream of Server-Sent Events: {"text": "..."} pieces as tokens are generated, then {"done": ...}

The model only has 1,024 positions. A long chat is cut from the OLDEST turns (keeping whole turns),
so the prompt + the reply always fit. Runs on CPU fine: 110M parameters + a KV cache.
Env VEHEM_CKPT picks the checkpoint (default: the chat model checkpoints/sft/final.pt).
"""
import json
import os
import threading
import time

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from src.eval.common import device_and_threads, load_model, load_tokenizer
from src.generate import generate

CKPT = os.environ.get("VEHEM_CKPT", "checkpoints/sft/final.pt")
END = 4                                                  # <|end|>
device = device_and_threads()
model, step = load_model(CKPT, device)
tok = load_tokenizer()
lock = threading.Lock()                                  # one generation at a time (one CPU model)
app = FastAPI(title="Vehem 1.0")


class Msg(BaseModel):
    role: str
    content: str


class Req(BaseModel):
    messages: list[Msg]
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.95
    repetition_penalty: float = 1.1
    max_new: int = 300


def build_prompt(messages, max_new):
    """Chat template from Phase 9. Drop the oldest turns until prompt + reply fit in 1,024."""
    turns = [tok.encode(("<|user|>" if m.role == "user" else "<|assistant|>") + m.content + "<|end|>").ids
             for m in messages]
    budget = model.c.block_size - max_new - 2           # 2 = <|endoftext|> + <|assistant|>
    while len(turns) > 1 and sum(map(len, turns)) > budget:
        turns.pop(0)                                     # forget the oldest turn
    ids = [0] + [t for turn in turns for t in turn][-budget:] + [3]   # 0 = <|endoftext|>, 3 = <|assistant|>
    return ids, len(turns) < len(messages)


@app.get("/")
def page():
    return FileResponse(os.path.join(os.path.dirname(__file__), "chat.html"))


@app.get("/info")
def info():
    return {"model": "Vehem 1.0", "checkpoint": CKPT, "step": step, "device": device,
            "params": model.num_params(), "context": model.c.block_size}


@app.post("/chat")
def chat(r: Req):
    ids, trimmed = build_prompt(r.messages, r.max_new)

    def stream():
        with lock:
            t0, out, sent, stopped = time.time(), [], "", True
            n = 0
            for n, t in enumerate(generate(model, ids, max_new=r.max_new, temperature=r.temperature,
                                           top_k=r.top_k, top_p=r.top_p,
                                           repetition_penalty=r.repetition_penalty, stop_id=END), 1):
                out.append(t)
                # decode everything so far and send only the new part: one token can be half of a
                # multi-byte character (e.g. an emoji); decoding the whole list keeps it correct
                text = tok.decode(out)
                if not text.endswith("�"):
                    yield f"data: {json.dumps({'text': text[len(sent):]})}\n\n"
                    sent = text
            if n >= r.max_new:
                stopped = False
            dt = time.time() - t0
            yield f"data: {json.dumps({'done': True, 'tokens': n, 'seconds': round(dt, 2), 'tok_s': round(n / max(dt, 1e-6), 1), 'prompt_tokens': len(ids), 'trimmed_history': trimmed, 'stopped_by_model': stopped})}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")
