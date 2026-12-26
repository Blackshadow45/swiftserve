import torch, threading, queue, time
from typing import List
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer

model_name = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map={"": 0})

app = FastAPI()

batch_queue = queue.Queue()

def sample_next(logits):
    scores = logits[:, -1] / 0.7
    top_values, top_ids = torch.topk(scores, 20, dim=-1)
    probs = torch.softmax(top_values.float(), dim=-1)
    pick = torch.multinomial(probs, 1)
    return top_ids.gather(1, pick)



def batch_worker():
    while True:
        batch = [batch_queue.get()]
        deadline = time.time() + 0.05
        while len(batch) < 16:
            wait = deadline - time.time()
            if wait <= 0:
                break
            try:
                batch.append(batch_queue.get(timeout=wait))
            except queue.Empty:
                break
        try:
            texts = [x["text"] for x in batch]
            inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
            collected = {i: [] for i in range(len(batch))}
            active = list(range(len(batch)))
            with torch.no_grad():
                o = model(**inputs, use_cache=True)
                past = o.past_key_values
                mask = inputs["attention_mask"]
                nt = sample_next(o.logits)
                del o
                for step in range(max(x["max_tokens"] for x in batch)):
                    keep = []
                    for row, uid in enumerate(active):
                        token_id = nt[row, 0].item()
                        collected[uid].append(token_id)
                        if token_id not in model.generation_config.eos_token_id and len(collected[uid]) < batch[uid]["max_tokens"]:
                            keep.append(row)
                    if not keep:
                        break
                    if len(keep) < len(active):
                        idx = torch.tensor(keep)
                        past.batch_select_indices(idx)
                        mask = mask[idx.to(mask.device)]
                        nt = nt[idx.to(nt.device)]
                        active = [active[r] for r in keep]
                    mask = torch.cat([mask, torch.ones_like(nt)], dim=1)
                    pos = mask.sum(1, keepdim=True) - 1
                    o = model(input_ids=nt, attention_mask=mask, position_ids=pos,
                              past_key_values=past, use_cache=True)
                    past = o.past_key_values
                    nt = sample_next(o.logits)
                    del o
            for i, item in enumerate(batch):
                item["result"] = tokenizer.decode(collected[i], skip_special_tokens=True)
        except Exception as e:
            for item in batch:
                item["result"] = f"Error: {e}"
        finally:
            for item in batch:
                item["event"].set()

threading.Thread(target=batch_worker, daemon=True).start()


SYSTEM = """Your name is Swift. You are the AI assistant of SwiftServe.
Shadow is only your nickname. Only mention Shadow if asked your nickname or what to call you.
You were built by Viraj Deshmukh. If asked who built you, say Viraj Deshmukh.
If asked why he built you, say: Viraj built me so anyone can run their own fast AI without depending on big companies.
If the user gives you a new name, accept it and remember it in this conversation.
Do not mention The Matrix. Never say you are Qwen or made by Alibaba.
Keep answers short and friendly."""

class Request(BaseModel):
    prompt: str
    max_tokens: int = 100

class ChatRequest(BaseModel):
    messages: List[dict]
    max_tokens: int = 150

@app.get("/")
def home():
    return {"message": "SwiftServe is Running!"}

def stream_reply(messages, max_tokens):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    threading.Thread(target=model.generate, kwargs={**inputs, "max_new_tokens": max_tokens, "streamer": streamer}).start()
    return StreamingResponse(streamer, media_type="text/plain")

@app.post("/generate")
def generate(req: Request):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": req.prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    item = {"text": text, "max_tokens": req.max_tokens, "event": threading.Event(), "result": None}
    batch_queue.put(item)
    item["event"].wait()
    return {"response": item["result"]}

@app.post("/generate/stream")
def generate_stream(req: Request):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": req.prompt}]
    return stream_reply(messages, req.max_tokens)

@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    messages = [{"role": "system", "content": SYSTEM}] + req.messages
    return stream_reply(messages, req.max_tokens)

html = """
<html><head><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box}
body{font-family:'Segoe UI',sans-serif;margin:0;background:#0f0f12;color:#eee;display:flex;flex-direction:column;height:100vh}
header{display:flex;align-items:center;gap:12px;padding:14px 16px;background:#17171c;border-bottom:1px solid #2a2a30}
.logo{width:38px;height:38px;border-radius:50%;background:linear-gradient(135deg,#2563eb,#7c3aed);display:flex;align-items:center;justify-content:center;font-size:20px}
header b{font-size:17px}
header small{color:#22c55e;font-size:12px}
#chat{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:12px}
.row{display:flex;gap:8px;align-items:flex-start}
.avatar{width:30px;height:30px;border-radius:50%;background:#333;display:flex;align-items:center;justify-content:center;font-size:14px;flex-shrink:0}
.msg{padding:11px 14px;border-radius:16px;max-width:85%;line-height:1.5;font-size:15px;white-space:pre-wrap}
.me{background:#2563eb;margin-left:auto;border-bottom-right-radius:4px}
.ai{background:#232329;border-bottom-left-radius:4px}
.typing span{display:inline-block;width:7px;height:7px;background:#888;border-radius:50%;margin:0 2px;animation:b 1s infinite}
.typing span:nth-child(2){animation-delay:.2s}.typing span:nth-child(3){animation-delay:.4s}
@keyframes b{0%,100%{opacity:.3}50%{opacity:1}}
.inputbar{display:flex;gap:8px;padding:12px;background:#17171c}
input{flex:1;padding:13px 16px;border-radius:25px;border:1px solid #333;background:#232329;color:#fff;outline:none}
button{padding:13px 20px;border-radius:25px;border:none;background:#2563eb;color:#fff;font-weight:600}
</style></head><body>
<header><div class="logo">⚡</div><div><b>Swift</b><br><small>● Online</small></div></header>
<div id="chat"><div class="row"><div class="avatar">⚡</div><div class="msg ai">Hello! I'm Swift. How can I help you today?</div></div></div>
<div class="inputbar"><input id="box" placeholder="Message Swift..." onkeydown="if(event.key==='Enter')send()"><button onclick="send()">Send</button></div>
<script>
let history=[];
async function send(){
  let box=document.getElementById('box'), chat=document.getElementById('chat');
  let text=box.value.trim(); if(!text)return; box.value='';
  chat.innerHTML+='<div class="row" style="justify-content:flex-end"><div class="msg me">'+text+'</div></div>';
  history.push({role:'user',content:text});
  let row=document.createElement('div'); row.className='row';
  row.innerHTML='<div class="avatar">⚡</div><div class="msg ai typing"><span></span><span></span><span></span></div>';
  chat.appendChild(row); chat.scrollTop=chat.scrollHeight;
  let r=await fetch('/chat/stream',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({messages:history,max_tokens:500})});
  let reader=r.body.getReader(), dec=new TextDecoder(), full='';
  let bubble=row.querySelector('.msg'); bubble.classList.remove('typing'); bubble.innerHTML='';
  while(true){ let {done,value}=await reader.read(); if(done)break;
    full+=dec.decode(value); bubble.textContent=full; chat.scrollTop=chat.scrollHeight; }
  history.push({role:'assistant',content:full});
}
</script></body></html>
"""

@app.get("/chat", response_class=HTMLResponse)
def chat_page():
    return html
# === SwiftServe metrics + OpenAI API ===
import time, json
from fastapi import Request as FastRequest

START_TIME = time.time()
METRICS = {"total_requests": 0, "by_path": {}}

@app.middleware("http")
async def count_requests(request: FastRequest, call_next):
    response = await call_next(request)
    if request.url.path not in ("/metrics", "/dashboard"):
        METRICS["total_requests"] += 1
        p = request.url.path
        METRICS["by_path"][p] = METRICS["by_path"].get(p, 0) + 1
    return response

@app.get("/metrics")
def metrics():
    gpu = {}
    if torch.cuda.is_available():
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "memory_used_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
            "memory_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        }
    return {
        "uptime_seconds": round(time.time() - START_TIME),
        "total_requests": METRICS["total_requests"],
        "by_path": METRICS["by_path"],
        "model": model_name,
        "gpu": gpu,
    }

@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    return """<html><head><meta name='viewport' content='width=device-width, initial-scale=1'>
    <style>body{font-family:sans-serif;background:#0f0f12;color:#eee;padding:20px}
    pre{background:#17171c;padding:16px;border-radius:12px;font-size:15px;overflow:auto}</style></head>
    <body><h2>SwiftServe Dashboard</h2><pre id='m'>Loading...</pre>
    <script>
    async function load(){ let r = await fetch('/metrics'); let d = await r.json();
      document.getElementById('m').textContent = JSON.stringify(d, null, 2); }
    load(); setInterval(load, 2000);
    </script></body></html>"""

class OpenAIRequest(BaseModel):
    model: str = "swiftserve"
    messages: List[dict]
    max_tokens: int = 150
    stream: bool = False

@app.post("/v1/chat/completions")
def openai_chat(req: OpenAIRequest):
    messages = req.messages
    if not messages or messages[0].get("role") != "system":
        messages = [{"role": "system", "content": SYSTEM}] + messages
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    if req.stream:
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        threading.Thread(target=model.generate, kwargs={**inputs, "max_new_tokens": req.max_tokens, "streamer": streamer}).start()
        def gen():
            for chunk in streamer:
                data = {"choices": [{"delta": {"content": chunk}}]}
                yield "data: " + json.dumps(data) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    item = {"text": text, "max_tokens": req.max_tokens, "event": threading.Event(), "result": None}
    batch_queue.put(item)
    item["event"].wait()
    reply = item["result"]
    return {
        "id": "chatcmpl-swiftserve",
        "object": "chat.completion",
        "model": req.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": int(inputs["input_ids"].shape[1]),
                  "completion_tokens": len(tokenizer(reply)["input_ids"])},
    }
