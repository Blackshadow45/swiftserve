import torch, threading
from typing import List
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer

model_name = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")

app = FastAPI()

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
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=req.max_tokens)
    reply = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return {"response": reply}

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
  let r=await fetch('/chat/stream',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({messages:history,max_tokens:150})});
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