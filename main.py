import torch, threading
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer

model_name = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")

app = FastAPI()

class Request(BaseModel):
    prompt: str
    max_tokens: int = 100

@app.get("/")
def home():
    return {"message": "SwiftServe is Running!"}

def make_inputs(prompt):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt").to(model.device)

@app.post("/generate")
def generate(req: Request):
    inputs = make_inputs(req.prompt)
    output = model.generate(**inputs, max_new_tokens=req.max_tokens)
    reply = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return {"response": reply}

@app.post("/generate/stream")
def generate_stream(req: Request):
    inputs = make_inputs(req.prompt)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    threading.Thread(target=model.generate, kwargs={**inputs, "max_new_tokens": req.max_tokens, "streamer": streamer}).start()
    return StreamingResponse(streamer, media_type="text/plain")