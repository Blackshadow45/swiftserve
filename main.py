from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import uvicorn

app = FastAPI(title="SwiftServe")

model_name = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)

class Request(BaseModel):
    prompt: str

def generate_reply(prompt: str) -> str:
    messages = [
        {"role": "system", "content": "You are SwiftServe, a fast AI inference server built by a young Indian developer. Reply short and clear. If you don't know something, say you don't know."},
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=150, temperature=0.3, do_sample=True)
    return tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

@app.get("/")
def home():
    return {"message": "SwiftServe is Running!", "model": model_name}

@app.post("/generate")
def generate(req: Request):
    return {"prompt": req.prompt, "reply": generate_reply(req.prompt)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)