from fastapi import FastAPI
from pydantic import BaseModel
import time

app = FastAPI()

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 100

@app.get("/")
def hello():
    return {"message": "SwiftServe is Running!"}

@app.get("/health")
def health():
    return {"status": "ok", "gpu": "free-colab-mode", "ram": "8GB"}

@app.post("/generate")
def generate(req: GenerateRequest):
    start = time.time()
    # Abhi mock jawab hai, yahi jagah kal real Llama lagega
    fake_reply = f"SwiftServe received your prompt: '{req.prompt}'. Real model coming soon."
    time_taken = round(time.time() - start, 3)
    return {
        "prompt": req.prompt,
        "response": fake_reply,
        "tokens": len(fake_reply.split()),
        "time_seconds": time_taken
    }