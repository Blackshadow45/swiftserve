from fastapi import FastAPI
app = FastAPI()

@app.get("/")
def hello():
    return {"message": "SwiftServe is Running!"}

@app.get("/health")
def health():
    return {"status": "ok", "gpu": "not-connected-yet"}
