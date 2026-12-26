# SwiftServe

A self-hosted LLM inference server built from scratch with FastAPI and
Hugging Face Transformers. Run your own AI assistant on your own GPU,
with an OpenAI-compatible API, streaming, chat memory and live metrics.

Model: Qwen/Qwen2.5-1.5B-Instruct (float16)

## Features

- Chat UI with conversation memory and a custom assistant identity (Swift)
- Token-by-token streaming responses
- OpenAI-compatible /v1/chat/completions endpoint
- Live metrics: request count, tokens generated, average latency
- Request limits to protect the server from oversized inputs

## Endpoints

- GET / : Chat UI and dashboard
- POST /generate : Single prompt generation
- POST /generate/stream : Streaming generation
- POST /chat/stream : Streaming chat with memory
- GET /metrics : Server metrics
- POST /v1/chat/completions : OpenAI-compatible chat API

## Quick start

    pip install -r requirements.txt
    uvicorn main:app --host 0.0.0.0 --port 8000

PyTorch with CUDA must be installed separately for your GPU.
The model (about 3 GB) downloads automatically on first run.

## Docker

    docker build -t swiftserve .
    docker run --gpus all -p 8000:8000 swiftserve

## Benchmark

Tested on a Kaggle GPU (Qwen2.5-1.5B, float16):

- Single request, 53 tokens: 2.9 s
- 10 concurrent users, 30 tokens each: 0 errors, 24.3 s total
- Throughput under load: about 12.5 tokens/sec

## Known limitation

Requests are currently processed one at a time, so concurrent users
queue up instead of sharing the GPU. Continuous batching is the next
milestone.

## Roadmap

- Continuous batching for concurrent requests
- KV-cache aware scheduling
- Authentication and rate limiting
