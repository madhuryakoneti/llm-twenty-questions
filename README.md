# How reliable are LLMs at keeping a secret?

An evaluation of how accurately and consistently language models answer yes/no questions
about a hidden object, the "secret holder" role in Twenty Questions. Compares small local
models (Ollama) with larger hosted models (Groq) against a hand-labeled ground truth.

> Work in progress.

## Setup

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Mac/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
copy .env.example .env              # Mac/Linux: cp .env.example .env   (then add your Groq key)
ollama pull llama3.2:3b
ollama pull gemma3:4b
python scripts/smoke_test.py
```
