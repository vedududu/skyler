# Local model

Qwen2.5-7B-Instruct, GGUF, Q4_K_M quantization (SPEC.md 3.1), from the
`Qwen/Qwen2.5-7B-Instruct-GGUF` repo on Hugging Face. That quantization ships
as two split files, not one — download both into this directory:

```
qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf
```

llama-server auto-detects the second part as long as both files are present
and you point `-m` at the first one (see docker-compose.yml).

This directory is gitignored; model files are not committed.
