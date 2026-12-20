# Run Weave Cortex v3.3 locally

The incremental PyTorch engine in [inference.py](inference.py) uses a fixed-size recurrent state. Each call starts a fresh sequence. The model produces text continuations. It has no hosted endpoint or Transformers `AutoModel` integration.

Use Linux and an NVIDIA GPU with BF16 support. The reference environment uses PyTorch 2.9.1 with CUDA 12.8, Triton 3.5.1, tokenizers 0.23.3 and safetensors 0.8.0. Start in a clean environment with compatible PyTorch and Triton installed.

## Download one model

Run these commands from the GitHub checkout. If you already downloaded the full Hugging Face repository, skip the download step.

```bash
python -m pip install -r requirements.txt huggingface_hub
hf download alexever/Weave-Cortex-v3.3 tokenizer.json models/83M/config.json models/83M/model.safetensors --local-dir .
python inference.py --size 83M --prompt "The capital of France is" --max-new-tokens 16
```

For the larger model, use these commands.

```bash
hf download alexever/Weave-Cortex-v3.3 tokenizer.json models/351M/config.json models/351M/model.safetensors --local-dir .
python inference.py --size 351M --prompt "春天到了，" --max-new-tokens 32
```

## Python

```python
from inference import Engine

engine = Engine("351M")
print(engine.generate("Once upon a time", max_new_tokens=48))
```

Greedy decoding is the default. Use `--temperature 0.7` to sample. The optional `--chat` flag adds the training dialogue markers. Output may be repetitive, incorrect or empty if a stop token appears immediately. These are experimental language models. A successful generation verifies the loading and decoding path only.

The two configurations use the same 24,576-entry bilingual tokenizer. Always pair the weights with the configuration from their own directory. The first call may take longer while GPU kernels compile.
