"""Single-stream incremental Weave inference. Run from the repository root."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from weave.cortex import WeaveCortex, WeaveCortexConfig

ROOT = Path(__file__).resolve().parent


class Engine:
    def __init__(self, size="351M", root=ROOT):
        folder = Path(root) / "models" / size
        config = json.loads((folder / "config.json").read_text())
        self.tokenizer = Tokenizer.from_file(str(Path(root) / "tokenizer.json"))
        if self.tokenizer.get_vocab_size() != config["vocab_size"]:
            raise ValueError("Tokenizer size does not match the model")
        self.model = WeaveCortex(WeaveCortexConfig(**config))
        self.model.load_state_dict(load_file(folder / "model.safetensors"), strict=True)
        self.model.cuda().eval()

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens=32, chat=False, temperature=0.0):
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        if not ids or max_new_tokens < 1 or temperature < 0:
            raise ValueError("Provide text, a positive length and nonnegative temperature")
        if chat:
            ids = [2, *ids, 3]
        dtype = torch.bfloat16
        state = self.model.init_state(batch_size=1, device=torch.device("cuda"), dtype=dtype)

        def advance(t):
            nonlocal state
            scores, state, _ = self.model.forward_step(t, state=state, override_dtype=dtype)
            return scores[0].float()

        for token in torch.tensor(ids, device="cuda").split(1):
            logits = advance(token)
        output = []
        for _ in range(max_new_tokens):
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite token scores")
            logits[1] = -torch.inf
            logits[3:32] = -torch.inf
            if temperature:
                token = torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1)
            else:
                token = logits.argmax().view(1)
            value = token.item()
            if value in (0, 2):
                break
            output.append(value)
            logits = advance(token)
        return self.tokenizer.decode(output, skip_special_tokens=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", default="351M")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    print(Engine(args.size).generate(args.prompt, args.max_new_tokens, args.chat, args.temperature))
