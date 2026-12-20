"""Built-in `lm_eval` probe plugin wrapping `scripts.eval_weave_lm_harness`."""
import json
import subprocess
import sys
from pathlib import Path

try:
    from experiments.monitor.schema import atomic_write_json
except ImportError:
    from schema import atomic_write_json  # type: ignore[no-redef]


def run_lm_eval(
    *,
    ckpt: Path,
    output: Path,
    draft: Path,
    tokenizer: Path,
    device: str,
    tasks: str = "piqa,sciq,arc_easy,winogrande,lambada_openai",
) -> None:
    """Stage both files until the worker has rechecked the checkpoint."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.eval_weave_lm_harness",
            "--ckpt",
            str(ckpt),
            "--tokenizer-dir",
            str(tokenizer),
            "--tasks",
            tasks,
            "--device",
            device,
            "--chat-template",
            "none",
            "--num-fewshot",
            "0",
            "--log-samples",
            "--out-json",
            str(draft),
        ],
        check=True,
    )
    data = json.loads(draft.read_text(encoding="utf-8"))
    requested = {t.strip() for t in tasks.split(",") if t.strip()}
    if not requested.issubset(data["results"]):
        raise ValueError(f"incomplete tasks: {draft}")
    samples = draft.with_name(draft.stem + "_samples.jsonl")
    final_samples = output / samples.name
    data["weave_meta"]["samples_path"] = str(final_samples.resolve())
    atomic_write_json(draft, data)
    return None
