"""Separate offline CPU worker. Input and output use pipes, not shell arguments."""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path


def load_agent(base: Path):
    from laya import Agent

    with tempfile.TemporaryDirectory() as scratch:
        # Laya can rewrite tokenizer_config.json for compatibility. Never modify the base.
        folder = Path(scratch)
        for name in (
            "rl_agent_config.json",
            "encoder/config.json",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
        ):
            (folder / name).parent.mkdir(exist_ok=True)
            shutil.copyfile(base / name, folder / name)
        (folder / "model.safetensors").symlink_to(base / "model.safetensors")
        return Agent(str(folder), device="cpu", backend="eager")


def score(base: Path, task: str, criteria: dict[str, str], messages: list[str]) -> list[dict]:
    agent = load_agent(base)
    question = {"category": {"type": "choice", "instructions": task, "criteria": criteria}}
    responses = agent.predict_batch(messages, question, batch_size=4, sort_by_length=True)
    return [
        {
            "probabilities": response["answers"]["category"]["probabilities"],
            "truncated": response["usage"]["truncated"],
            "collapsed": bool(response["usage"].get("options")),
        }
        for response in responses
    ]


if __name__ == "__main__":
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
    )
    request = json.load(sys.stdin)
    output = score(Path(request["base"]), request["task"], request["criteria"], request["messages"])
    print(json.dumps(output, allow_nan=False))
