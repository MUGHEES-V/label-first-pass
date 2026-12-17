"""Keeping the expensive answers.

A vision-language model takes seconds to minutes for one picture. The rules that tidy its answer take milliseconds
and get rewritten many times. So every model answer is written to a JSON file, keyed by the picture's bytes, the
question and the model, and the rules are re-run from those files without the model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np

from .records import Box


def key(rgb: np.ndarray, prompt: str, model: str) -> str:
    h = hashlib.sha256()
    h.update(f"{rgb.shape}|{rgb.dtype}|{prompt}|{model}|".encode("utf-8"))
    h.update(np.ascontiguousarray(rgb).tobytes())
    return h.hexdigest()[:32]


class Cached:
    """Wraps a proposer. `calls` counts the times the real one had to be asked."""

    def __init__(self, proposer: Callable[[np.ndarray, str], list[Box]] | None, folder: str | Path, model: str):
        self.proposer, self.folder, self.model = proposer, Path(folder), model
        self.calls = self.hits = 0

    def __call__(self, rgb: np.ndarray, prompt: str) -> list[Box]:
        path = self.folder / f"{key(rgb, prompt, self.model)}.json"
        if path.exists():
            self.hits += 1
            return [Box.from_dict(d) for d in json.loads(path.read_text(encoding="utf-8"))["boxes"]]
        if self.proposer is None:
            raise LookupError("this picture and question are not in the cache, and no model was given to ask")
        boxes = list(self.proposer(rgb, prompt))
        self.calls += 1
        self.folder.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")      # written whole or not at all
        part.write_text(json.dumps({"model": self.model, "prompt": prompt, "boxes": [b.to_dict() for b in boxes]}, indent=1), encoding="utf-8")
        part.replace(path)
        return boxes
