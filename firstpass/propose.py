"""The stage that finds things: a model is shown the picture and asked a question, and answers with boxes.

Anything that takes a picture and a question and returns boxes can be a proposer. Two are here: one for any vision
model served by Ollama, and a stand-in that returns fixed boxes, for tests. Wrap either in cache.Cached.
"""
from __future__ import annotations

import base64
import json
import re
import urllib.request

import cv2
import numpy as np

from .records import Box

QUESTION = ("Find every {what} in this picture. Answer with JSON only, in this form: "
            '{{"boxes": [{{"label": "{what}", "box": [x0, y0, x1, y1]}}]}}. '
            "Coordinates run from 0 to 1000, x from the left edge and y from the top edge. If there is none, answer {{\"boxes\": []}}.")


def parse_boxes(text: str, width: int, height: int, scale: float = 1000.0) -> list[Box]:
    """Read a model's answer. Models wrap JSON in prose and code fences, swap corners and run off the picture;
    all of that is repaired here. Anything that is still not a box is dropped, never guessed at."""
    found = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not found:
        return []
    try:
        data = json.loads(found.group(0))
    except ValueError:
        return []
    out = []
    for item in data.get("boxes", []) if isinstance(data, dict) else []:
        try:
            x0, y0, x1, y1 = (float(v) for v in item["box"])
            label, score = str(item["label"]), float(item.get("score", 1.0))
        except (KeyError, TypeError, ValueError):
            continue
        x0, x1 = sorted((x0 / scale * width, x1 / scale * width))
        y0, y1 = sorted((y0 / scale * height, y1 / scale * height))
        x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(width), x1), min(float(height), y1)
        if x1 - x0 >= 1 and y1 - y0 >= 1:
            out.append(Box(label, x0, y0, x1, y1, score))
    return out


class Fixed:
    """Always the same boxes. For tests, and for boxes that came from somewhere else."""

    def __init__(self, boxes: list[Box]):
        self.boxes = boxes

    def __call__(self, rgb: np.ndarray, prompt: str) -> list[Box]:
        return list(self.boxes)


class Ollama:
    """A vision model served by Ollama on this machine, for example `gemma3:12b` or `qwen2.5vl`."""

    def __init__(self, model: str, host: str = "http://127.0.0.1:11434", longest_side: int = 1280, timeout: float = 600.0,
                 options: dict | None = None):
        self.model, self.host, self.longest_side, self.timeout = model, host.rstrip("/"), longest_side, timeout
        self.options = {"temperature": 0, **(options or {})}       # for example {"num_gpu": 0} to keep it off the GPU

    def __call__(self, rgb: np.ndarray, prompt: str) -> list[Box]:
        h, w = rgb.shape[:2]
        k = min(1.0, self.longest_side / max(h, w))       # the model sees a smaller copy; boxes come back as shares
        small = cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else rgb
        ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError("the picture could not be encoded")
        body = {"model": self.model, "stream": False, "format": "json", "options": self.options, "keep_alive": "5m",
                "messages": [{"role": "user", "content": QUESTION.format(what=prompt), "images": [base64.b64encode(jpeg.tobytes()).decode("ascii")]}]}
        request = urllib.request.Request(self.host + "/api/chat", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as answer:
            text = json.loads(answer.read().decode("utf-8"))["message"]["content"]
        return parse_boxes(text, w, h)
