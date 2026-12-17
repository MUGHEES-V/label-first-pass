"""The stage that outlines: Segment Anything turns each box into a mask.

Needs the `segment-anything` package, PyTorch and a checkpoint (tools/fetch_sam.py). Nothing else here imports it.
"""
from __future__ import annotations

import numpy as np

from .records import Box


class Sam:
    def __init__(self, checkpoint: str, kind: str = "vit_b", device: str | None = None):
        import torch
        from segment_anything import SamPredictor, sam_model_registry
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.predictor = SamPredictor(sam_model_registry[kind](checkpoint=checkpoint).to(self.device).eval())

    def __call__(self, rgb: np.ndarray, boxes: list[Box]) -> list[np.ndarray]:
        """One mask for each box, in the same order."""
        import torch
        if not boxes:
            return []
        self.predictor.set_image(rgb)
        xyxy = torch.tensor([[b.x0, b.y0, b.x1, b.y1] for b in boxes], dtype=torch.float32, device=self.device)
        out = []
        for part in xyxy.split(64):       # a few dozen boxes at a time keeps the memory flat
            moved = self.predictor.transform.apply_boxes_torch(part, rgb.shape[:2])
            masks, _, _ = self.predictor.predict_torch(point_coords=None, point_labels=None, boxes=moved, multimask_output=False)
            out += [m[0].cpu().numpy().astype(bool) for m in masks]
        return out
