"""
mask_reorderer.py

Keeps a fixed-size, fixed-order stack of N object masks aligned across
frames, given SAM3's raw, unlabeled (B, H, W) output each call.

Assumes all N objects are visible in the very first call -- that call
defines the order. After that, every update():
  - matches each new mask back to the slot it best corresponds to, using
    IoU (handles an object that simply moved a bit) and color similarity
    (handles an object reappearing after occlusion, wherever it reappears)
  - a slot with no good match this frame -> outputs an all-black mask,
    but keeps remembering that slot's last known mask + color so it can
    be matched again on a later frame
  - slot count and order never change after the first call; extra
    detections beyond N are simply left unmatched and dropped

Usage:
    reorderer = MaskReorderer()
    for frame, masks in stream:           # masks: list of (H, W) bool arrays
        ordered = reorderer.update(frame, masks)   # always len == N, same order
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def _mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    union = np.logical_or(a, b).sum()
    return inter / union if union else 0.0


def _color_embedding(frame, mask, bins=16):
    """Cheap appearance cue: per-channel color histogram under the mask."""
    pixels = frame[mask]
    if pixels.size == 0:
        return np.zeros(bins * 3, dtype=np.float32)
    hist = np.concatenate([
        np.histogram(pixels[:, c], bins=bins, range=(0, 255))[0]
        for c in range(3)
    ]).astype(np.float32)
    norm = np.linalg.norm(hist)
    return hist / norm if norm > 0 else hist


def _cosine_dist(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 1.0
    return 1.0 - float(np.dot(a, b) / (na * nb))


class MaskTracker:
    def __init__(self, iou_weight: float = 0.6, color_weight: float = 0.4, gate: float = 0.8, ema: float = 0.9):
        self.w_iou = iou_weight
        self.w_color = color_weight
        self.gate = gate      # max cost to accept a match; above this, treat as missing
        self.ema = ema        # how much a fresh color reading updates the remembered one
        self.ref_masks = None     # (N,) list of (H, W) bool -- last known *real* mask per slot
        self.ref_embeds = None    # (N,) list of color embeddings per slot

    def update(self, frame: np.ndarray, masks) -> list:
        masks = [np.asarray(m, dtype=bool) for m in masks]
        h, w = frame.shape[:2]

        if self.ref_masks is None:
            # First call: every object is assumed visible -- order = from left to right in the frame.
            masks.sort(key=lambda m: np.mean(np.where(m)[1]))  # sort by x-coordinate
            self.ref_masks = list(masks)
            self.ref_embeds = [_color_embedding(frame, m) for m in masks]
            return list(masks)

        n = len(self.ref_masks)
        if not masks:
            return [np.zeros((h, w), dtype=bool) for _ in range(n)]

        new_embeds = [_color_embedding(frame, m) for m in masks]

        cost = np.zeros((n, len(masks)), dtype=np.float32)
        for i in range(n):
            for j in range(len(masks)):
                iou = _mask_iou(self.ref_masks[i], masks[j])
                color = _cosine_dist(self.ref_embeds[i], new_embeds[j])
                cost[i, j] = self.w_iou * (1.0 - iou) + self.w_color * color

        row, col = linear_sum_assignment(cost)

        output = [np.zeros((h, w), dtype=bool) for _ in range(n)]
        for r, c in zip(row, col):
            if cost[r, c] <= self.gate:
                output[r] = masks[c]
                self.ref_masks[r] = masks[c]
                self.ref_embeds[r] = self.ema * self.ref_embeds[r] + (1 - self.ema) * new_embeds[c]
        return output
