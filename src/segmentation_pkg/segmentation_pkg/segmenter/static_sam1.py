import numpy as np
import torch as tr

from pathlib import Path
from typing import Optional, Any

import segment_anything
from segment_anything import SamAutomaticMaskGenerator, SamPredictor, sam_model_registry

import segmentation_pkg.segmenter.base as base

MODEL_TYPE = "vit_h"
CHECKPOINTS_SUFFIX = "../model_checkpoints/sam_vit_h_4b8939.pth"

class SAM1Segmenter(base.BaseSegmenter):
    def __init__(
            self, 
            device: str="cuda", 
            dtype: str="uint8"
        ) -> None:
        super().__init__(device, dtype)

        path_to_model = Path(segment_anything.__path__[0])
        self.checkpoint_path = Path(path_to_model / CHECKPOINTS_SUFFIX)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found at {self.checkpoint_path}. Please download the checkpoint and place it at the specified location.")

        self.segmentation_model = sam_model_registry[MODEL_TYPE](checkpoint=self.checkpoint_path.as_posix())
        self.segmentation_model.to(device=self.device)
        self.automatic_mask_generator = SamAutomaticMaskGenerator(self.segmentation_model)
        self.predictor = SamPredictor(self.segmentation_model)

        self.segmented_mask_array = None        

    def _initialize_model(
            self, 
            image: np.ndarray = None, 
            prompt: dict = None,
        ) -> None:
        points = prompt.get("points", None)
        if points is not None:
            point_coorsds = points["coords"]
            point_coorsds = tr.from_numpy(point_coorsds).to(self.device)

            point_labels = points["labels"]
            point_labels = tr.from_numpy(point_labels).to(self.device)
        else:
            point_coorsds = None
            point_labels = None

        bounding_boxes = prompt.get("bounding_boxes", None)
        if bounding_boxes is not None:
            bounding_boxes = tr.from_numpy(bounding_boxes).to(self.device)
            transformed_boxes = self.predictor.transform.apply_boxes_torch(bounding_boxes, image.shape[:2])
        else:
            transformed_boxes = None

        if points is not None and bounding_boxes is not None:
            print("Warning: Both points and bounding boxes are provided. Only bounding boxes will be used for segmentation.")

        self.predictor.set_image(image.copy())
        masks, scores, logits = self.predictor.predict_torch(
        point_coords=point_coorsds,
        point_labels=point_labels,
        boxes=transformed_boxes,
        multimask_output=True,
        )
        segmented_mask_tensor = self.get_best_mask_per_object(masks, scores, logits)

        self.segmented_mask_array = segmented_mask_tensor.cpu().numpy()
        self.dim = self.segmented_mask_array.shape
        self.initialized = True

    def _segment_objects(self, *args: Any, **kwargs: Any) -> np.ndarray:
        return self.segmented_mask_array

    def get_best_mask_per_object(self, masks: tr.Tensor, scores: tr.Tensor, logits: tr.Tensor) -> tr.Tensor:
        best_idx = tr.argmax(scores, dim=1)

        # b, _, h, w = logits.shape
        # gather_idx = best_idx.view(b, 1, 1, 1).expand(b, 1, h, w)
        # self.previous_logits = tr.gather(logits, dim=1, index=gather_idx).cpu()

        b, _, h, w = masks.shape
        gather_idx = best_idx.view(b, 1, 1, 1).expand(b, 1, h, w)
        segment_masks = tr.gather(masks, dim=1, index=gather_idx).reshape(b, h, w)
        return segment_masks
