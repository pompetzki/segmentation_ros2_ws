import numpy as np
import torch as tr

from pathlib import Path
from typing import Optional, Any

import efficient_track_anything
from efficient_track_anything.build_efficienttam import build_efficienttam_camera_predictor

import segmentation_pkg.segmenter.base as base

MODEL_CFG_SUFFIX = "configs/efficienttam/efficienttam_ti_512x512.yaml"
CHECKPOINTS_SUFFIX = "../checkpoints/efficienttam_ti_512x512.pt"
LOGIT_THRESHOLD = 3.0

class ETAMSegmenter(base.BaseSegmenter):
    def __init__(
            self, 
            device: str="cuda", 
            dtype: str="uint8"
        ) -> None:
        super().__init__(device, dtype)

        path_to_model = Path(efficient_track_anything.__path__[0])
        self.checkpoint_path = Path(path_to_model / CHECKPOINTS_SUFFIX)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found at {self.checkpoint_path}. Please download the checkpoint and place it at the specified location.")

        model_cfg_path = MODEL_CFG_SUFFIX
        self.predictor = build_efficienttam_camera_predictor(
            model_cfg_path, 
            self.checkpoint_path.as_posix(), 
            device=self.device
        )

        self.logit_threshold = LOGIT_THRESHOLD 

    def _initialize_model(self, image: np.ndarray = None, prompt: dict = None) -> None:
        h, w = image.shape[:2]
        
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
            n, _ = bounding_boxes.shape
            transformed_boxes = bounding_boxes.reshape(n, -1, 2)
            print(f"Bounding boxes provided: {transformed_boxes.shape}")
            # transformed_boxes = self.predictor.transform.apply_boxes_torch(bounding_boxes, image.shape[:2])
        else:
            transformed_boxes = None

        if points is not None and bounding_boxes is not None:
            print("Warning: Both points and bounding boxes are provided. Only bounding boxes will be used for segmentation.")

        num_objets = transformed_boxes.shape[0] if transformed_boxes is not None else point_coorsds.shape[0]
        print(f"Number of objects to segment: {num_objets}")
        with tr.autocast(device_type=self.device, dtype=tr.bfloat16):
            _ = self.predictor.load_first_frame(image, num_objets)

        for j, bbox in enumerate(transformed_boxes):
            with tr.autocast(device_type=self.device, dtype=tr.bfloat16):
                self.predictor.add_new_prompts(
                    frame_idx=0,
                    obj_id=j,
                    points=bbox,
                    labels=np.array([1,1]),     # foreground label for both points of the bbox
                    new_input=True
                )

        with tr.autocast(device_type=self.device, dtype=tr.bfloat16):
            _, _, _ = self.predictor.finalize_new_input()

        # Do the initial tracking
        with tr.autocast(device_type=self.device, dtype=tr.bfloat16):
            _, _ = self.predictor.track(image)

        self.dim = (num_objets, h, w)
        self.initialized = True

    def _segment_objects(self, image: np.ndarray = None, prompt: dict = None) -> np.ndarray:
        masks = tr.zeros(self.dim, dtype=tr.bool, device=self.device)
        with tr.inference_mode(), tr.autocast(self.device, dtype=tr.bfloat16):
            out_obj_ids, out_mask_logits = self.predictor.track(image)
            binary_mask = out_mask_logits[:, 0] > self.logit_threshold
            masks[out_obj_ids] = binary_mask
        return masks.to('cpu', non_blocking=True).numpy()
