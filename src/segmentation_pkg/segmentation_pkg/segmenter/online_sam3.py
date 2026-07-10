import numpy as np
import torch as tr

from PIL import Image
from pathlib import Path
from typing import Optional, Any

from sam3.model_builder import build_sam3_image_model, build_sam3_video_model
from sam3.model.sam3_image_processor import Sam3Processor

import segmentation_pkg.segmenter.base as base

MODEL_TYPE = "vit_h"
CHECKPOINTS_SUFFIX = "../model_checkpoints/sam_vit_h_4b8939.pth"

class SAM3Segmenter(base.BaseSegmenter):
    def __init__(
            self, 
            device: str="cuda", 
            dtype: str="uint8"
        ) -> None:
        super().__init__(device, dtype)

        self.segmentation_model = build_sam3_image_model()
        # self.segmentation_model = build_sam3_video_model()
        self.predictor = Sam3Processor(self.segmentation_model)    
        
        self.dim = None

    def _initialize_model(
            self, 
            image: np.ndarray = None, 
            prompt: str = None,
        ) -> None:
        print(f"Init with image type: {type(image)}, shape: {image.shape}, dtype: {image.dtype}")
        image = Image.fromarray(image)
        with tr.autocast("cuda", dtype=tr.bfloat16):
            inference_state = self.predictor.set_image(image)
            output = self.predictor.set_text_prompt(state=inference_state, prompt=prompt)

        # Get the masks, bounding boxes, and scores
        masks, boxes, scores = output["masks"], output["boxes"], output["scores"]

        self.dim = masks.detach().cpu().numpy()[..., 0, :, :].shape
        self.initialized = True

    def _segment_objects(self, image: np.ndarray = None, prompt: str = None) -> np.ndarray:
        print(f"Segmenting with image type: {type(image)}, shape: {image.shape}, dtype: {image.dtype}")
        image = Image.fromarray(image)
        with tr.autocast("cuda", dtype=tr.bfloat16):
            inference_state = self.predictor.set_image(image)
            output = self.predictor.set_text_prompt(state=inference_state, prompt=prompt)

        # Get the masks, bounding boxes, and scores
        masks, boxes, scores = output["masks"], output["boxes"], output["scores"]
        return masks.detach().cpu().numpy()[..., 0, :, :]
    
    def close(self):
        # self.predictor.shutdown()
        pass