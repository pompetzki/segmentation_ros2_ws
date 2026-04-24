import numpy as np

from abc import ABC, abstractmethod

from typing import Optional


class BaseSegmenter(ABC):
    def __init__(self, device: str="cuda", dtype: str="uint8"):
        """ Base class for segmentation interfaces to SAM1, SAM2, ETAM, etc. 
        
        attributes:
            dim: tuple, the dimensions of the segmentation mask (B, H, W)
            device: str, the device to run the segmentation on (e.g., "cuda" or "cpu")
            dtype: str, the data type returned by the segmentation model. 'uint8' (0-255), 'float32' (0.0-1.0) or 'float64' (0.0-1.0).
            initialized: bool, whether the segmentation model has been initialized with an image and inital prompt.
        """
        self.dim = (1, 1, 1)

        self.device = device
        self.dtype = dtype

        self.initialized = False

    @abstractmethod
    def _initialize_model(
        self, image: Optional[np.ndarray] = None, prompt: Optional[dict] = None
        ) -> None:
        """Some models require a preprocessing step to start the segmentation"""
        raise NotImplementedError

    @abstractmethod
    def _segment_objects(
        self, image: Optional[np.ndarray] = None, prompt: Optional[dict] = None
        ) -> np.ndarray:
        """Returns a segmentation mask of shape (B, H, W) with 1 for object pixels and 0 for background"""
        raise NotImplementedError
    
    def initialize_segmentation(
        self, image: Optional[np.ndarray] = None, prompt: Optional[dict] = None
        ) -> None:
        return self._initialize_model(image=image, prompt=prompt)

    def segment_objects(
        self, image: Optional[np.ndarray] = None, prompt: Optional[dict] = None
        ) -> np.ndarray:
        if self.dtype == "uint8":
            return self._segment_objects(image=image, prompt=prompt).astype(np.uint8) * 255
        elif self.dtype == "float32":
            return self._segment_objects(image=image, prompt=prompt).astype(np.float32)
        elif self.dtype == "float64":
            return self._segment_objects(image=image, prompt=prompt).astype(np.float64)   
        else:
            raise ValueError(f"Unsupported dtype: {self.dtype}")