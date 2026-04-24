import numpy as np
import cv2

from typing import Optional

def bounding_box_selection(image: np.ndarray, initial_prompt: Optional[dict] = None) -> np.ndarray:
    image_cp = image.copy()
    # Mask Generator 
    if initial_prompt is None:
        bounding_boxes = interactive_bounding_box_selection(image_cp)
    else:
        point_coords = initial_prompt.get("point_coords", np.zeros((1, 1, 2), dtype=np.float32)),
        point_labels = initial_prompt.get("point_labels", np.ones((1, 1, 1), dtype=np.float32) * -1)
        bounding_boxes = predefined_bounding_box_selection(image_cp, point_coords, point_labels)
    return bounding_boxes

def predefined_bounding_box_selection(image: np.ndarray, point_coords: np.ndarray, point_labels: np.ndarray) -> np.ndarray:
    # TODO: Adjust the predefined bounding box selection method. 
    #  Issue: It needs a callback to the segementation model to get a whole image segmentation mask for each point.
    # image_cp = image.copy()
    # all_masks = self.automatic_mask_generator.generate(image_cp)

    # # Get bounding boxes of the valid masks using cv2 and transform them to a numpy array
    # bounding_boxes = []
    # for i, point in enumerate(self.initial_prompt):
    #     x, y = int(point[0][0]), int(point[0][1])
    #     valid_masks_per_point = []
    #     for mask in all_masks:
    #         if mask['segmentation'][y, x]: 
    #             valid_masks_per_point.append(mask['segmentation'])
    #     # Combine both masks that are valid for the current point
    #     valid_masks_per_point = np.stack(valid_masks_per_point, axis=0)
    #     valid_mask_per_point = np.any(valid_masks_per_point, axis=0)[None, ...]

    #     color_mask = (valid_mask_per_point.squeeze() * 255).astype('uint8')
    #     contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    #     for contour in contours:
    #         x, y, w, h = cv2.boundingRect(contour)
    #         bounding_boxes.append(np.array([x, y, x+w, y+h]))
    # bounding_boxes = np.array(bounding_boxes)
    # self.get_logger().info(f"User selected {len(bounding_boxes)} objects for segmentation")
    # return bounding_boxes
    raise NotImplementedError(
        "Predefined bounding box selection is not implemented yet. Please use interactive bounding box selection instead."
        )

def interactive_bounding_box_selection(image: np.ndarray) -> np.ndarray:
    image_cp = image.copy()

    rects = cv2.selectROIs("Multi-Object Selector", image_cp, fromCenter=False, showCrosshair=True)
    bounding_boxes = []
    for rect in rects:
        x, y, w, h = rect
        bounding_boxes.append(np.array([x, y, x+w, y+h]))
    bounding_boxes = np.array(bounding_boxes)
    cv2.destroyWindow("Multi-Object Selector")
    return bounding_boxes

def visualize_bounding_boxes(image: np.ndarray, bounding_boxes: np.ndarray) -> None:
    image_cp = image.copy()
    for rect in bounding_boxes:
        x1, y1, x2, y2 = rect
        cv2.rectangle(image_cp, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.imshow("Bounding Boxes", image_cp)
    cv2.waitKey(0)
    cv2.destroyWindow("Bounding Boxes")

def visualize_segmented_mask(image: np.ndarray, segmented_masks: np.ndarray) -> None:
    image_cp = image.copy()
    for _mask in segmented_masks:
        color_mask = (_mask * 255).astype('uint8')
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image_cp, contours, -1, (0, 0, 255), 2)
    cv2.imshow("Final Segmentation", image_cp)
    cv2.waitKey(0)
    cv2.destroyWindow("Final Segmentation")