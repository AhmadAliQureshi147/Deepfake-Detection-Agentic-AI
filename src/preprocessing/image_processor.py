"""Image preprocessing — training pipeline only (EfficientNetB7 model)."""

import logging
import numpy as np
import cv2
from PIL import Image
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_IMAGE_SIZE = (128, 128)


def preprocess_image(image: Image.Image, method: str = "training_match") -> Optional[np.ndarray]:
    """Match training preprocessing: RGB→BGR, resize 128×128, float32 pixel values 0–255 (no /255).

    The ``method`` argument is kept for call-site compatibility but ignored; only the training
    pipeline is supported.
    """
    try:
        img_array = np.array(image)

        if len(img_array.shape) == 2:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        elif len(img_array.shape) == 3 and img_array.shape[2] == 4:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)

        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        img_resized = cv2.resize(img_bgr, DEFAULT_IMAGE_SIZE)
        return img_resized.astype(np.float32)
    except Exception as e:
        logger.exception("Error preprocessing image: %s", e)
        return None
