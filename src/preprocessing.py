import cv2
import numpy as np

def load_image(file_path):
    """
    Loads an image from the specified path.
    """
    image = cv2.imread(file_path)
    if image is None:
        raise ValueError(f"Could not load image at {file_path}")
    return image

def to_grayscale(image):
    """
    Converts a BGR image to grayscale.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def resize_image(image, width=None, height=None, inter=cv2.INTER_AREA):
    """
    Resizes an image while maintaining aspect ratio.
    """
    (h, w) = image.shape[:2]
    if width is None and height is None:
        return image
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))
    return cv2.resize(image, dim, interpolation=inter)

def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization).
    """
    gray = to_grayscale(image) if len(image.shape) == 3 else image
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)
