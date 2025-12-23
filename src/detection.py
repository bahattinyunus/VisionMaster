import cv2
import numpy as np

def detect_edges_canny(image, low_threshold=50, high_threshold=150):
    """
    Applies Canny edge detection.
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(image, low_threshold, high_threshold)

def detect_corners_harris(image, block_size=2, ksize=3, k=0.04):
    """
    Applies Harris corner detection.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    gray = np.float32(gray)
    dst = cv2.cornerHarris(gray, block_size, ksize, k)
    # Result is dilated for marking the corners, not important
    dst = cv2.dilate(dst, None)
    # Threshold for an optimal value, it may vary depending on the image.
    image_out = image.copy()
    image_out[dst > 0.01 * dst.max()] = [0, 0, 255]
    return image_out

def find_contours(image):
    """
    Finds contours in a binary image.
    """
    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours
