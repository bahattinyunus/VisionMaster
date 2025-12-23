import cv2
import matplotlib.pyplot as plt

def show_image(image, title="Image", cmap=None):
    """
    Displays an image using Matplotlib.
    """
    if len(image.shape) == 3:
        # OpenCV uses BGR, Matplotlib uses RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        plt.imshow(image_rgb)
    else:
        plt.imshow(image, cmap=cmap if cmap else 'gray')
    plt.title(title)
    plt.axis('off')
    plt.show()

def compare_images(images, titles, rows=1, cols=None, figsize=(15, 5)):
    """
    Displays multiple images side by side.
    """
    if cols is None:
        cols = len(images)
    
    plt.figure(figsize=figsize)
    for i, (img, title) in enumerate(zip(images, titles)):
        plt.subplot(rows, cols, i + 1)
        if len(img.shape) == 3:
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            plt.imshow(img, cmap='gray')
        plt.title(title)
        plt.axis('off')
    plt.tight_layout()
    plt.show()
