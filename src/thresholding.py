
import cv2
import os 


def _to_grayscale(image):
    if len(image.shape) == 2:
        return image
    if len(image.shape) == 3 and image.shape[2] == 1:
        return image[:, :, 0]
    if len(image.shape) == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if len(image.shape) == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def load_image(image_path):
    
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    return image


# -----------------------------
# Gaussian Blur
# -----------------------------
def gaussian_blur(image):
# What?
# Smooths the entire image by averaging nearby pixels using
# a Gaussian (weighted) distribution.

# Why?
# Helps reduce small random background noise before
# thresholding.
#
# Without it:
# Tiny noise may remain and affect later preprocessing steps.
#
# Expected Output:
# - Background noise reduces slightly.
# - The entire image becomes smoother.
# - Text edges become slightly blurred because the whole
#   image is smoothed.
# ------------------------------------------------------------
    
    blurred = cv2.GaussianBlur(image, (5, 5), 0)

    print("Applied Gaussian Blur")

    return blurred


# -----------------------------
# Median Blur 
# -----------------------------
def median_blur(image):
  
#
# What?
# Replaces each pixel with the median value of neighboring
# pixels instead of the average.
#
# Why?
# Removes isolated black and white noise (Salt & Pepper Noise)
# while preserving most edges.
#
# Without it:
# Small isolated noisy pixels remain in the image.
#
# Expected Output:
# - Many isolated black dots disappear.
# - The document looks cleaner.
# - Thin text may become slightly lighter because some fine
#   details are removed.
# ------------------------------------------------------------
    blurred = cv2.medianBlur(image, 5)

    print("Applied Median Blur")

    return blurred


# -----------------------------
# Bilateral Filter
# -----------------------------
def bilateral_filter(image):
  
# What?
# Removes noise while preserving strong edges.
#
# Why?
# Smooths only similar neighboring pixels without blurring
# text boundaries.
#
# Without it:
# Either more noise remains or text edges become blurrier
# with other filters.
#
# Expected Output:
# - Background noise decreases.
# - Text edges remain sharp.
# - Characters stay clearer than Gaussian and Median Blur.
# - Best noise removal method for this document and OCR.
# ------------------------------------------------------------
    filtered = cv2.bilateralFilter(image, 9, 75, 75)

    return filtered
# -----------------------------
# Global Threshold
# -----------------------------
def global_threshold(image):
   
# What?
# Converts the grayscale image into a binary image using
# one fixed threshold value.
#
# Why?
# Separates foreground (text) from background using the
# same threshold for every pixel.
#
# Without it:
# The image would remain grayscale instead of becoming
# black and white.
#
# Expected Output:
# - The document becomes black and white.
# - Text becomes easier to separate.
# - Some background noise may still remain because one
#   threshold is used for the whole image.
# ------------------------------------------------------------

   
    gray = _to_grayscale(image)

    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    print("Applied Global Threshold")

    return thresh
# -----------------------------
# Adaptive Mean Threshold
# -----------------------------
def adaptive_mean_threshold(image):

    
    gray = _to_grayscale(image)
# What?
# Calculates a different threshold for every small region
# using the average (mean) intensity of neighboring pixels.
#
# Why?
# Useful when different parts of the document have uneven
# lighting.
#
# Without it:
# A single global threshold may not work well on documents
# with shadows or brightness changes.
#
# Expected Output:
# - Different regions use different thresholds.
# - Text remains visible.
# - More background noise and black dots may appear.
# - Not the best result for this document.
# ------------------------------------------------------------
    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    print("Applied Adaptive Mean Threshold")

    return thresh
# -----------------------------
# Adaptive Gaussian Threshold
# -----------------------------
def adaptive_gaussian_threshold(image):
# What?
# Calculates a local threshold using a weighted Gaussian
# average of neighboring pixels.
#
# Why?
# Gives more importance to nearby pixels and handles uneven
# lighting better than Adaptive Mean.
#
# Without it:
# Thresholding may become less accurate in images with
# varying illumination.
#
# Expected Output:
# - Text remains visible.
# - Local thresholding is applied across the document.
# - Background may still contain many black dots.
# - Better for uneven lighting, but not the best for this
#   sample document.
# ------------------------------------------------------------
    gray = _to_grayscale(image)

    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    print("Applied Adaptive Gaussian Threshold")

    return thresh
# -----------------------------
# Otsu Threshold
# -----------------------------
def otsu_threshold(image):
# What?
# Automatically calculates the best threshold value based
# on the image histogram.
#
# Why?
# Eliminates the need to manually choose a threshold and
# usually produces a cleaner binary image.
#
# Without it:
# A manually selected threshold may not separate text and
# background as effectively.
#
# Expected Output:
# - Automatically selects the optimal threshold.
# - Produces a clean binary document.
# - Background becomes cleaner while text remains readable.
# - Best thresholding method for this sample document.
# ------------------------------------------------------------
    
    gray = _to_grayscale(image)

    
    _, thresh = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return thresh

def save_image(image, path):
    
    cv2.imwrite(path, image)
    print(f"Saved image to {path}")
def main():

    input_path = "input/00851879.png"

    output_folder = "outputs/thresholding"

    os.makedirs(output_folder, exist_ok=True)

    image = load_image(input_path)

    gaussian = gaussian_blur(image)
    save_image(gaussian, os.path.join(output_folder, "gaussian.png"))

    median = median_blur(image)
    save_image(median, os.path.join(output_folder, "median.png"))

    bilateral = bilateral_filter(image)
    save_image(bilateral, os.path.join(output_folder, "bilateral.png"))

    global_thresh = global_threshold(image)
    save_image(global_thresh, os.path.join(output_folder, "global.png"))

    adaptive_mean = adaptive_mean_threshold(image)
    save_image(adaptive_mean, os.path.join(output_folder, "adaptive_mean.png"))

    adaptive_gaussian = adaptive_gaussian_threshold(image)
    save_image(adaptive_gaussian, os.path.join(output_folder, "adaptive_gaussian.png"))

    otsu = otsu_threshold(image)
    save_image(otsu, os.path.join(output_folder, "otsu.png"))

    print("Saved")


if __name__ == "__main__":
    main()