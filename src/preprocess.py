import os
import sys

import cv2
import numpy as np


def load_image(image_path):
    """Load an image from disk and raise a clear error if missing."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    return image


def resize_for_ocr(image, max_dimension=1800):
    """
    Scale the image down to a manageable size for preprocessing.
    This keeps the pipeline fast while preserving enough detail for OCR.
    """
    height, width = image.shape[:2]
    scale = min(1.0, max_dimension / max(height, width))
    if scale < 1.0:
        return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    return image


def order_points(points):
    """Order four corner points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype="float32").reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")

    # The document corner closest to the origin is top-left.
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # The point with the smallest horizontal difference is top-right or bottom-left.
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def four_point_transform(image, points):
    """Warp a quadrilateral region into a straight top-down view."""
    rect = order_points(points)
    (tl, tr, br, bl) = rect

    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    max_width = max(int(width_top), int(width_bottom))

    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    max_height = max(int(height_left), int(height_right))

    dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def detect_document_contour(image):
    """
    Detect the outer document boundary before thresholding.
    This is important because perspective correction should happen before
    any strong binarization step that can break thin text strokes.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # A light blur makes edge detection less sensitive to camera noise.
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Canny edges are used to find the page boundary.
    edges = cv2.Canny(gray, 50, 150)

    # A small closing operation helps connect broken borders without thickening text.
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 0.05 * image.shape[0] * image.shape[1]:
            continue

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

        if len(approx) == 4:
            return approx

    return None


def enhance_for_ocr(image):
    """
    Improve contrast and reduce shadows while protecting thin text strokes.
    The goal is OCR readability, not visual beautification.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # A 3x3 Gaussian blur removes tiny sensor noise without blurring characters too much.
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # CLAHE improves local contrast in shadows and highlights.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Bilateral filtering preserves strong edges around text while smoothing background noise.
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    return gray


def threshold_for_ocr(gray):
    """
    Use adaptive Gaussian thresholding instead of aggressive Otsu.
    This image has uneven lighting and shadows, so adaptive thresholding
    produces better text separation for OCR than a global threshold.
    """
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10
    )


def save_image(image, output_path):
    cv2.imwrite(output_path, image)


def main():
    input_path = sys.argv[1] if len(sys.argv) > 1 else "input/91914407.png"
    output_folder = "outputs/final"
    os.makedirs(output_folder, exist_ok=True)

    print("Reading Image...")
    image = load_image(input_path)

    print("Resizing for OCR...")
    image = resize_for_ocr(image, max_dimension=1800)

    print("Correcting perspective...")
    contour = detect_document_contour(image)
    if contour is not None:
        warped = four_point_transform(image, contour)
    else:
        warped = image

    print("Enhancing contrast...")
    gray = enhance_for_ocr(warped)

    print("Thresholding for OCR...")
    binary = threshold_for_ocr(gray)

    print("Saving Final Output...")
    save_image(binary, os.path.join(output_folder, "final.png"))

    print("Pipeline Completed Successfully.")


if __name__ == "__main__":
    main()
