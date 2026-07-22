import cv2
import os
def load_image(image_path):

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(f"Image not found : {image_path}")

    return image


def save_image(image, output_path):

    cv2.imwrite(output_path, image)


def threshold_image(image):
    # ------------------------------------------------------------
# Thresholding
#
# What?
# Converts the grayscale image into a binary image using
# Otsu's automatic threshold selection.
#
# Why?
# Morphological operations work best on binary images where
# text and background are clearly separated.
#
# Expected Output:
# - Text becomes white.
# - Background becomes black.
# - The document is ready for morphology.
# ------------------------------------------------------------
    _, binary = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    print("Applied Threshold")

    return binary


def erosion(image):
    # ------------------------------------------------------------
# Erosion
#
# What?
# Shrinks white regions by removing pixels from their edges.
#
# Why?
# Helps remove tiny white noise and separate touching objects.
#
# Expected Output:
# - Text strokes become slightly thinner.
# - Tiny white noise disappears.
# - Fine details may reduce slightly.
# ------------------------------------------------------------

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (2, 2)
    )

    eroded = cv2.erode(
        image,
        kernel,
        iterations=1
    )

    print("Applied Erosion")

    return eroded


def dilation(image):
    # ------------------------------------------------------------
# Dilation
#
# What?
# Expands white regions by adding pixels around their edges.
#
# Why?
# Repairs thin or broken characters after thresholding.
#
# Expected Output:
# - Text becomes slightly thicker.
# - Horizontal lines become more continuous.
# - Small white noise also becomes slightly larger.
# ------------------------------------------------------------

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (2, 2)
    )

    dilated = cv2.dilate(
        image,
        kernel,
        iterations=1
    )

    print("Applied Dilation")

    return dilated


def opening(image):
    # ------------------------------------------------------------
# Opening
#
# What?
# Performs Erosion followed by Dilation.
#
# Why?
# Removes small white noise while restoring the original
# thickness of the remaining text.
#
# Expected Output:
# - Small white noise disappears.
# - Character thickness is mostly restored.
# - The document looks cleaner with minimal changes to text.
# ------------------------------------------------------------

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (2, 2)
    )

    opened = cv2.morphologyEx(
        image,
        cv2.MORPH_OPEN,
        kernel
    )

    return opened


def closing(image):
    # ------------------------------------------------------------
# Closing
#
# What?
# Performs Dilation followed by Erosion.
#
# Why?
# Repairs small gaps inside characters and reconnects
# broken text strokes.
#
# Expected Output:
# - Small gaps inside text are repaired.
# - Horizontal lines become more continuous.
# - Overall document structure is preserved.
# ------------------------------------------------------------

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (2, 2)
    )

    closed = cv2.morphologyEx(
        image,
        cv2.MORPH_CLOSE,
        kernel
    )

    return closed


def main():

    input_path = "input/00851879.png"

    output_folder = "outputs/morphology"

    os.makedirs(output_folder, exist_ok=True)

    image = load_image(input_path)

    binary = threshold_image(image)

    save_image(binary,
               os.path.join(output_folder, "binary.png"))

    eroded = erosion(binary)

    save_image(eroded,
               os.path.join(output_folder, "erosion.png"))

    dilated = dilation(binary)

    save_image(dilated,
               os.path.join(output_folder, "dilation.png"))

    opened = opening(binary)

    save_image(opened,
               os.path.join(output_folder, "opening.png"))

    closed = closing(binary)

    save_image(closed,
               os.path.join(output_folder, "closing.png"))

    print("Saved")


if __name__ == "__main__":
    main()
