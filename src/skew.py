import cv2
import numpy as np
import os

def load_image(image_path):
    """
    Loads the input image.
    """

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    return image


# ============================================================
# Convert Image to Binary
# ============================================================
def threshold_image(image):
    """
    Converts image to binary using Otsu Thresholding.
    Text becomes white and background becomes black.
    """

    # Convert to grayscale if image is in color
    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Convert grayscale image to binary image
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    return binary


# ============================================================
# Detect Skew Angle
# Method Used:
# Minimum Area Bounding Rectangle
# ============================================================
def detect_skew(binary):
    """
    Detects skew angle of the document.
    """

    print("Detecting skew angle...")

    # Find coordinates of all white pixels (text)
    coordinates = np.column_stack(np.where(binary > 0))

    # Get angle of minimum area rectangle
    angle = cv2.minAreaRect(coordinates)[-1]

    # Convert OpenCV angle into usable angle
    if angle < -45:
        angle = 90 + angle

    print(f"Detected skew angle: {angle:.2f}°")

    return angle


# ============================================================
# Deskew Image
# ============================================================
def deskew(image, angle):
    """
    Rotates image while expanding the canvas
    so that no content gets cropped.
    """

    print(f"Rotating image by {-angle:.2f}° to correct...")

    # Image dimensions
    height, width = image.shape[:2]

    # Find centre of image
    center = (width / 2, height / 2)

    # Rotation matrix
    rotation_matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    # --------------------------------------------------------
    # Calculate new canvas size
    # --------------------------------------------------------

    cos = abs(rotation_matrix[0, 0])
    sin = abs(rotation_matrix[0, 1])

    new_width = int((height * sin) + (width * cos))
    new_height = int((height * cos) + (width * sin))

    # --------------------------------------------------------
    # Shift rotated image to center
    # --------------------------------------------------------

    rotation_matrix[0, 2] += (new_width / 2) - center[0]
    rotation_matrix[1, 2] += (new_height / 2) - center[1]

    # --------------------------------------------------------
    # Rotate image
    # --------------------------------------------------------

    corrected = cv2.warpAffine(

        image,                          # Input image

        rotation_matrix,                # Rotation + translation matrix

        (new_width, new_height),        # Expanded output size

        flags=cv2.INTER_CUBIC,          # Smooth interpolation

        borderMode=cv2.BORDER_REPLICATE # Fill empty borders

    )

    return corrected

def save_image(image, output_path):

    cv2.imwrite(output_path, image)

def main():

    input_path = "input/00851879.png"

    output_folder = "outputs/skew"

    os.makedirs(output_folder, exist_ok=True)

    # Load image
    image = load_image(input_path)

    # Convert to binary
    binary = threshold_image(image)

    # Detect skew angle
    angle = detect_skew(binary)

    # Correct skew
    corrected = deskew(image, angle)

    # Save images
    save_image(
        image,
        os.path.join(output_folder, "original.png")
    )

    save_image(
        corrected,
        os.path.join(output_folder, "corrected.png")
    )

    print(f"Corrected image saved to {output_folder}")

if __name__ == "__main__":
    main()