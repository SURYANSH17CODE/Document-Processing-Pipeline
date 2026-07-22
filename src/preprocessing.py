# Preprocessing module placeholder
import cv2
import os


# -----------------------------
# Load Image
# -----------------------------
def load_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    return image


# -----------------------------
# Save Image
# -----------------------------
def save_image(image, output_path):
    cv2.imwrite(output_path, image)


# -----------------------------
# Resize Image
# -----------------------------
def resize_image(image, width=800):
    height, original_width = image.shape[:2]

    aspect_ratio = height / original_width
    new_height = int(width * aspect_ratio)

    # ============================================================
    # Resize Image
    # ------------------------------------------------------------
    # What?
    # Changes the dimensions (height and width) of the image.
    #
    # Why?
    # Images are often resized to reduce computation time,
    # maintain a fixed input size, or fit the requirements of
    # machine learning and OCR models.
    #
    # Expected Output:
    # - The image dimensions change.
    # - The image content remains the same.
    # - Aspect ratio should be preserved if scaling equally.
   
   
    resized = cv2.resize(image, (width, new_height))

    print("\n========== Resize Information ==========")
    print(f"Original Image Shape : {image.shape}")
    print(f"Original Width       : {image.shape[1]} pixels")
    print(f"Original Height      : {image.shape[0]} pixels")

    print(f"\nResized Image Shape  : {resized.shape}")
    print(f"Resized Width        : {resized.shape[1]} pixels")
    print(f"Resized Height       : {resized.shape[0]} pixels")

    print("Resized")
    return resized


# -----------------------------
# Convert to Grayscale
# -----------------------------
def grayscale(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return gray


# -----------------------------
# Crop Image
# -----------------------------
def crop_image(image):
    height, width = image.shape[:2]

    x_start = int(width * 0.10)
    y_start = int(height * 0.10)

    x_end = int(width * 0.90)
    y_end = int(height * 0.90)

    cropped = image[y_start:y_end, x_start:x_end]

    print("Cropped")
    return cropped


# -----------------------------
# Rotate Image
# -----------------------------
def rotate_image(image, angle=90):
    height, width = image.shape[:2]

    center = (width // 2, height // 2)

    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1)

    rotated = cv2.warpAffine(image, rotation_matrix, (width, height))

    print("Rotated")
    return rotated


# ==========================================================
# Main Program
# ==========================================================

def main():

   
    input_path = "input/00851879.png"

    output_folder = "outputs/basic_operations"

    os.makedirs(output_folder, exist_ok=True)

   
    image = load_image(input_path)

    # Save Original
    save_image(image, os.path.join(output_folder, "original.png"))

    # Resize
    resized = resize_image(image)
    save_image(resized, os.path.join(output_folder, "resized.png"))

    print("\nExpected Observation:")
    print("- The resized image should have different dimensions.")
    print("- The document should still be clearly visible.")
    print("- Only the size changes, not the document content.")
    print("- Compare the original and resized images side by side.")

    # Grayscale
    gray = grayscale(image)
    save_image(gray, os.path.join(output_folder, "grayscale.png"))

    # Crop
    cropped = crop_image(image)
    save_image(cropped, os.path.join(output_folder, "cropped.png"))

    # Rotate
    rotated = rotate_image(image)
    save_image(rotated, os.path.join(output_folder, "rotated.png"))

    print("Saved")


if __name__ == "__main__":
    main()