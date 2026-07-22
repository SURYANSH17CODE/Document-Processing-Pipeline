import cv2
import numpy as np
import os


# ============================================================
# Load Image
# ============================================================
def load_image(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    return image


# ============================================================
# Preprocess Image
# ============================================================
def preprocess_image(image):

    if len(image.shape) == 2:
        gray = image
    elif len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif len(image.shape) == 3 and image.shape[2] == 1:
        gray = image[:, :, 0]
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # Detect document edges
    edges = cv2.Canny(
        blurred,
        30,
        100
    )

    # Connect broken edges
    kernel = np.ones((5, 5), np.uint8)

    edges = cv2.dilate(
        edges,
        kernel,
        iterations=2
    )

    edges = cv2.erode(
        edges,
        kernel,
        iterations=1
    )

    return gray, blurred, edges


# ============================================================
# Detect Document Contour
# ============================================================
def find_document_contour(edges, original_image):

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    print(f"Contours Found : {len(contours)}")

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 50000:
            continue

        perimeter = cv2.arcLength(
            contour,
            True
        )

        epsilon = 0.02 * perimeter

        approx = cv2.approxPolyDP(
            contour,
            epsilon,
            True
        )

        print(
            f"Area : {int(area)} | Vertices : {len(approx)}"
        )

        if len(approx) == 4:

            contour_image = original_image.copy()

            cv2.drawContours(
                contour_image,
                [approx],
                -1,
                (0, 255, 0),
                3
            )

            print("Document Detected")

            return approx, contour_image

    raise ValueError("Document contour not found.")


# ============================================================
# Order Points
# ============================================================
def order_points(points):

    points = points.reshape(4, 2).astype("float32")

    rect = np.zeros((4, 2), dtype="float32")

    s = points.sum(axis=1)

    rect[0] = points[np.argmin(s)]
    rect[2] = points[np.argmax(s)]

    diff = np.diff(points, axis=1)

    rect[1] = points[np.argmin(diff)]
    rect[3] = points[np.argmax(diff)]

    return rect


# ============================================================
# Perspective Transform
# ============================================================
def four_point_transform(image, points):

    rect = order_points(points)

    (tl, tr, br, bl) = rect

    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)

    max_width = max(
        int(width_top),
        int(width_bottom)
    )

    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)

    max_height = max(
        int(height_left),
        int(height_right)
    )

    destination = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1]
        ],
        dtype="float32"
    )

    matrix = cv2.getPerspectiveTransform(
        rect,
        destination
    )

    warped = cv2.warpPerspective(
        image,
        matrix,
        (max_width, max_height)
    )

    return warped


# ============================================================
# Save Image
# ============================================================
def save_image(image, path):

    cv2.imwrite(path, image)
    # ============================================================
# Main
# ============================================================
def main():

    input_path = "input/91914407.png"

    output_folder = "outputs/document_detection"

    os.makedirs(
        output_folder,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load Image
    # --------------------------------------------------------
    image = load_image(input_path)

    # --------------------------------------------------------
    # Preprocess
    # --------------------------------------------------------
    gray, blurred, edges = preprocess_image(image)

    save_image(
        gray,
        os.path.join(
            output_folder,
            "gray.png"
        )
    )

    save_image(
        blurred,
        os.path.join(
            output_folder,
            "blurred.png"
        )
    )

    save_image(
        edges,
        os.path.join(
            output_folder,
            "edges.png"
        )
    )

    # --------------------------------------------------------
    # Detect Document
    # --------------------------------------------------------
    try:
        contour, contour_image = find_document_contour(
            edges,
            image
        )
    except ValueError:
        contour = None
        contour_image = image.copy()

    save_image(
        contour_image,
        os.path.join(
            output_folder,
            "contours.png"
        )
    )

    # --------------------------------------------------------
    # Perspective Transform
    # --------------------------------------------------------
    if contour is not None:
        warped = four_point_transform(
            image,
            contour
        )
    else:
        warped = image

    save_image(
        warped,
        os.path.join(
            output_folder,
            "cropped_document.png"
        )
    )

    # --------------------------------------------------------
    # Save Original
    # --------------------------------------------------------
    save_image(
        image,
        os.path.join(
            output_folder,
            "original.png"
        )
    )

    print("\n=================================")
    print("Document Detection Successful")
    print("=================================")
    print(f"Outputs saved in : {output_folder}")


# ============================================================
# Run
# ============================================================
if __name__ == "__main__":
    main()

