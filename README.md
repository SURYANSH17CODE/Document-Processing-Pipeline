Observations:
Grayscale conversion simplified processing by removing color information.
Bilateral filtering reduced noise while preserving text edges.
Otsu Thresholding provided good text-to-background separation for OCR.
Morphological operations helped remove small noise and repair minor gaps in characters.
Skew correction aligned the document when required.
Document detection successfully identified and cropped the document region for perspective correction.
Limitations
Very clean documents show only limited improvement after preprocessing.
Applying every preprocessing step may slightly reduce text sharpness.
Morphological operations can slightly change character thickness.
Contour-based document detection requires a clearly visible document boundary.
Why the Final Image Looks Different
The preprocessing pipeline is designed to improve OCR readability, not preserve the original visual appearance.



The final image differs because:
Grayscale removes color information.
Bilateral filtering smooths noise while preserving text edges.
Thresholding converts the document into a high-contrast binary image.
Morphological operations remove small noise and repair broken characters.
For already clean documents, these operations may slightly smooth or thicken the text due to over-processing.



Future Improvements:
Adaptive preprocessing based on document quality.
CLAHE for better contrast enhancement.
Non-Local Means Denoising for improved noise removal.
Hough Line Transform for robust skew detection.
Deep learning-based document detection.
OCR integration with Tesseract, TrOCR, or Azure Document Intelligence.


Conclusion:
This project implements a modular document preprocessing pipeline using OpenCV, including noise removal, thresholding, morphology, skew correction, and document detection. The pipeline improves document quality and prepares images for OCR. It also demonstrates that preprocessing should be adaptive, as different documents require different levels of enhancement to achieve the best OCR performance.
