"""Step 2 - Basic image processing: resize, grayscale, blur, edge detection."""
from pathlib import Path

import cv2

img_path = Path(__file__).parent / "images" / "img1.jpg"

img = cv2.imread(str(img_path))
if img is None:
    raise FileNotFoundError(f"Could not read image: {img_path}")

print("Original shape:", img.shape)  # (height, width, channels)

resized = cv2.resize(img, (240, 280))  # note: cv2.resize takes (width, height)
print("Resized shape:", resized.shape)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(img, (15, 15), 0)  # kernel size must be odd
edges = cv2.Canny(img, 150, 300)  # low / high thresholds

cv2.imshow("Resized Image", resized)
cv2.imshow("Gray Image", gray)
cv2.imshow("Blurred Image", blurred)
cv2.imshow("Edge Image", edges)

cv2.waitKey(0)
cv2.destroyAllWindows()
