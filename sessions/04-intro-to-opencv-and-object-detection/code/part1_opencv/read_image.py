"""Step 1 - Read, show and save an image with OpenCV."""
from pathlib import Path

import cv2

HERE = Path(__file__).parent
img_path = HERE / "images" / "img1.jpg"

img = cv2.imread(str(img_path))  # OpenCV loads images as BGR, not RGB
if img is None:
    raise FileNotFoundError(f"Could not read image: {img_path}")

print("Image shape (height, width, channels):", img.shape)

cv2.imshow("The original image", img)
cv2.waitKey(0)  # wait for any key press
cv2.destroyAllWindows()

# Save a copy of the image
out_path = HERE / "images" / "saved_original_image.jpg"
cv2.imwrite(str(out_path), img)
print("Saved:", out_path)
