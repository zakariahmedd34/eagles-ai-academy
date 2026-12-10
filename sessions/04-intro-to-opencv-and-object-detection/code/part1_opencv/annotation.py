"""Step 3 - Drawing on images: lines, rectangles and text.

This is exactly how bounding boxes and labels are drawn by detectors.
"""
import cv2
import numpy as np

canvas = np.zeros((412, 412, 3), dtype=np.uint8)  # black image (height, width, 3)

yellow = (0, 255, 255)  # colors are BGR
green = (0, 255, 0)

cv2.line(canvas, (0, 0), (411, 411), green, 2)
cv2.rectangle(canvas, (100, 100), (300, 300), yellow, 3)  # top-left, bottom-right
cv2.putText(canvas, "person 0.92", (105, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, yellow, 2)

cv2.imshow("Canvas with shapes", canvas)
cv2.waitKey(0)
cv2.destroyAllWindows()
