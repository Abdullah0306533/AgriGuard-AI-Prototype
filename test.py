"""Standalone PaddleOCR smoke test for local image OCR experiments."""

from paddleocr import PaddleOCR
import cv2

ocr = PaddleOCR(lang="en")

img = cv2.imread(r"C:\Users\Pc\Pictures\Screenshots\hh.png")  # any image with text

result = ocr.predict(img)

print(result)
