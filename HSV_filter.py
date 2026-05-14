import cv2
import numpy as np

def add_HSV_filter(frame, camera):
    # 1. Blurring to reduce noise - essential for smooth masks
    blur = cv2.GaussianBlur(frame, (5, 5), 0)

    # 2. Convert BGR (OpenCV default) to HSV
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # 3. Define Universal Red Limits (Hue: 0-10 or 160-180)
    # Using the lower red spectrum for simplicity
    l_b = np.array([0, 120, 70])   # Lower: Subtle Red/Orange
    u_b = np.array([10, 255, 255]) # Upper: Bright Pure Red
    
    # 4. Apply the mask
    # We use the same range for both cameras to ensure consistent depth 
    # unless one camera is significantly darker/brighter than the other.
    mask = cv2.inRange(hsv, l_b, u_b)

    # 5. Morphological operations
    # Opening (Erode then Dilate) removes small white noise specks
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)
    
    # Closing (Dilate then Erode) fills small holes inside the object
    mask = cv2.dilate(mask, None, iterations=1)
    mask = cv2.erode(mask, None, iterations=1)

    return mask