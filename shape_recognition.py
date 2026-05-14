import cv2
import numpy as np

def find_circles(mask, frame):
    """
    Finds the center (x, y) and radius (r) of the largest circular 
    object in the binary mask.
    """
    # 1. Find all contours in the mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # List to store our detected circle data [(x, y, r)]
    circles = []

    if len(contours) > 0:
        # 2. Find the largest contour (assuming it's your ball)
        c = max(contours, key=cv2.contourArea)
        
        # 3. Calculate the minimum enclosing circle
        ((x, y), radius) = cv2.minEnclosingCircle(c)
        
        # 4. Filter by a minimum radius to avoid small noise specks
        if radius > 10:
            circles.append((int(x), int(y), int(radius)))

    return circles