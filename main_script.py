import sys
import os
import cv2
import numpy as np
import time
from matplotlib import pyplot as plt

# safe import of imutils with small fallback if not installed
try:
    import imutils
except Exception:
    imutils = None
    print("Warning: imutils not installed. Install with: python -m pip install imutils")
    class _ImutilsFallback:
        @staticmethod
        def resize(image, width=None, height=None, inter=cv2.INTER_AREA):
            if width is None and height is None:
                return image
            h, w = image.shape[:2]
            if width is None:
                r = height / float(h)
                dim = (int(w * r), height)
            else:
                r = width / float(w)
                dim = (width, int(h * r))
            return cv2.resize(image, dim, interpolation=inter)

        @staticmethod
        def grab_contours(cnts):
            # compatibility helper for cv.findContours return values
            if len(cnts) == 2:
                return cnts[0]
            elif len(cnts) == 3:
                return cnts[1]
            return cnts

    imutils = _ImutilsFallback()

# functions (external modules required)
try:
    import HSV_filter as hsv
    import shape_recognition as shape
    import triangulation as tri
except Exception as e:
    print("Warning: one or more project modules failed to import:", e)
    print("Make sure HSV_filter.py, shape_recognition.py and triangulation.py are in the same folder.")
    # allow script to continue so you can fix imports

# open both cameras (use CAP_DSHOW on Windows)
cap_right = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # right camera
cap_left = cv2.VideoCapture(1, cv2.CAP_DSHOW)   # left camera

# If a camera fails to open, try swapping indices or fall back to single camera
if not cap_right.isOpened() and not cap_left.isOpened():
    print("No camera opened. Trying default camera 0 without CAP_DSHOW...")
    cap_right = cv2.VideoCapture(0)
    cap_left = None
elif not cap_right.isOpened():
    print("Right camera (index 0) failed to open.")
    cap_right = None
elif not cap_left.isOpened():
    print("Left camera (index 1) failed to open.")
    cap_left = None

frame_rate = 60

B = 9 #base line 9cm
f = 6 #focal length 6mm

alpha = 56.6

# initial values
count = -1
snapshot_idx = 0

try:
    while True:
        count += 1

        # Read frames (handle missing second camera)
        if cap_right is not None:
            ret_right, frame_right = cap_right.read()
        else:
            ret_right, frame_right = False, None

        if cap_left is not None:
            ret_left, frame_left = cap_left.read()
        else:
            ret_left, frame_left = False, None

        # if both failed, break
        if (cap_right is None or not ret_right) and (cap_left is None or not ret_left):
            print("No frames received from cameras. Exiting loop.")
            break

        # If only one camera available, duplicate frame for stereo-like processing
        if frame_right is None and frame_left is not None:
            frame_right = frame_left.copy()
            ret_right = True
        if frame_left is None and frame_right is not None:
            frame_left = frame_right.copy()
            ret_left = True

        # Optional: resize for processing speed
        proc_width = 640
        frame_right = imutils.resize(frame_right, width=proc_width)
        frame_left = imutils.resize(frame_left, width=proc_width)

        # apply hsv filter (wrapped in try/except if module missing)
        try:
            mask_right = hsv.add_HSV_filter(frame_right, 1)
            mask_left = hsv.add_HSV_filter(frame_left, 0)
        except Exception as e:
            print("HSV filter failed:", e)
            mask_right = cv2.cvtColor(frame_right, cv2.COLOR_BGR2GRAY)
            _, mask_right = cv2.threshold(mask_right, 10, 255, cv2.THRESH_BINARY)
            mask_left = mask_right.copy()

        # result frame after applying HSV mask filter
        res_right = cv2.bitwise_and(frame_right, frame_right, mask=mask_right)
        res_left = cv2.bitwise_and(frame_left, frame_left, mask=mask_left)

        # shape recognition (wrapped safe)
        try:
            circles_right = shape.find_circles(mask_right, frame_right)
            circles_left = shape.find_circles(mask_left, frame_left)
        except Exception as e:
            print("shape_recognition.find_circles failed:", e)
            circles_right, circles_left = [], []

        # draw detected circles if any (assumes circles list of (x,y,r))
        vis_right = frame_right.copy()
        vis_left = frame_left.copy()
        if circles_right:
            for (x, y, r) in circles_right:
                cv2.circle(vis_right, (int(x), int(y)), int(r), (0, 255, 0), 2)
        if circles_left:
            for (x, y, r) in circles_left:
                cv2.circle(vis_left, (int(x), int(y)), int(r), (0, 255, 0), 2)

        # optional triangulation step if both detections present
        try:
            if circles_right and circles_left:
                # simple example: use first circle from each side
                xR, yR, rR = circles_right[0]
                xL, yL, rL = circles_left[0]
                # triangulation function should accept coordinates and camera params
                depth = tri.compute_depth(xL, xR, B=B, f=f, alpha=alpha) if hasattr(tri, "compute_depth") else None
                if depth is not None:
                    cv2.putText(vis_right, f"Depth: {depth:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        except Exception as e:
            print("Triangulation step failed:", e)

        # stack for display
        try:
            combined = np.hstack((vis_left, vis_right))
        except Exception:
            # fallback to showing only one if sizes mismatch
            combined = vis_right

        cv2.imshow("Stereo - left | right  (q to quit, s snapshot)", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s'):
            out_dir = os.path.join(os.path.dirname(__file__), "outputs")
            os.makedirs(out_dir, exist_ok=True)
            snap_path = os.path.join(out_dir, f"snapshot_{snapshot_idx}.png")
            cv2.imwrite(snap_path, combined)
            snapshot_idx += 1
            print("Saved snapshot:", snap_path)

finally:
    if cap_right is not None:
        cap_right.release()
    if cap_left is not None:
        cap_left.release()
    cv2.destroyAllWindows()
# ...existing code...