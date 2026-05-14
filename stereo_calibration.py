import numpy as np
import cv2
import glob
import os

# ---------- 1. Settings ----------
CHESSBOARD_SIZE = (9, 6)  # Internal corners (Width-1, Height-1)
SQUARE_SIZE = 25          # Millimeters

# Path to your saved images
PATH_L = 'calibration_data/left/*.png'
PATH_R = 'calibration_data/right/*.png'

# Prepare object points (0,0,0), (1,0,0), (2,0,0) ... based on square size
objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

objpoints = [] # 3d points in real world space
imgpoints_l = [] # 2d points in image plane (Left)
imgpoints_r = [] # 2d points in image plane (Right)

# ---------- 2. Load Images ----------
images_l = sorted(glob.glob(PATH_L))
images_r = sorted(glob.glob(PATH_R))

print(f"Found {len(images_l)} pairs. Processing...")

for img_l, img_r in zip(images_l, images_r):
    imgL = cv2.imread(img_l)
    imgR = cv2.imread(img_r)
    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

    # Find the chessboard corners
    retL, cornersL = cv2.findChessboardCorners(grayL, CHESSBOARD_SIZE, None)
    retR, cornersR = cv2.findChessboardCorners(grayR, CHESSBOARD_SIZE, None)

    if retL and retR:
        objpoints.append(objp)
        
        # Refine corner locations for better accuracy
        term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        cornersL = cv2.cornerSubPix(grayL, cornersL, (11, 11), (-1, -1), term)
        cornersR = cv2.cornerSubPix(grayR, cornersR, (11, 11), (-1, -1), term)
        
        imgpoints_l.append(cornersL)
        imgpoints_r.append(cornersR)
        
        # Visualization
        cv2.drawChessboardCorners(imgL, CHESSBOARD_SIZE, cornersL, retL)
        cv2.imshow('Corner Detection', imgL)
        cv2.waitKey(100)

cv2.destroyAllWindows()

# ---------- 3. The Math (Calibration) ----------
print("Calculating Intrinsic Parameters...")
retL, mtxL, distL, rvecsL, tvecsL = cv2.calibrateCamera(objpoints, imgpoints_l, grayL.shape[::-1], None, None)
retR, mtxR, distR, rvecsR, tvecsR = cv2.calibrateCamera(objpoints, imgpoints_r, grayR.shape[::-1], None, None)

print("Calculating Stereo Extrinsics (Baseline & Rotation)...")
flags = cv2.CALIB_FIX_INTRINSIC
criteria_stereo = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)

retS, mtxL, distL, mtxR, distR, R, T, E, F = cv2.stereoCalibrate(
    objpoints, imgpoints_l, imgpoints_r, mtxL, distL, mtxR, distR,
    grayL.shape[::-1], criteria=criteria_stereo, flags=flags)

# ---------- 4. Save the Result ----------
print(f"✅ Calibration complete! RMS Error: {retS}")
np.savez('stereo_calibration.npz', mtxL=mtxL, distL=distL, mtxR=mtxR, distR=distR, R=R, T=T)
print("File saved as: stereo_calibration.npz")