import numpy as np

def compute_depth(x_left, x_right, B, f, alpha):
    """
    B: Baseline (distance between cameras)
    f: Focal length
    alpha: Field of View (horizontal)
    """
    # 1. Calculate the disparity (pixel difference)
    disparity = abs(x_left - x_right)

    # 2. Avoid division by zero
    if disparity <= 0:
        return 0

    # 3. Triangulation logic for 3D Environments
    # This formula converts your physical camera params into a depth value
    alpha_rad = np.radians(alpha)
    # Calculate focal length in pixels based on your 640px processing width
    f_pixel = (640 / 2) / np.tan(alpha_rad / 2)

    # Depth Z = (Baseline * Focal_Length_Pixel) / Disparity
    depth = (B * f_pixel) / disparity

    return depth