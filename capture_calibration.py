import cv2
import os
import time

# ---------- settings (Matched to your Main Script) ----------
# Your main script uses 0 and 1 with CAP_DSHOW
LEFT_INDEX = 1  
RIGHT_INDEX = 0 

# Anti-lag settings for VivoBook 15 stability
# Using 640x480 as per your main script's proc_width
FRAME_W = 640
FRAME_H = 480

# Create directories for saving chessboard images
for folder in ['calibration_data/left', 'calibration_data/right']:
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)

def main():
    print("📸 Initializing Cameras using CAP_DSHOW...")
    
    # We use your main script's method of opening cameras
    cap_right = cv2.VideoCapture(RIGHT_INDEX, cv2.CAP_DSHOW)
    cap_left = cv2.VideoCapture(LEFT_INDEX, cv2.CAP_DSHOW)

    # Set resolution
    cap_right.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap_right.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap_left.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap_left.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    
    # Set buffer to 1 to prevent lagging during capture
    cap_right.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap_left.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap_right.isOpened() or not cap_left.isOpened():
        print("❌ Error: Could not open cameras. Ensure the Main Script is fully closed!")
        return

    print("✅ Cameras Connected! Press 's' to save a pair, 'q' to quit.")
    
    count = 0
    while True:
        ret_r, frame_r = cap_right.read()
        ret_l, frame_l = cap_left.read()

        if not ret_r or not ret_l:
            continue

        # Combine for side-by-side view (matching your main script's hstack logic)
        view = cv2.hconcat([frame_l, frame_r])
        
        # Add info text
        cv2.putText(view, f"Pairs Saved: {count}", (30, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        cv2.imshow("Calibration Capture - PetakMV25", view)

        # Use 33ms delay for a smooth ~30 FPS capture
        key = cv2.waitKey(33) & 0xFF
        
        if key == ord('s'):
            filename = f'img_{count:03d}.png'
            cv2.imwrite(f'calibration_data/left/{filename}', frame_l)
            cv2.imwrite(f'calibration_data/right/{filename}', frame_r)
            print(f"Captured Pair {count}")
            count += 1
            
        elif key == ord('q'):
            break

    cap_right.release()
    cap_left.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()