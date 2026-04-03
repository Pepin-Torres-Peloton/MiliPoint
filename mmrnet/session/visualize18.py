import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

def make_video_18pt(x, filename):
    rotation_matrix = R.from_euler('Z', -90, degrees=True)
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    videowriter = cv2.VideoWriter(filename, fourcc, 25.0, (720, 360), True)
    
    scale = 10**(np.log10(np.max(x)).astype(int))
    x = x / scale
    
    # --- DEFINE THE 18-POINT SKELETON CONNECTIONS ---
    # 0:NOSE, 1:NECK, 2:R_SHOULDER, 3:R_ELBOW, 4:R_WRIST, 5:L_SHOULDER, 
    # 6:L_ELBOW, 7:L_WRIST, 8:R_HIP, 9:R_KNEE, 10:R_ANKLE, 11:L_HIP, 
    # 12:L_KNEE, 13:L_ANKLE, 14:R_EYE, 15:L_EYE, 16:R_EAR, 17:L_EAR
    bones = [
        # Face / Head
        (0, 14), (14, 16),  # Nose -> R Eye -> R Ear
        (0, 15), (15, 17),  # Nose -> L Eye -> L Ear
        (0, 1),             # Nose to Neck
        
        # Torso
        (1, 2), (1, 5),     # Neck to Shoulders
        (2, 8), (5, 11),    # Shoulders to Hips
        (8, 11),            # Hip to Hip
        
        # Right Arm
        (2, 3), (3, 4),     # R Shoulder -> R Elbow -> R Wrist
        
        # Left Arm
        (5, 6), (6, 7),     # L Shoulder -> L Elbow -> L Wrist
        
        # Right Leg
        (8, 9), (9, 10),    # R Hip -> R Knee -> R Ankle
        
        # Left Leg
        (11, 12), (12, 13)  # L Hip -> L Knee -> L Ankle
    ]

    try:
        for pts_x in tqdm(x, desc=f'{filename}', total=x.shape[0]):
            
            # Calculate views
            pts_xleft = rotation_matrix.apply(pts_x - [0, 1.5, 0]) + [1, 1.5, 0]  # left view
            pts_x_front = pts_x + [-1, 0, 0]                                      # front view

            # Concatenate views: Indices 0-17 are Front, Indices 18-35 are Left
            pts_combined = np.concatenate((pts_x_front, pts_xleft))

            # Project to 2D image coordinates
            pts_2d = (pts_combined[:, (0, 2)] * [180, -180] + [360, 180]).astype(int)

            # Create white canvas
            image = 255 * np.ones((360, 720, 3)).astype(np.uint8)
            
            # --- 1. DRAW THE BONES ---
            # Loop twice: offset=0 for front view, offset=18 for left view
            for offset in [0, 18]:
                for start_idx, end_idx in bones:
                    pt1 = tuple(pts_2d[start_idx + offset])
                    pt2 = tuple(pts_2d[end_idx + offset])
                    cv2.line(image, pt1, pt2, (0, 0, 200), 2) 

            # --- 2. DRAW THE JOINTS ---
            for (ox, oy) in pts_2d:
                cv2.circle(image, (int(ox), int(oy)), 4, (255, 0, 0), -1) 

            videowriter.write(image)
            
    except KeyboardInterrupt:
        print("\nVideo generation interrupted by user.")
    finally:
        videowriter.release()
        print(f"Successfully saved video to {filename}")

# Example usage:
# model_output_18 = np.load('human_skeleton_output_18pt.npy')
# make_video_18pt(model_output_18, 'output_18pt_visualization.avi')