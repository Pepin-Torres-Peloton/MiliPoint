import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

def make_video(x, y, filename):
    rotation_matrix = R.from_euler('Z', -90, degrees=True)
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    videowriter = cv2.VideoWriter(filename, fourcc, 25.0, (720, 360), True)
    
    scale = 10**(np.log10(np.max(x)).astype(int))
    x = x / scale
    
    # --- DEFINE THE SKELETON CONNECTIONS ---
    # 0:R_SHOULDER, 1:R_ELBOW, 2:L_SHOULDER, 3:L_ELBOW, 
    # 4:R_HIP, 5:R_KNEE, 6:L_HIP, 7:L_KNEE, 8:HEAD
    bones = [
        (0, 2),         # Shoulder to Shoulder
        (0, 1),         # Right Arm
        (2, 3),         # Left Arm
        (0, 4), (2, 6), # Torso (Shoulders to Hips)
        (4, 6),         # Hip to Hip
        (4, 5),         # Right Leg
        (6, 7)          # Left Leg
    ]

    try:
        for pts_x in tqdm(x, desc=f'{filename}', total=x.shape[0]):
            
            # Calculate views
            pts_xleft = rotation_matrix.apply(pts_x - [0, 1.5, 0]) + [1, 1.5, 0]  # left view
            pts_x_front = pts_x + [-1, 0, 0]                                      # front view

            # Concatenate views: Indices 0-8 are Front, Indices 9-17 are Left
            pts_combined = np.concatenate((pts_x_front, pts_xleft))

            # Project to 2D image coordinates
            pts_2d = (pts_combined[:, (0, 2)] * [180, -180] + [360, 180]).astype(int)

            # Create white canvas
            image = 255 * np.ones((360, 720, 3)).astype(np.uint8)
            
            # --- 1. DRAW THE BONES ---
            for offset in [0, 9]:
                # Draw standard bones
                for start_idx, end_idx in bones:
                    pt1 = tuple(pts_2d[start_idx + offset])
                    pt2 = tuple(pts_2d[end_idx + offset])
                    cv2.line(image, pt1, pt2, (0, 0, 200), 2) 
                
                # --- DRAW THE CUSTOM NECK ---
                head_pt = tuple(pts_2d[8 + offset])
                r_shoulder = pts_2d[0 + offset]
                l_shoulder = pts_2d[2 + offset]
                
                # Find the midpoint between the two shoulders
                mid_shoulder = (
                    int((r_shoulder[0] + l_shoulder[0]) / 2),
                    int((r_shoulder[1] + l_shoulder[1]) / 2)
                )
                
                # Draw the line from the head to the center of the shoulders
                cv2.line(image, head_pt, mid_shoulder, (0, 0, 200), 2)

            # --- 2. DRAW THE JOINTS ---
            for (ox, oy) in pts_2d:
                cv2.circle(image, (int(ox), int(oy)), 4, (255, 0, 0), -1) 

            videowriter.write(image)
            
    except KeyboardInterrupt:
        print("\nVideo generation interrupted by user.")
    finally:
        videowriter.release()