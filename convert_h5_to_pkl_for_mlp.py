import numpy as np
import pickle
import os
import h5py
import sys

def convert_h5_to_pkl(h5_filename='real_radar_data.h5', output_filename='data/processed/mmr_kp/pton_radar_data_mlp.pkl'):
    print(f"Loading real radar data from {h5_filename}...")
    
    # 1. Load the MATLAB HDF5 Export
    try:
        with h5py.File(h5_filename, 'r') as f:
            data = np.array(f['data'][:], dtype=np.float32)
    except FileNotFoundError:
        print(f"ERROR: Could not find {h5_filename}. Please check the filename.")
        return

    num_frames = data.shape[0]
    raw_frames = []
    
    # 2. Create the "Faked Out" Ground Truth (9 joints at origin)
    dummy_kpts = np.zeros((9, 3))
    
    print(f"Processing {num_frames} frames...")
    for i in range(num_frames):
        # Extract X, Y, Z and strip zeros
        raw_sample = data[i, :, 0:3]
        valid_mask = np.sum(np.abs(raw_sample), axis=1) > 0.0001
        real_points = raw_sample[valid_mask]
        
        if len(real_points) == 0:
            real_points = np.zeros((1, 3))
            
        # OLD:
        # indices = np.random.choice(real_points.shape[0], 512, replace=True)
        # sample_512 = real_points[indices, :] + (np.random.randn(512, 3) * 0.01)

        # NEW:
        indices = np.random.choice(real_points.shape[0], 22, replace=True)
        sample_pts = real_points[indices, :] + (np.random.randn(22, 3) * 0.01)
        
        # --- PHYSICAL COORDINATE SHIFT ---
        # NOTE: If your physical radar was placed at Z=1.0m and the human walked 
        # at Y=0.65m (like the MiliPoint paper), COMMENT THESE TWO LINES OUT!
        # If your radar was at Z=0.0m and the human at Y=2.0m, keep them active.
        sample_pts[:, 1] -= 1.35  
        sample_pts[:, 2] -= 1.0   
        
        raw_frames.append({'x': sample_pts, 'y': dummy_kpts})

    # 3. Apply Temporal Stacking (s=5)
    print("Applying s=5 Temporal Sliding Window...")
    processed_list = []
    
    for i in range(num_frames):
        new_x_blocks = []
        for j in range(5):
            if i - j >= 0:
                new_x_blocks.append(raw_frames[i-j]['x'])
            # OLD: 
            # else:
            #    new_x_blocks.append(np.zeros((512, 3)))

            # NEW:
            else:
                new_x_blocks.append(np.zeros((22, 3)))
                
        new_x = np.concatenate(new_x_blocks, axis=0) # Shape: [2560, 3]
        
        processed_list.append({
            'x': raw_frames[i]['x'],
            'new_x': new_x,
            'y': dummy_kpts
        })

    # 4. Package for the MiliPoint Pipeline
    data_map = {
        'train': processed_list, 
        'val': processed_list,
        'test': processed_list   
    }

    os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    with open(output_filename, 'wb') as f:
        pickle.dump(data_map, f)
        
    print(f"SUCCESS: Saved ready-to-evaluate dataset to {output_filename}")

if __name__ == "__main__":
    # Change this to whatever your MATLAB file is named
    convert_h5_to_pkl(h5_filename=sys.argv[1])
