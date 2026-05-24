import numpy as np

def normalize_and_extract_features(landmarks):
    """
    Converts 42 raw (x,y,z) coordinates (Left Hand + Right Hand) into a robust 
    normalized 1D feature vector that is translation and scale invariant.
    
    Expected input: Flat list of 42 * 3 = 126 floats or a list of 42 lists of [x,y,z].
    Returns: A 1D numpy array of geometric features.
    """
    # Ensure shape is (42, 3)
    pts = np.array(landmarks).reshape(42, 3)
    
    left_hand = pts[:21]
    right_hand = pts[21:]
    
    def extract_hand_features(hand_pts):
        # If hand is entirely zeros (missing), return zero features
        if np.all(hand_pts == 0):
            # 21 points * 3 coords + 5 distances + 15 angles = 83 features per hand
            return np.zeros(83)
            
        # 1. Translation Invariance: Shift relative to wrist (point 0)
        wrist = hand_pts[0]
        shifted = hand_pts - wrist
        
        # 2. Scale Invariance: Normalize by the maximum bound distance
        max_dist = np.max(np.linalg.norm(shifted, axis=1))
        # Prevent division by zero
        if max_dist > 0:
            normalized = shifted / max_dist
        else:
            normalized = shifted
            
        # Flatten the 3D coordinates (21 * 3 = 63 features)
        coord_features = normalized.flatten()
        
        # 3. Geometric Features: Euclidean distances from wrist to fingertips 
        # (Indices 4: Thumb, 8: Index, 12: Middle, 16: Ring, 20: Pinky)
        fingertips = [4, 8, 12, 16, 20]
        distances = []
        for tip in fingertips:
            # Distance from wrist (which is now at 0,0,0) to fingertip
            dist = np.linalg.norm(normalized[tip]) 
            distances.append(dist)
            
        distances = np.array(distances) # 5 features
        
        # 4. Angle Features: Angles between consecutive bones for each finger
        # Each finger has 4 bones (5 joints). Angles at 3 middle joints.
        # Thumb: 0-1-2-3-4 -> joints 1, 2, 3
        # Index: 0-5-6-7-8 -> joints 5, 6, 7
        # Middle: 0-9-10-11-12 -> joints 9, 10, 11
        # Ring: 0-13-14-15-16 -> joints 13, 14, 15
        # Pinky: 0-17-18-19-20 -> joints 17, 18, 19
        fingers = [
            [0, 1, 2, 3, 4],
            [0, 5, 6, 7, 8],
            [0, 9, 10, 11, 12],
            [0, 13, 14, 15, 16],
            [0, 17, 18, 19, 20]
        ]
        
        angles = []
        for finger in fingers:
            for j in range(1, 4): # Joints 1, 2, 3 in the subset
                idx_prev, idx_curr, idx_next = finger[j-1], finger[j], finger[j+1]
                v1 = normalized[idx_prev] - normalized[idx_curr]
                v2 = normalized[idx_next] - normalized[idx_curr]
                
                n1 = np.linalg.norm(v1)
                n2 = np.linalg.norm(v2)
                
                if n1 == 0 or n2 == 0:
                    cos_angle = 1.0
                else:
                    cos_angle = np.dot(v1, v2) / (n1 * n2)
                    cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angles.append(cos_angle)
                
        angles = np.array(angles) # 15 features
        
        # Total per hand: 63 (coords) + 5 (distances) + 15 (angles) = 83 features
        return np.concatenate([coord_features, distances, angles])

    left_features = extract_hand_features(left_hand)
    right_features = extract_hand_features(right_hand)
    
    # 4. Cross-Hand Features (Distance between two wrists if both hands are present)
    has_left = not np.all(left_hand == 0)
    has_right = not np.all(right_hand == 0)
    
    if has_left and has_right:
        wrist_dist = np.linalg.norm(left_hand[0] - right_hand[0])
    else:
        wrist_dist = 0.0
        
    # Total combined features: 68 (Left) + 68 (Right) + 1 (Cross) = 137 features
    final_vector = np.concatenate([left_features, right_features, [wrist_dist]])
    
    return final_vector
