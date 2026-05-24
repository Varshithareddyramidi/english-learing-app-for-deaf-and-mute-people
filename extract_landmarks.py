import os
import cv2
import json
import torch
import numpy as np
import mediapipe as mp

def extract():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True, 
        max_num_hands=2, 
        min_detection_confidence=0.5
    )
    
    data_dir = "Indian"
    if not os.path.exists(data_dir):
        print(f"Error: {data_dir} not found. Please extract the dataset first.")
        return

    classes = sorted(os.listdir(data_dir))
    print(f"Detecting {len(classes)} classes: {classes}")
    
    with open("label_map.json", "w") as f:
        json.dump(classes, f)

    all_landmarks = []
    all_labels = []

    for label_idx, label_name in enumerate(classes):
        folder_path = os.path.join(data_dir, label_name)
        if not os.path.isdir(folder_path): continue
            
        print(f"Processing Class: {label_name}")
        images = os.listdir(folder_path)
        
        for img_name in images:
            img_path = os.path.join(folder_path, img_name)
            img = cv2.imread(img_path)
            if img is None: continue
                
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)
            
            if results.multi_hand_landmarks and results.multi_handedness:
                left_hand = [[0.0, 0.0, 0.0] for _ in range(21)]
                right_hand = [[0.0, 0.0, 0.0] for _ in range(21)]

                for idx, hand_handedness in enumerate(results.multi_handedness):
                    hand_label = hand_handedness.classification[0].label
                    hand_landmarks = results.multi_hand_landmarks[idx]
                    pts = [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]

                    if hand_label == 'Left':
                        left_hand = pts
                    elif hand_label == 'Right':
                        right_hand = pts
                
                points = left_hand + right_hand

                all_landmarks.append(points)
                all_labels.append(label_idx)

    # Convert to PyTorch tensors and save
    X = torch.tensor(all_landmarks, dtype=torch.float32)
    y = torch.tensor(all_labels, dtype=torch.long)
    
    torch.save({"X": X, "y": y, "classes": classes}, "isl_landmarks.pt")
    print(f"Successfully saved {len(all_labels)} structured hand skeletons (2 hands) to isl_landmarks.pt!")
    hands.close()

if __name__ == "__main__":
    extract()
