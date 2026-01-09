import cv2
import mediapipe as mp
from detection import *
import numpy as np
import os
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical

DATA_PATH = os.path.join("MP_DATA")
actions = np.array(['hello', 'thanks', 'I love you'])
no_sequences = 30
sequences_lenght = 30
def create_data() :
    for action in actions :
        for sequence in range(no_sequences) :
            try :
                os.makedirs(os.path.join(DATA_PATH, action, str(sequence)))
            except :
                pass

def extract_keypoint(results) :
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten()
    face = np.array([[res.x, res.y, res.z, res.visibility] for res in results.face_landmarks.landmark]).flatten()
    concat = np.concatenate([pose, face])
    if results.left_hand_landmarks and results.right_hand_landmarks :
        lh = np.array([[res.x, res.y, res.z, res.visibility] for res in results.left_hand_landmarks.landmark]).flatten()
        lr = np.array([[res.x, res.y, res.z, res.visibility] for res in results.right_hand_landmarks.landmark]).flatten()
        concat = np.concatenate([pose, face, lh, lr])
    if results.left_hand_landmarks :
        lh = np.array([[res.x, res.y, res.z, res.visibility] for res in results.left_hand_landmarks.landmark]).flatten()
        lr = np.zeros_like(lh)
        concat = np.concatenate([pose, face, lh, lr])
    if results.right_hand_landmarks :
        lr = np.array([[res.x, res.y, res.z, res.visibility] for res in results.right_hand_landmarks.landmark]).flatten()
        lh = np.zeros_like(lr)
        concat = np.concatenate([pose, face, lh, lr])

    return concat

def datas() :
    cap = cv2.VideoCapture(0)
    with mp_holistic.Holistic(min_detection_confidence = 0.5, min_tracking_confidence = 0.5) as holistic:
        for action in actions :
            for sequence in range(no_sequences) :
                for frame_num in range(sequences_lenght) :
                    ret, frame = cap.read()
                    image, results = mediapipe_detection(frame, holistic)
                    draw_landmarks(image, results)

                    if frame_num == 0 :
                        cv2.putText(image, "STARTING COLLECTION", (120, 200),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 4, cv2.LINE_AA)
                        cv2.putText(image, F"collecting frames for {action} Video number{sequence}", (15, 12),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                        cv2.imshow("Dection sign language", image)
                        cv2.waitKey(1000)
                    else :
                        cv2.putText(image, F"collecting frames for {action} Video number{sequence}", (15, 12),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                        cv2.imshow("Dection sign language", image)
                    keypoints = extract_keypoint(results)
                    npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
                    np.save(npy_path, keypoints)

                    if cv2.waitKey(10) & 0xFF == ord('q') :
                        break
    cap.release()
    cv2.destroyAllWindows() 

label_map = {num:str(label) for num, label in enumerate(actions)}
print(label_map)