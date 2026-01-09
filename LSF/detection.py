import mediapipe as mp
import cv2

mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic
def mediapipe_detection(image, model) :
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    return image, results

def draw_landmarks(image, results) :
    mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION,
                                  mp_drawing.DrawingSpec(thickness=1,circle_radius=1, color=(0, 255, 0)),
                                  mp_drawing.DrawingSpec(thickness=1,circle_radius=1, color=(0, 255, 0))
                                  )
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                                  mp_drawing.DrawingSpec(thickness=2,circle_radius=2, color=(0, 255, 0)),
                                  mp_drawing.DrawingSpec(thickness=2,circle_radius=2, color=(0, 255, 0)))
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                                  mp_drawing.DrawingSpec(thickness=2,circle_radius=2, color=(0, 255, 0)),
                                  mp_drawing.DrawingSpec(thickness=2,circle_radius=2, color=(0, 255, 0)))
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                                  mp_drawing.DrawingSpec(thickness=2,circle_radius=2, color=(0, 255, 0)),
                                  mp_drawing.DrawingSpec(thickness=2,circle_radius=2, color=(0, 255, 0)),
                                  )