import cv2
import mediapipe as mp
import numpy as np

cap = cv2.VideoCapture(0)

mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

# Eye landmark indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

EAR_THRESHOLD = 0.22
WINDOW_SIZE = 150  # ~5 seconds if ~30 FPS

ear_history = []

def euclidean_distance(p1, p2):
    return np.linalg.norm(p1 - p2)

def calculate_ear(eye_points):
    p1, p2, p3, p4, p5, p6 = eye_points
    
    vertical1 = euclidean_distance(p2, p6)
    vertical2 = euclidean_distance(p3, p5)
    horizontal = euclidean_distance(p1, p4)
    
    return (vertical1 + vertical2) / (2.0 * horizontal)

def get_eye_landmark(face_landmarks, eye_points, w, h):
    points = []
    for idx in eye_points:
        lm = face_landmarks.landmark[idx]
        x, y = int(lm.x * w), int(lm.y * h)  # ✅ fixed scaling
        points.append(np.array([x, y]))
    return points

with mp_face_mesh.FaceMesh() as face_mesh:

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        h, w, _ = frame.shape  # ✅ use actual frame size
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                
                # Get eye points
                left_eye = get_eye_landmark(face_landmarks, LEFT_EYE, w, h)
                right_eye = get_eye_landmark(face_landmarks, RIGHT_EYE, w, h)
                
                # Calculate EAR
                left_ear = calculate_ear(left_eye)
                right_ear = calculate_ear(right_eye)
                
                ear = min(left_ear, right_ear)  # robust
                
                # Sliding window
                ear_history.append(ear)
                if len(ear_history) > WINDOW_SIZE:
                    ear_history.pop(0)
                
                # Compute PERCLOS
                closed_frames = sum(1 for e in ear_history if e < EAR_THRESHOLD)
                perclos = (closed_frames / len(ear_history)) * 100
                
                # State detection
                if perclos < 20:
                    state = "ACTIVE"
                    color = (0, 255, 0)
                elif perclos < 40:
                    state = "DROWSY"
                    color = (0, 255, 255)
                else:
                    state = "FATIGUE"
                    color = (0, 0, 255)    
                
                # Display info
                cv2.putText(frame, f"EAR: {ear:.2f}", (30, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
                
                cv2.putText(frame, f"PERCLOS: {perclos:.1f}%", (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
                
                cv2.putText(frame, f"State: {state}", (30, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                
                # Draw mesh
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=mp_drawing.DrawingSpec(
                        color=(0, 255, 255),     
                        thickness=1,               
                        circle_radius=1           
                    ),
                    connection_drawing_spec=mp_drawing.DrawingSpec(
                        color=(0, 128, 255),     
                        thickness=1,              
                        circle_radius=1
                    )
                )
        
        cv2.imshow('Fatigue Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()