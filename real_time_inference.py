import cv2
import mediapipe as mp
import pickle
import numpy as np

# 🔹 Load trained model
with open('gesture_model.pkl', 'rb') as f:
    model = pickle.load(f)

# 🔹 Map labels to gesture names
label_map = {
    0: "Thumbs Up",
    1: "Peace",
    2: "Fist",
    3: "Okay",
    4: "Stop"
}

CAMERA_INDEX = 0
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
drawing_utils = mp.solutions.drawing_utils

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("❌ Camera failed to open")
    exit()

print("🎥 Starting real-time gesture recognition...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            drawing_utils.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y])

            if len(landmarks) == 42:
                prediction = model.predict([landmarks])[0]
                probs = model.predict_proba([landmarks])[0]
                confidence = max(probs)
                gesture_name = label_map.get(int(prediction), "Unknown")

                print(f"🧠 Prediction: {prediction} → {gesture_name} (Confidence: {confidence:.2f})")

                cv2.putText(frame, f"{gesture_name} ({confidence:.2f})", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Real-Time Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()