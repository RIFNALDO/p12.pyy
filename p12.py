import time
import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
mp_draw = mp.solutions.drawing_utils

# Filters to cycle through
FILTERS = [None, "GRAYSCALE", "SEPIA", "NEGATIVE", "BLUR"]
current_filter = 0

# Webcam setup
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not access the webcam.")
    raise SystemExit

# Debounce and on-screen capture message state
last_action_time = 0.0
debounce_time = 1.0  # 1-second delay between actions
capture_message = ""
capture_message_until = 0.0
TOUCH_THRESHOLD = 30  # Pixel distance threshold for fingertip pinch


def apply_filter(frame, filter_type):
    if filter_type == "GRAYSCALE":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if filter_type == "SEPIA":
        sepia_matrix = np.array(
            [
                [0.272, 0.534, 0.131],
                [0.349, 0.686, 0.168],
                [0.393, 0.769, 0.189],
            ],
            dtype=np.float32,
        ).T
        sepia_frame = cv2.transform(frame, sepia_matrix)
        return np.clip(sepia_frame, 0, 255).astype(np.uint8)
    if filter_type == "NEGATIVE":
        return cv2.bitwise_not(frame)
    if filter_type == "BLUR":
        return cv2.GaussianBlur(frame, (15, 15), 0)
    return frame


def distance_px(p1, p2):
    return float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))


while True:
    success, frame = cap.read()
    if not success:
        print("Failed to read frame from webcam.")
        break

    # Mirror view for natural gesture control
    frame = cv2.flip(frame, 1)
    frame_h, frame_w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    now = time.time()

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

            def tip_xy(landmark_enum):
                lm = hand_landmarks.landmark[landmark_enum]
                return int(lm.x * frame_w), int(lm.y * frame_h)

            thumb = tip_xy(mp_hands.HandLandmark.THUMB_TIP)
            index = tip_xy(mp_hands.HandLandmark.INDEX_FINGER_TIP)
            middle = tip_xy(mp_hands.HandLandmark.MIDDLE_FINGER_TIP)
            ring = tip_xy(mp_hands.HandLandmark.RING_FINGER_TIP)
            pinky = tip_xy(mp_hands.HandLandmark.PINKY_TIP)

            for pt, color in [
                (thumb, (255, 0, 0)),
                (index, (0, 255, 0)),
                (middle, (0, 0, 255)),
                (ring, (255, 255, 0)),
                (pinky, (255, 0, 255)),
            ]:
                cv2.circle(frame, pt, 8, color, cv2.FILLED)

            # Apply current filter first so saved/shown photos match what you see
            active_filter_name = FILTERS[current_filter] or "NONE"
            output = apply_filter(frame, FILTERS[current_filter])

            index_touch = distance_px(thumb, index) < TOUCH_THRESHOLD
            other_touch = any(
                distance_px(thumb, finger) < TOUCH_THRESHOLD
                for finger in (middle, ring, pinky)
            )

            if now - last_action_time > debounce_time:
                if index_touch:
                    filename = f"picture_{int(now)}_{active_filter_name.lower()}.jpg"
                    cv2.imwrite(filename, output)
                    last_action_time = now
                    capture_message = f"Saved: {filename}"
                    capture_message_until = now + 1.5
                    print(capture_message)
                elif other_touch:
                    current_filter = (current_filter + 1) % len(FILTERS)
                    last_action_time = now
                    active_filter_name = FILTERS[current_filter] or "NONE"
                    print(f"Switched to filter: {active_filter_name}")
                    output = apply_filter(frame, FILTERS[current_filter])
            break
    else:
        active_filter_name = FILTERS[current_filter] or "NONE"
        output = apply_filter(frame, FILTERS[current_filter])

    # Real-time HUD feedback
    cv2.putText(
        output,
        f"Filter: {active_filter_name}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2,
    )
    if now < capture_message_until and capture_message:
        cv2.putText(
            output,
            capture_message,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

    cv2.imshow("Gesture-Controlled Photo App", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()