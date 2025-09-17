import face_recognition_api
import cv2
import os
import pickle
import numpy as np
import warnings
import time

# Confidence threshold (tune if needed)
CONFIDENCE_THRESHOLD = 0.7

# Create folder for unknown faces if not exists
os.makedirs("unknown-faces", exist_ok=True)

# Track last saved unknown
last_saved_time = 0
SAVE_INTERVAL = 5  # seconds

# Load classifier
fname = "classifier.pkl"
if os.path.isfile(fname):
    with open(fname, "rb") as f:
        (le, clf) = pickle.load(f)
else:
    print('\x1b[0;37;43m' + f"Classifier '{fname}' does not exist" + '\x1b[0m')
    quit()

# Webcam capture
video_capture = cv2.VideoCapture(0)

face_locations = []
face_encodings = []
predictions = []
process_this_frame = True

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    while True:
        ret, frame = video_capture.read()
        if not ret:
            print("[ERROR] Failed to grab frame from webcam.")
            break

        # Resize for speed (1/4 scale)
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

        if process_this_frame:
            face_locations = face_recognition_api.face_locations(small_frame)
            face_encodings = face_recognition_api.face_encodings(small_frame, face_locations)

            predictions = []
            for face_encoding, loc in zip(face_encodings, face_locations):
                probs = clf.predict_proba(face_encoding.reshape(1, -1)).ravel()
                maxI = np.argmax(probs)
                person = le.inverse_transform([maxI])[0]
                confidence = probs[maxI]

                if confidence >= CONFIDENCE_THRESHOLD:
                    label = f"{person.title()} ({confidence*100:.2f}%)"
                else:
                    label = "Unknown"

                    # Save unknown face only every SAVE_INTERVAL seconds
                    current_time = time.time()
                    if current_time - last_saved_time > SAVE_INTERVAL:
                        top, right, bottom, left = loc
                        top *= 4; right *= 4; bottom *= 4; left *= 4
                        face_img = frame[top:bottom, left:right]

                        filename = os.path.join("unknown-faces", f"unknown_{int(current_time)}.jpg")
                        cv2.imwrite(filename, face_img)
                        print(f"[INFO] Saved unknown face to {filename}")
                        last_saved_time = current_time

                predictions.append((label, loc))

        process_this_frame = not process_this_frame

        # Draw results
        for label, (top, right, bottom, left) in predictions:
            # Scale back face boxes
            top *= 4; right *= 4; bottom *= 4; left *= 4

            # Draw rectangle + label
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
            cv2.putText(frame, label, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 1)

        # Show video window
        cv2.imshow("Video", frame)

        # Quit with 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Cleanup
video_capture.release()
cv2.destroyAllWindows()
