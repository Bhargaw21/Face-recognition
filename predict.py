import os
import cv2
import face_recognition_api
import pickle
import numpy as np
import pandas as pd
from datetime import datetime

def get_prediction_images(prediction_dir):
    files = [x[2] for x in os.walk(prediction_dir)][0]
    l = []
    exts = [".jpg", ".jpeg", ".png"]
    for file in files:
        _, ext = os.path.splitext(file)
        if ext.lower() in exts:
            l.append(os.path.join(prediction_dir, file))
    return l

# Create unknown-faces folder if not exists
os.makedirs("unknown-faces", exist_ok=True)

fname = 'classifier.pkl'
prediction_dir = './prediction-images'
encoding_file_path = './encoded-images-data.csv'

df = pd.read_csv(encoding_file_path)
full_data = np.array(df.astype(float).values.tolist())
X = np.array(full_data[:, 1:-1])
y = np.array(full_data[:, -1:])

if os.path.isfile(fname):
    with open(fname, 'rb') as f:
        (le, clf) = pickle.load(f)
else:
    print(f"Classifier '{fname}' does not exist")
    quit()

for image_path in get_prediction_images(prediction_dir):
    print(f"\n===== Predicting faces in '{image_path}' =====")

    img = face_recognition_api.load_image_file(image_path)
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # ensure correct color format
    X_faces_loc = face_recognition_api.face_locations(rgb_img)

    faces_encodings = face_recognition_api.face_encodings(rgb_img, known_face_locations=X_faces_loc)
    print("Found {} faces in the image".format(len(faces_encodings)))

    predictions = []
    for face_encoding, loc in zip(faces_encodings, X_faces_loc):
        probs = clf.predict_proba(face_encoding.reshape(1, -1)).ravel()
        maxI = np.argmax(probs)
        person = le.inverse_transform([maxI])[0]
        confidence = probs[maxI]

        top, right, bottom, left = loc

        if confidence >= 0.75:
            label = f"{person.title()} ({confidence*100:.2f}%)"
        else:
            label = "Unknown"
            # Save cropped unknown face
            face_crop = img[top:bottom, left:right]
            if face_crop.size > 0:
                filename = f"unknown-faces/unknown_{datetime.now().strftime('%Y%m%d_%H%M%S%f')}.jpg"
                cv2.imwrite(filename, face_crop)
                print(f"Saved unknown face to {filename}")

        predictions.append((label, loc))

    print(predictions)

    # Draw boxes & labels on image
    for label, (top, right, bottom, left) in predictions:
        cv2.rectangle(img, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.rectangle(img, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
        cv2.putText(img, label, (left + 6, bottom - 6),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

    out_path = image_path.replace(".jpeg", "_output.jpg").replace(".jpg", "_output.jpg")
    cv2.imwrite(out_path, img)
    print(f"Saved annotated image to {out_path}")
