import dlib
import cv2
import numpy as np
import pickle
import os
import csv
import time
from datetime import datetime
from win32com.client import Dispatch
from scipy.spatial import distance


def speak(text):
    speak = Dispatch("SAPI.SpVoice")
    speak.Speak(text)


def recognize_face(face_descriptor, known_embeddings, labels):
    min_distance = float("inf")
    name = "Unknown"

    for i in range(len(known_embeddings)):
        dist = distance.euclidean(face_descriptor, known_embeddings[i])
        if dist < min_distance:
            min_distance = dist
            name = labels[i]

    threshold = 0.4  # Adjust this as necessary
    if min_distance > threshold:
        name = "Unknown"

    return name


# Ensure the "Attendance" directory exists
if not os.path.exists('Attendance'):
    os.makedirs('Attendance')

# Load known faces and labels
with open('data/names.pkl', 'rb') as w:
    LABELS = pickle.load(w)

with open('data/faces_data.pkl', 'rb') as f:
    KNOWN_EMBEDDINGS = pickle.load(f)
print("Shape of known embeddings:", KNOWN_EMBEDDINGS.shape)

# Initialize video and face detection
video = cv2.VideoCapture(0)
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("data/shape_predictor_68_face_landmarks.dat")
face_descriptor_model = dlib.face_recognition_model_v1(
    "data/dlib_face_recognition_resnet_model_v1.dat")

COL_NAMES = ['NAME', 'TIME']
recorded_names = set()

while True:
    ret, frame = video.read()

    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)  # Use the grayscale image for detection
    timestamp = datetime.now().strftime("%H:%M:%S")
    date = datetime.now().strftime("%d-%m-%Y")

    for face in faces:
        shape = predictor(frame, face)
        face_descriptor = face_descriptor_model.compute_face_descriptor(
            frame, shape)
        face_descriptor_np = np.array(face_descriptor)

        name = recognize_face(face_descriptor_np, KNOWN_EMBEDDINGS, LABELS)

        cv2.rectangle(frame, (face.left(), face.top()),
                      (face.right(), face.bottom()), (0, 255, 0), 2)
        cv2.putText(frame, name, (face.left(), face.top() - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Record attendance only if name is recognized and not already recorded
        if name != "Unknown" and name not in recorded_names:
            recorded_names.add(name)  # Mark this name as recorded
            attendance = [name, timestamp]

            exist = os.path.isfile(f"Attendance/Attendance_{date}.csv")
            if exist:
                with open(f"Attendance/Attendance_{date}.csv", "+a") as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow(attendance)
            else:
                with open(f"Attendance/Attendance_{date}.csv", "+a") as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow(COL_NAMES)
                    writer.writerow(attendance)

    cv2.imshow("Attendance System", frame)

    key = cv2.waitKey(1)
    if key == ord('o'):
        speak("Attendance Taken.")
        time.sleep(2)
    elif key == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
