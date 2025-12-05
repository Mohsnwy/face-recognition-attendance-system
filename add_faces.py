import cv2
import pickle
import numpy as np
import os
import dlib

# Load the face detector and face descriptor model
detector = dlib.get_frontal_face_detector()
shape_predictor = dlib.shape_predictor(
    "data/shape_predictor_68_face_landmarks.dat")
face_descriptor_model = dlib.face_recognition_model_v1(
    "data/dlib_face_recognition_resnet_model_v1.dat")

# Initialize video capture
video = cv2.VideoCapture(0)
name = input("Enter Your Name: ")

# Load existing face data if available
faces_data = []  # Initialize as list to allow appending
names = []

if os.path.exists('data/names.pkl') and os.path.exists('data/faces_data.pkl'):
    with open('data/names.pkl', 'rb') as f:
        names = pickle.load(f)
    with open('data/faces_data.pkl', 'rb') as f:
        # Convert to list to allow appending
        faces_data = pickle.load(f).tolist()
else:
    faces_data = []  # Create an empty list if no previous data is found
    names = []

frame_count = 0  # Counter for frames processed
detected_frame_count = 0  # Counter for frames with detected faces

while True:
    ret, frame = video.read()
    if not ret:
        break

    frame_count += 1  # Increment frame counter
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)  # Use the grayscale image for face detection

    # Only display frame count when faces are detected
    if len(faces) > 0:
        detected_frame_count += 1
        cv2.putText(frame, f'Detected Frames: {detected_frame_count}', (
            10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, f'Detected Faces: {len(faces)}', (
            10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    for face in faces:
        # Get the landmarks of the detected face
        shape = shape_predictor(gray, face)  # Use the grayscale frame here
        face_descriptor = face_descriptor_model.compute_face_descriptor(
            frame, shape)
        faces_data.append(np.array(face_descriptor))  # Store as numpy array
        names.append(name)

        # Draw rectangle around the face
        cv2.rectangle(frame, (face.left(), face.top()),
                      (face.right(), face.bottom()), (50, 50, 255), 2)

    cv2.imshow("Frame", frame)
    k = cv2.waitKey(1)
    if k == ord('q') or detected_frame_count >= 100:
        break

video.release()
cv2.destroyAllWindows()

# Convert faces_data to a numpy array before saving
faces_data = np.array(faces_data)

# Save names and face descriptors, preserving previous data
if not os.path.exists('data/'):
    os.makedirs('data/')

with open('data/names.pkl', 'wb') as f:
    pickle.dump(names, f)

with open('data/faces_data.pkl', 'wb') as f:
    pickle.dump(faces_data, f)
