## Face Recognition Attendance System

An automated attendance management system using deep learning-based face recognition. The system uses pretrained models for real-time face detection, landmark detection, and recognition with text-to-speech feedback for enhanced user interaction.

## Features

- **Real-time Face Recognition**: Detects and recognizes faces in live video streams
- **Automated Attendance**: Automatically marks attendance with timestamp
- **High Accuracy**: Achieves 96% accuracy using ResNet-based 128-dimensional face embeddings
- **Persistent Storage**: Uses pickle for data storage with automatic file creation

## Technology Stack

- **Python**: Core programming language
- **dlib**: Face detection, landmark detection, and face recognition
- **OpenCV**: Real-time video processing
- **ResNet**: Pre-trained model for face embeddings
- **Euclidean Distance**: For face matching and recognition

## Prerequisites

- Python 3.12
- Webcam/Camera
- Windows OS (for the provided dlib wheel file)

## Dependencies

Install the required dependencies:

```bash
pip install -r requirements.txt

pip install "dlib-19.24.99-cp312-cp312-win_amd64.whl"
```

## Usage:

Run the face registration script to add new faces: python add_faces.py
Run the attendance recognition script to take the attendance: python test.py

Attendance records are saved in the attendance folder with timestamp
Press Q to quit the application
