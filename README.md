# Face Mask and Emotion Detection using YOLOv8

## Overview
This project is a real-time computer vision application that detects whether a person is wearing a face mask and recognizes their facial emotion using two YOLOv8 models. The application is built with Streamlit and allows users to test the models using a webcam, images, or videos.

## Features
- Face mask detection (Mask / No Mask)
- Facial emotion detection
- Real-time webcam detection
- Image upload support
- Video upload support
- Interactive Streamlit web interface

## Technologies Used
- Python
- YOLOv8 (Ultralytics)
- Streamlit
- OpenCV
- NumPy
- Pillow

## Project Structure

```text
face-mask-emotion-detection/
│── app/
│   └── app.py
│── datasets/
│   ├── emotions/
│   └── mask/
│── models/
│   ├── emotion_best.pt
│   └── mask_best.pt
│── training/
│   ├── train_emotion.py
│   ├── train_mask.py
│   └── yolov8n.pt
│── .dockerignore
│── .gitignore
│── Dockerfile
│── README.md
│── requirements.txt
```

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd face-mask-emotion-detection
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Running the Application

Start the Streamlit application:

```bash
streamlit run app/streamlit_app.py
```

Then open your browser and go to:

```
http://localhost:8501
```

## Models

### Face Mask Detection
The face mask model detects whether a person is:
- Mask
- No Mask

### Emotion Detection
The emotion model classifies facial expressions into:
- Angry
- Disgust
- Fear
- Happy
- Sad

## Docker

Build the Docker image:

```bash
docker build -t face-mask-emotion-detection .
```

Run the container:

```bash
docker run -p 8501:8501 face-mask-emotion-detection
```

## Future Improvements
- Improve emotion detection accuracy with a larger dataset.
- Add support for more emotion classes.
- Deploy the application to the cloud.
- Optimize inference speed for real-time performance.

## Author

Jumana