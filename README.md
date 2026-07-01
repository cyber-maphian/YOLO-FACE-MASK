YOLOv8 Face mask detection with OpenCV
A lightweight and efficient real time face mask detection application utilizing Ultralytics YOLOv8n-face and OpenCV. This project leverages OpenCV for video loading and preprocessing, and the YOLOv8 nano face-configured model for high-accuracy face bounding box detection.

🚀 Features
High Performance: Uses the optimized YOLOv8n-face model for fast and accurate face detection.

Simple Pipeline: OpenCV handles robust camera I/O and preprocessing, keeping the codebase lightweight.

Visual Output: Automatically draws bounding boxes around detected faces and saves the annotated result if you want a screenshot.


📁 File Structure
Plaintext
Real Time Face Detection/
│
├── detect.py
├── train.py
├── data.yaml          # Main inference and detection script
└── README.md          # Project documentation
└── yolov8n-face.pt    # Yolo face detection model

🛠️ Prerequisites & Installation
Make sure you have Python 3.8 or higher installed.

Clone or navigate to the repository:

Bash
cd yolo-face-mask
Install the required dependencies:
You will need opencv-python for image manipulation and ultralytics to run the YOLOv8 model.

Bash
pip install opencv-python ultralytics

Run the detection script:

Bash
python detect.py


🔍 How It Works
video Loading: OpenCV reads the input video and prepares the pixel arrays.

Model Inference: The video is passed through the pre-trained yolov8n-face model, which predicts the coordinates of faces.

