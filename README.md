# Bale Detection and Counting System

This project is a **computer vision application** that detects and counts hay bales in real-time video feeds or uploaded images using a **custom-trained YOLOv8 model**.

It provides a Flask-based web interface that displays:

- **Real-time bale detection and bounding boxes**
- **Live bale count updates**
- **Automatic JSON logging of detection results**

---

## Features

- Detects bales in **images, videos, or live camera feeds**
- Uses a trained **YOLOv8m model**
- Counts bales **only above a confidence threshold (≥ 0.5)**
- Saves the latest count and timestamp to `static/results/bale_count.json`
- Simple and clean **Flask UI**
- Outputs annotated frames in real time

---

## Model Summary

| Metric     | Value                    |
| :--------- | :----------------------- |
| Model      | YOLOv8m (custom-trained) |
| Parameters | 25,840,339               |
| GFLOPs     | 78.7                     |
| Precision  | 0.793                    |
| Recall     | 0.756                    |
| mAP@50     | 0.753                    |
| mAP@50-95  | 0.477                    |

---

## Requirements

- Python 3.8+
- OpenCV
- TensorFlow
- NumPy
- YOLOv5

## Installation

1. Clone the repository

```bash
git clone https://github.com/himanshu120400/bale_count.git
cd bale_count
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

1. Run the flask app script:

```bash
python app.py
```

## Project Structure

```
bales_detection/
│
├── data/
│   ├── [models]
│
├── static/
│   └── results/
│
├── templates/
│   ├── index.html
│   └── result.html
│
├── app.py
├── bales_detector.py
├── README.md
```

## Configuration

- Model parameters can be adjusted in `config.yaml`
- Detection thresholds can be modified in `detect.py`

## Results

Detection results are saved in the `output` directory, including:

- Annotated images
- json files with bale counts
- Detection coordinates

## Contributing

Pull requests are welcome. For major changes, please open an issue first.
