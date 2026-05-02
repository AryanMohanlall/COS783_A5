# Image and Video Analysis Prototype

This project is a Python prototype for image and video analysis, including object recognition, face recognition, content analysis, and tampering detection. AI algorithms can help identify manipulated or altered images and videos more accurately by combining visual recognition, metadata inspection, and frame-level analysis.

## Features

- Object detection using YOLOv8
- Face detection and analysis using DeepFace
- Content and scene analysis using CLIP from HuggingFace Transformers
- Tampering detection using Error Level Analysis and EXIF metadata checks
- Video frame sampling and abrupt scene-cut detection
- JSON report output through a command-line interface

## Project Structure

```text
my_analyzer/
├── venv/
├── requirements.txt
├── setup.sh
├── setup.bat
├── main.py
├── analyzer/
│   ├── object_detection.py
│   ├── face_recognition.py
│   ├── content_analysis.py
│   ├── tampering_detection.py
│   └── video_analyzer.py
└── utils/
    └── helpers.py
```

## Setup

On Linux or Mac:

```bash
cd my_analyzer
./setup.sh
source venv/bin/activate
```

On Windows:

```bat
cd my_analyzer
setup.bat
venv\Scripts\activate.bat
```

## Usage

Analyze an image or video:

```bash
python main.py --file sample.jpg --mode all
```

Run only one analysis module:

```bash
python main.py --file sample.jpg --mode objects
python main.py --file sample.jpg --mode faces
python main.py --file sample.jpg --mode content
python main.py --file sample.jpg --mode tampering
```

Analyze a video with sampled frames:

```bash
python main.py --file sample.mp4 --mode all --sample-interval 2
```

## Notes

The first run may download machine learning models for YOLOv8, DeepFace, and CLIP. Each analysis module uses error handling so that one failed model does not stop the full pipeline.
