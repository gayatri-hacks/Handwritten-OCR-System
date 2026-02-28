ter name="content"># GitHub Repository Details

## Repository Name
```
Handwritten-OCR-System
```

## Short Description
```
A deep learning-based handwritten text recognition system using CRNN architecture with a user-friendly web interface.
```

## Extended Description (for repo README)
```
Handwritten-OCR-System is a Python project that converts handwritten text from images into editable digital text. 

## Features
- **CRNN Model**: Trained on IAM handwritten dataset for accurate text recognition
- **Web Interface**: Easy-to-use Streamlit app for uploading images
- **Dual Mode**: Choose between fast Tesseract OCR or accurate CRNN model
- **Multiple Input Sources**: Upload images, test samples, or IAM dataset

## Tech Stack
- Python 3.x
- TensorFlow/Keras (CRNN model)
- OpenCV (image preprocessing)
- Tesseract OCR (fallback)
- Streamlit (web interface)

## Quick Start
```
bash
pip install -r requirements.txt
streamlit run app.py
```

## Model Details
- Architecture: 3 CNN blocks + BiLSTM with CTC loss
- Trained on: IAM handwritten words dataset
- Character classes: 70 (a-z, A-Z, 0-9, punctuation)
