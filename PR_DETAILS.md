# Commit and PR Details

## Commit Message
```
feat: Add CRNN handwriting model with web interface

- Added Streamlit web interface (app.py) for uploading handwritten images
- Fixed OCR engine to load trained CRNN model (crnn_handwritten_trained.keras)
- Added model selection dropdown: Tesseract (fast) vs CRNN (accurate for handwriting)
- Added train_fixed.py with proper CTC loss training implementation
- Updated requirements.txt with necessary dependencies
```

## Pull Request Description
```markdown
## Summary
This PR adds a trained CRNN (Convolutional Recurrent Neural Network) model for handwritten text recognition, along with a web interface for easy use.

## Changes Made

### 1. New Files
- **app.py** - Streamlit web interface for uploading handwritten images and converting to text
- **train_fixed.py** - Training script with proper CTC (Connectionist Temporal Classification) loss implementation
- **convert_handwritten.py** - Standalone converter script

### 2. Bug Fixes
- Fixed `src/ocr_engine.py` to correctly load the trained `crnn_handwritten_trained.keras` model
- Previously the model was looking for the wrong file (`crnn_iam_trained.keras`)

### 3. Features
- Added model selection dropdown in the UI:
  - **Tesseract (Fast)** - Quick conversion for printed text
  - **CRNN Model (Better for Handwriting)** - Uses trained deep learning model
- The CRNN model was trained on the IAM handwritten words dataset (4,207 training samples)

## Model Details
- Architecture: 3 CNN blocks + BiLSTM
- Trained on: IAM handwritten words dataset
- Character classes: 70 (a-z, A-Z, 0-9, punctuation)
- Best validation loss: ~175

## How to Use
1. Run `streamlit run app.py`
2. Open http://localhost:8501
3. Select "CRNN Model" from sidebar for handwritten text
4. Upload an image and click "Convert to Text"
```

## Git Commands to Run (after authentication)
```bash
# Create branch
git checkout -b blackboxai/feat-crnn-handwriting-model

# Commit
git commit -m "feat: Add CRNN handwriting model with web interface"

# Push
git push -u origin blackboxai/feat-crnn-handwriting-model

# Create PR
gh pr create --title "feat: Add CRNN handwriting model with web interface" --body-file - <<'EOF'
## Summary
This PR adds a trained CRNN model for handwritten text recognition, along with a web interface.

## Changes Made
- Added Streamlit web interface (app.py)
- Fixed OCR engine to load trained CRNN model
- Added model selection dropdown in UI
- Added train_fixed.py with CTC loss training
EOF
```

