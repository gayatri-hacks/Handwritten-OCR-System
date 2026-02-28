# OCR Model Training Plan

## 1. Information Gathered

### Project Structure
- **CRNN Model**: CNN (4 conv blocks) + BiLSTM (2 layers) for handwritten text recognition
- **Dataset**: IAM Handwriting Database (word-level images) located at `data/iam_words/iam_words/`
- **Preprocessing**: CLAHE contrast enhancement, adaptive thresholding, morphological operations
- **Evaluation**: Character Error Rate (CER), Word Error Rate (WER), Exact Match Rate

### Key Files
- `src/crnn_model.py` - CRNN model architecture with CharacterEncoder
- `src/iam_words_loader.py` - IAM dataset loader (word-level)
- `src/preprocessing.py` - Image preprocessing pipeline
- `src/evaluation.py` - OCR evaluation metrics
- `train_crnn_ctc.py` - Training script with CTC loss
- `models/` - Pre-trained model checkpoints

### Issues Identified
1. Current training uses sparse categorical crossentropy instead of proper CTC loss
2. Training on limited data (may need more samples)
3. Augmentation could be improved for messy handwriting
4. Need to train with more epochs and proper callbacks

## 2. Plan

### Step 1: Enhance Training Script
- Improve data augmentation (rotation, noise, blur, elastic transforms)
- Use proper CTC loss with beam search decoding
- Add more training samples from IAM dataset
- Implement learning rate scheduling

### Step 2: Train the Model
- Train on full IAM words dataset (or max available)
- Use 80/20 train/validation split by writer
- Train for 50+ epochs with early stopping
- Save best model based on validation CER

### Step 3: Evaluate and Test
- Evaluate on validation set
- Test on sample images from different handwriting styles
- Measure CER, WER, and exact match accuracy

### Step 4: Save and Integrate
- Save trained model to models/
- Update OCR engine to use new model
- Test end-to-end recognition

## 3. Dependent Files to be Edited
- `train_crnn_ctc.py` - Main training script (will be enhanced)
- `src/ocr_engine.py` - Update model loading path
- `src/crnn_model.py` - May need encoder consistency

## 4. Followup Steps
1. Run enhanced training script
2. Monitor training progress (loss, val_loss)
3. Evaluate final model on test samples
4. Test with messy handwritten images

