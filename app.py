"""
Streamlit Web Interface for Handwritten OCR System
Allows users to upload handwritten images and convert them to readable text.
Optimized for speed with caching and fast processing mode.
"""
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocessing import ImagePreprocessor
from src.ocr_engine import OCREngine


# Cache the OCR engine to avoid reinitializing
@st.cache_resource
def get_tesseract_engine():
    """Get Tesseract OCR engine (cached)."""
    return OCREngine(use_iam_model=False)


@st.cache_resource  
def get_crnn_engine():
    """Get CRNN OCR engine (cached)."""
    return OCREngine(use_iam_model=True)


def get_ocr_engine(use_iam_model=False):
    """Get OCR engine based on selection.
    
    Args:
        use_iam_model: If True, uses the trained CRNN model (better for handwriting but slower)
                       If False, uses Tesseract (faster but designed for printed text)
    """
    if use_iam_model:
        return get_crnn_engine()
    else:
        return get_tesseract_engine()


@st.cache_data
def preprocess_image_cached(image_bytes, fast_mode=True):
    """Preprocess image with caching."""
    # Decode image
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    preprocessor = ImagePreprocessor()
    
    if fast_mode:
        # Fast preprocessing: just grayscale + threshold
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        # Simple and fast Otsu thresholding
        _, processed = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        # Full preprocessing
        processed = preprocessor.preprocess(img)
    
    return processed, img


def convert_pil_to_cv2(pil_image):
    """Convert PIL image to OpenCV format."""
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def convert_cv2_to_pil(cv2_image):
    """Convert OpenCV image to PIL format."""
    return Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))


def main():
    """Main Streamlit application."""
    
    # Page configuration
    st.set_page_config(
        page_title="Handwritten OCR Converter",
        page_icon="📝",
        layout="wide"
    )
    
    # Title and description
    st.title("📝 Handwritten OCR Converter")
    st.markdown("""
    Upload a messy handwritten photo and convert it to readable text!
    This tool uses advanced OCR to recognize handwritten text from images.
    """)
    
    # Sidebar for options
    st.sidebar.header("⚙️ Options")
    
    # OCR Model selection
    st.sidebar.header("🤖 OCR Model")
    ocr_model_choice = st.sidebar.selectbox(
        "Choose OCR Engine:",
        ["Tesseract (Fast)", "CRNN Model (Better for Handwriting)"],
        index=0,
        help="Tesseract is fast but designed for printed text. CRNN is trained on handwritten text but slower."
    )
    
    # Use IAM model if CRNN is selected
    use_iam_model = (ocr_model_choice == "CRNN Model (Better for Handwriting)")
    
    if use_iam_model:
        st.sidebar.info("🔬 Using trained CRNN model - better for handwriting but slower (may take 1-2 minutes)")
    else:
        st.sidebar.info("⚡ Using Tesseract - fast but better for printed text")
    
    st.sidebar.markdown("---")
    
    # Performance mode
    performance_mode = st.sidebar.radio(
        "⚡ Performance Mode:",
        ["Fast (Recommended)", "Balanced", "High Quality"]
    )
    
    # Set mode settings
    if performance_mode == "Fast (Recommended)":
        fast_mode = True
        show_steps = False
    elif performance_mode == "Balanced":
        fast_mode = False
        show_steps = True
    else:
        fast_mode = False
        show_steps = True
    
    st.sidebar.markdown("---")
    
    # Image source selection
    image_source = st.sidebar.radio(
        "Choose Image Source:",
        ["Upload Your Own Image", "Select from Test Dataset", "Select from IAM Training Dataset"]
    )
    
    uploaded_image = None
    image_name = None
    image_bytes = None
    
    if image_source == "Upload Your Own Image":
        st.markdown("### 📤 Upload Your Image")
        uploaded_file = st.file_uploader(
            "Choose an image file (PNG, JPG, JPEG)",
            type=['png', 'jpg', 'jpeg']
        )
        
        if uploaded_file is not None:
            # Read file bytes for caching
            image_bytes = uploaded_file.getvalue()
            
            # Load image
            pil_image = Image.open(uploaded_file)
            uploaded_image = convert_pil_to_cv2(pil_image)
            image_name = uploaded_file.name
            
            # Display uploaded image
            st.markdown("**Original Image:**")
            st.image(pil_image, use_column_width=True)
    
    elif image_source == "Select from Test Dataset":
        st.markdown("### 📁 Select from Test Dataset")
        
        # List test samples
        test_samples_dir = "data/test_samples"
        
        if os.path.exists(test_samples_dir):
            # Get all PNG files
            image_files = [f for f in os.listdir(test_samples_dir) 
                          if f.endswith('.png') and not f.endswith('.txt')]
            
            if image_files:
                # Create a mapping for display
                sample_options = {}
                for f in sorted(image_files):
                    # Try to read the ground truth
                    txt_file = f.replace('.png', '.txt')
                    txt_path = os.path.join(test_samples_dir, txt_file)
                    if os.path.exists(txt_path):
                        with open(txt_path, 'r') as file:
                            ground_truth = file.read().strip()[:30]
                        sample_options[f] = f"{f} (GT: {ground_truth}...)"
                    else:
                        sample_options[f] = f
                
                # Dropdown to select
                selected_file = st.selectbox(
                    "Select a sample image:",
                    options=list(sample_options.keys()),
                    format_func=lambda x: sample_options[x]
                )
                
                if selected_file:
                    # Load image
                    image_path = os.path.join(test_samples_dir, selected_file)
                    uploaded_image = cv2.imread(image_path)
                    image_name = selected_file
                    
                    # Read as bytes for caching
                    with open(image_path, 'rb') as f:
                        image_bytes = f.read()
                    
                    # Display
                    pil_image = convert_cv2_to_pil(uploaded_image)
                    st.markdown("**Selected Image:**")
                    st.image(pil_image, use_column_width=True)
            else:
                st.warning("No sample images found in the dataset.")
        else:
            st.warning(f"Test dataset directory not found: {test_samples_dir}")
    
    elif image_source == "Select from IAM Training Dataset":
        st.markdown("### 📁 Select from IAM Training Dataset")
        
        # Import the IAM dataset loader
        from src.iam_words_loader import load_iam_words_dataset
        
        # IAM dataset path
        iam_root = "data/iam_words/iam_words"
        
        if os.path.exists(iam_root):
            try:
                # Load IAM dataset (limit to 500 samples for performance)
                @st.cache_data
                def load_iam_samples(max_samples=500):
                    dataset = load_iam_words_dataset(iam_root, max_samples=max_samples)
                    return dataset
                
                dataset = load_iam_samples(500)
                
                st.success(f"Loaded {len(dataset)} samples from IAM dataset")
                
                # Create a mapping for display
                sample_options = {}
                for i in range(len(dataset)):
                    sample = dataset[i]
                    sample_options[i] = f"{sample.word_id}: {sample.ground_truth[:40]}... (Writer: {sample.writer_id})"
                
                # Dropdown to select
                selected_idx = st.selectbox(
                    "Select a handwritten word image:",
                    options=list(sample_options.keys()),
                    format_func=lambda x: sample_options[x]
                )
                
                if selected_idx is not None:
                    # Load the selected image
                    sample = dataset[selected_idx]
                    uploaded_image = cv2.imread(sample.image_path)
                    image_name = f"{sample.word_id}.png"
                    
                    # Read as bytes for caching
                    with open(sample.image_path, 'rb') as f:
                        image_bytes = f.read()
                    
                    # Display
                    pil_image = convert_cv2_to_pil(uploaded_image)
                    st.markdown("**Selected Handwritten Image:**")
                    st.image(pil_image, use_column_width=True)
                    
                    # Show ground truth (for comparison)
                    st.info(f"📝 Ground Truth (for reference): **{sample.ground_truth}**")
                    st.caption(f"Writer ID: {sample.writer_id} | Word ID: {sample.word_id}")
                    
            except Exception as e:
                st.error(f"Error loading IAM dataset: {str(e)}")
                st.info("Please ensure the IAM dataset is properly installed at data/iam_words/iam_words")
        else:
            st.warning(f"IAM dataset directory not found: {iam_root}")
            st.info("Please ensure the IAM dataset is at data/iam_words/iam_words")
    
    # Processing section
    if uploaded_image is not None:
        st.markdown("---")
        st.markdown("### 🔄 Processing")
        
        if st.button("🚀 Convert to Text", type="primary"):
            try:
                # Get OCR engine with selected model type
                ocr_engine = get_ocr_engine(use_iam_model=use_iam_model)
                
                # Use cached preprocessing
                processed_image, original_image = preprocess_image_cached(image_bytes, fast_mode=fast_mode)
                
                # Perform OCR
                result = ocr_engine.recognize(processed_image, preprocess=False)
                
                # Display results
                st.markdown("---")
                st.markdown("### 📄 Results")
                
                # Show processing steps if enabled
                if show_steps:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**Original Image:**")
                        st.image(convert_cv2_to_pil(original_image), use_column_width=True)
                    with col2:
                        st.markdown("**Preprocessed Image:**")
                        st.image(convert_cv2_to_pil(processed_image), use_column_width=True)
                
                # Show recognized text
                st.markdown("#### ✨ Recognized Text:")
                
                # Create a nice text area for the result
                result_text = st.text_area(
                    "Converted Text:",
                    value=result.text,
                    height=200
                )
                
                # Statistics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Confidence", f"{result.confidence:.1f}%")
                with col2:
                    st.metric("Words Found", len(result.words))
                with col3:
                    st.metric("Characters", len(result.text))
                
                # Download options
                st.markdown("#### 💾 Download Result")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Download as text
                    st.download_button(
                        label="📄 Download as Text File",
                        data=result_text,
                        file_name=f"{os.path.splitext(image_name)[0]}_result.txt",
                        mime="text/plain"
                    )
                
                with col2:
                    # Download preprocessed image
                    st.download_button(
                        label="🖼️ Download Preprocessed Image",
                        data=cv2.imencode('.png', processed_image)[1].tobytes(),
                        file_name=f"{os.path.splitext(image_name)[0]}_processed.png",
                        mime="image/png"
                    )
                
                # Show word-level details (expandable)
                with st.expander("📋 View Word Details"):
                    if result.words:
                        word_data = []
                        for i, word in enumerate(result.words[:20]):  # Limit to first 20
                            word_data.append({
                                "Word #": i + 1,
                                "Text": word['text'],
                                "Confidence": f"{word['confidence']}%"
                            })
                        
                        import pandas as pd
                        df = pd.DataFrame(word_data)
                        st.table(df)
                    else:
                        st.info("No word-level data available.")
                        
            except Exception as e:
                st.error(f"Error processing image: {str(e)}")
                st.info("Please try with a different image or adjust the preprocessing options.")
    
    # Footer with info
    st.markdown("---")
    st.markdown("""
    ### ℹ️ About
    This OCR system uses:
    - **Tesseract OCR** for text recognition
    - **OpenCV** for image preprocessing
    - **IAM-trained Deep Learning Model** (when available)
    
    Supported handwriting styles: Cursive, Print, Mixed, Neat, Messy
    
    ### ⚡ Performance Tips
    - **Fast Mode**: Uses simple thresholding - fastest, good for clear images
    - **Balanced**: Shows processing steps, moderate speed
    - **High Quality**: Full preprocessing pipeline, may be slower
    """)


if __name__ == "__main__":
    main()

