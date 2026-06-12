import os
import streamlit as st
import cv2
import numpy as np
import joblib
from PIL import Image

# Set page configuration with a custom title and layout
st.set_page_config(
    page_title="Cats vs Dogs SVM Classifier",
    page_icon="🐱🐶",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS styling
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    /* Main Layout Styling */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Elegant Title and Header styling */
    .main-title {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #FF6B6B 0%, #4D96FF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        text-align: center;
    }
    
    .subtitle {
        font-size: 1.1rem;
        color: #6c757d;
        text-align: center;
        margin-bottom: 2.5rem;
        font-weight: 300;
    }
    
    /* Premium Cards for Predictions */
    .prediction-card {
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.05);
        margin-top: 1rem;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.18);
        text-align: center;
        transition: transform 0.3s ease;
    }
    .prediction-card:hover {
        transform: translateY(-5px);
    }
    .cat-card {
        background: linear-gradient(135deg, #e6f4ea 0%, #c2e7d9 100%);
        border-left: 8px solid #34a853;
        color: #137333;
    }
    .dog-card {
        background: linear-gradient(135deg, #fce8e6 0%, #fad2cf 100%);
        border-left: 8px solid #ea4335;
        color: #c5221f;
    }
    .warning-card {
        background: linear-gradient(135deg, #fef7e0 0%, #feebb6 100%);
        border-left: 8px solid #fbbc04;
        color: #b06000;
        padding: 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
    }
    
    /* Large result typography */
    .result-text {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .confidence-text {
        font-size: 1.2rem;
        font-weight: 500;
        opacity: 0.9;
    }
    
    /* KPI Card Component for Sidebar */
    .metric-container {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid #e9ecef;
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1a73e8;
        margin-bottom: 2px;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #5f6368;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load model
@st.cache_resource
def load_svm_model(model_path):
    if not os.path.exists(model_path):
        return None
    try:
        return joblib.load(model_path)
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Locate model
model_path = os.path.join(os.path.dirname(__file__), 'models', 'svm_cat_dog_model.pkl')
model_package = load_svm_model(model_path)

# App Header
st.markdown("<h1 class='main-title'>Cats vs Dogs Image Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>A machine learning system powered by Support Vector Machine (SVM)</p>", unsafe_allow_html=True)

# Sidebar configurations and metadata
with st.sidebar:
    st.image("https://img.icons8.com/color/144/cat-dog.png", width=100)
    st.markdown("### Model Specifications")
    
    if model_package is not None:
        kernel = model_package.get('kernel', 'N/A')
        img_size = model_package.get('img_size', (64, 64))
        grayscale = model_package.get('grayscale', True)
        metrics = model_package.get('metrics', {})
        
        st.markdown(f"""
        * **Algorithm:** Support Vector Classifier (SVC)
        * **Kernel:** `{kernel}`
        * **Image Size:** `{img_size[0]}x{img_size[1]}`
        * **Color Space:** `{"Grayscale" if grayscale else "RGB"}`
        """)
        
        st.markdown("---")
        st.markdown("### Training Performance")
        
        # Display KPIs in styled containers
        accuracy = metrics.get('accuracy', 0.0)
        f1_score = metrics.get('f1_score', 0.0)
        precision = metrics.get('precision', 0.0)
        recall = metrics.get('recall', 0.0)
        
        st.markdown(
            f"<div class='metric-container'>"
            f"  <div class='metric-value'>{accuracy*100:.1f}%</div>"
            f"  <div class='metric-label'>Accuracy</div>"
            f"</div>", 
            unsafe_allow_html=True
        )
        st.markdown(
            f"<div class='metric-container'>"
            f"  <div class='metric-value'>{f1_score*100:.1f}%</div>"
            f"  <div class='metric-label'>F1-Score</div>"
            f"</div>", 
            unsafe_allow_html=True
        )
        
        st.markdown(f"""
        * **Precision:** `{precision:.4f}`
        * **Recall:** `{recall:.4f}`
        """)
    else:
        st.markdown("⚠️ **Model details unavailable.** Please train the model to populate performance statistics.")
        
    st.markdown("---")
    st.markdown("### Project Repository")
    st.markdown("Built for **SkillCraft Technology ML Internship Task 3**.")
    st.markdown("[GitHub Repository](https://github.com/yourusername/SCT_ML_3) 🚀")

# Check if model exists, if not, prompt the user
if model_package is None:
    st.markdown(
        f"<div class='warning-card'>"
        f"  <h4>⚠️ Model Not Trained Yet!</h4>"
        f"  <p>The trained SVM model file (<code>models/svm_cat_dog_model.pkl</code>) could not be located. "
        f"  Please follow these steps to train your model before using the application:</p>"
        f"  <ol>"
        f"    <li>Run the synthetic data generator to create sample images: <code>python src/generate_dummy_data.py</code></li>"
        f"    <li>Run the training script to train and save the SVM model: <code>python src/train_model.py</code></li>"
        f"    <li>Refresh this page.</li>"
        f"  </ol>"
        f"</div>",
        unsafe_allow_html=True
    )
    
    # Allow testing with a dummy placeholder if they want
    st.info("You can run the dataset generator and model training scripts in your local workspace terminal.")
    
else:
    # Main Content Area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### Upload Image")
        st.write("Upload an image of a cat or dog to see the SVM model prediction in real-time.")
        
        uploaded_file = st.file_uploader(
            "Choose a JPEG or PNG image...", 
            type=["jpg", "jpeg", "png"],
            help="Images will be automatically resized and preprocessed according to model specifications."
        )
        
        if uploaded_file is not None:
            # Load file as PIL Image
            image = Image.open(uploaded_file)
            
            # Display image in st.image with custom styling
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
    with col2:
        st.markdown("### Prediction Results")
        
        if uploaded_file is not None:
            with st.spinner("Processing image and executing SVM inference..."):
                try:
                    # Convert PIL Image to OpenCV (numpy format)
                    img_np = np.array(image.convert('RGB'))
                    # OpenCV uses BGR natively, so convert RGB to BGR
                    img_cv = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                    
                    # Preprocess parameters from package
                    img_size = model_package['img_size']
                    grayscale = model_package['grayscale']
                    model = model_package['model']
                    class_names = model_package['class_names']
                    
                    # Resize
                    img_resized = cv2.resize(img_cv, img_size, interpolation=cv2.INTER_AREA)
                    
                    # Color Conversion
                    if grayscale:
                        img_processed = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
                    else:
                        img_processed = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                        
                    # Normalize
                    img_normalized = img_processed.astype(np.float32) / 255.0
                    
                    # Flatten to vector
                    features = img_normalized.flatten().reshape(1, -1)
                    
                    # Inference
                    pred_idx = int(model.predict(features)[0])
                    pred_class = class_names[pred_idx]
                    
                    # Probabilities
                    probabilities = model.predict_proba(features)[0]
                    cat_prob = probabilities[0]
                    dog_prob = probabilities[1]
                    confidence = probabilities[pred_idx]
                    
                    # Elegant Display Card based on predicted class
                    if pred_class == "Cat":
                        st.markdown(
                            f"<div class='prediction-card cat-card'>"
                            f"  <div class='result-text'>🐱 Classified as CAT</div>"
                            f"  <div class='confidence-text'>Confidence Score: {confidence*100:.2f}%</div>"
                            f"</div>",
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            f"<div class='prediction-card dog-card'>"
                            f"  <div class='result-text'>🐶 Classified as DOG</div>"
                            f"  <div class='confidence-text'>Confidence Score: {confidence*100:.2f}%</div>"
                            f"</div>",
                            unsafe_allow_html=True
                        )
                        
                    # Detailed Confidence Breakdown using Streamlit progress bars
                    st.markdown("#### Confidence Breakdown")
                    
                    st.write("🐱 **Cat Confidence**")
                    st.progress(float(cat_prob))
                    st.write(f"Probability: `{cat_prob:.4f}`")
                    
                    st.write("🐶 **Dog Confidence**")
                    st.progress(float(dog_prob))
                    st.write(f"Probability: `{dog_prob:.4f}`")
                    
                except Exception as e:
                    st.error(f"Error executing prediction pipeline: {e}")
                    st.info("Check if the uploaded file is a valid image or if the image size matches the model expectations.")
        else:
            st.info("👈 Please upload an image in the left panel to trigger the classification model.")
            
            # Interactive guidelines
            st.markdown("""
            #### How it works:
            1. **Feature Extraction:** The image is loaded, converted to grayscale, and resized to a standard shape (e.g. 64x64) to establish constant input dimensions.
            2. **Normalization:** Pixel values (0-255) are normalized to a [0.0, 1.0] range to facilitate stable SVM gradient descents.
            3. **Vectorization:** The 2D grid is flattened into a 1D feature vector of length $N$ (e.g. $64 \\times 64 = 4096$).
            4. **Classification:** The vector is passed to the trained **Support Vector Machine (SVM)**, which evaluates the decision boundary and calculates classification probabilities.
            """)
