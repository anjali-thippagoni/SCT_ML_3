import os
import argparse
import joblib
import cv2
import numpy as np
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

def load_model_package(model_path):
    """
    Loads the trained SVM model package using joblib.
    
    Args:
        model_path (str): Path to the saved .pkl file.
        
    Returns:
        dict: The model package dictionary containing model, img_size, grayscale, and metadata.
    """
    if not os.path.exists(model_path):
        logger.error(f"Model file not found at: {model_path}")
        raise FileNotFoundError(f"Model file not found at: {model_path}")
        
    logger.info(f"Loading SVM model from {model_path}...")
    model_package = joblib.load(model_path)
    logger.info("Model loaded successfully.")
    return model_package

def predict_single_image(model_package, image_path):
    """
    Runs prediction on a single image.
    
    Args:
        model_package (dict): The model package dictionary.
        image_path (str): Path to the image file.
        
    Returns:
        dict: A dictionary containing predicted class, probabilities, and details.
    """
    # Extract metadata from package
    model = model_package['model']
    img_size = model_package['img_size']
    grayscale = model_package['grayscale']
    class_names = model_package['class_names']
    
    # Read the image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to read image at path: {image_path}. Check file format or path.")
        
    # Preprocess image
    img_resized = cv2.resize(img, img_size, interpolation=cv2.INTER_AREA)
    
    if grayscale:
        img_processed = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    else:
        img_processed = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        
    # Normalize to [0, 1]
    img_normalized = img_processed.astype(np.float32) / 255.0
    
    # Flatten
    features = img_normalized.flatten().reshape(1, -1)
    
    # Predict label
    pred_idx = int(model.predict(features)[0])
    pred_class = class_names[pred_idx]
    
    # Predict probabilities (if supported)
    confidence = None
    try:
        probabilities = model.predict_proba(features)[0]
        confidence = probabilities[pred_idx]
        logger.info(f"Prediction probabilities - Cat: {probabilities[0]:.4f}, Dog: {probabilities[1]:.4f}")
    except Exception as e:
        logger.debug(f"Probabilities not available: {e}")
        
    return {
        'class': pred_class,
        'confidence': confidence,
        'class_idx': pred_idx,
        'all_probabilities': probabilities if confidence is not None else None
    }

def main():
    parser = argparse.ArgumentParser(description="Predict if an image contains a Cat or a Dog using trained SVM.")
    parser.add_argument(
        '--image', 
        type=str, 
        required=True, 
        help="Path to the image to classify."
    )
    parser.add_argument(
        '--model', 
        type=str, 
        default=os.path.join(os.path.dirname(__file__), '..', 'models', 'svm_cat_dog_model.pkl'),
        help="Path to the trained model pkl file."
    )
    
    args = parser.parse_args()
    
    try:
        # Load model package
        model_package = load_model_package(args.model)
        
        # Predict
        result = predict_single_image(model_package, args.image)
        
        # Display output
        if result['confidence'] is not None:
            print(f"\n========================================")
            print(f"Prediction: {result['class']}")
            print(f"Confidence: {result['confidence']*100:.2f}%")
            print(f"========================================\n")
        else:
            print(f"\n========================================")
            print(f"Prediction: {result['class']}")
            print(f"========================================\n")
            
    except Exception as e:
        logger.error(f"Error during prediction: {e}")

if __name__ == '__main__':
    main()
