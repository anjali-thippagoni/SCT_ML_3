import os
import cv2
import numpy as np
import logging

# Ensure logging is set up
logger = logging.getLogger(__name__)

def load_and_preprocess_data(data_dir, img_size=(64, 64), grayscale=True):
    """
    Loads images from the specified directory, resizes them, normalizes pixel values,
    flattens them into feature vectors, and extracts labels (0 for Cat, 1 for Dog).
    
    Supports two folder structures:
    1. Subfolder layout: data_dir/cats/ and data_dir/dogs/
    2. Flat layout: data_dir/ containing files like cat.0.jpg, dog.1.jpg
    
    Args:
        data_dir (str): Path to the dataset directory.
        img_size (tuple): Dimensions to resize images (width, height).
        grayscale (bool): If True, converts images to grayscale. If False, keeps RGB/BGR.
        
    Returns:
        tuple: (X, y) where X is a numpy array of feature vectors (shape: N x D)
               and y is a numpy array of integer labels (shape: N).
    """
    features = []
    labels = []
    
    if not os.path.exists(data_dir):
        logger.error(f"Directory not found: {data_dir}")
        raise FileNotFoundError(f"Directory not found: {data_dir}")
        
    logger.info(f"Scanning directory: {data_dir}")
    
    # 1. Check for subfolder-based layout
    cats_subfolder = os.path.join(data_dir, 'cats')
    dogs_subfolder = os.path.join(data_dir, 'dogs')
    
    if os.path.exists(cats_subfolder) and os.path.exists(dogs_subfolder):
        logger.info("Detected subfolder layout ('cats/' and 'dogs/').")
        
        # Load cats (Label = 0)
        cat_files = [os.path.join(cats_subfolder, f) for f in os.listdir(cats_subfolder) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
        logger.info(f"Found {len(cat_files)} images in cats subfolder.")
        for fpath in cat_files:
            feat = preprocess_image(fpath, img_size, grayscale)
            if feat is not None:
                features.append(feat)
                labels.append(0)
                
        # Load dogs (Label = 1)
        dog_files = [os.path.join(dogs_subfolder, f) for f in os.listdir(dogs_subfolder) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
        logger.info(f"Found {len(dog_files)} images in dogs subfolder.")
        for fpath in dog_files:
            feat = preprocess_image(fpath, img_size, grayscale)
            if feat is not None:
                features.append(feat)
                labels.append(1)
                
    else:
        # 2. Check for flat layout where filename indicates the label (e.g. cat.0.jpg, dog.1.jpg)
        logger.info("No 'cats/' or 'dogs/' subfolders detected. Scanning flat directory...")
        all_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir)
                     if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
                     
        cat_count = 0
        dog_count = 0
        
        for fpath in all_files:
            fname = os.path.basename(fpath).lower()
            if 'cat' in fname:
                feat = preprocess_image(fpath, img_size, grayscale)
                if feat is not None:
                    features.append(feat)
                    labels.append(0)
                    cat_count += 1
            elif 'dog' in fname:
                feat = preprocess_image(fpath, img_size, grayscale)
                if feat is not None:
                    features.append(feat)
                    labels.append(1)
                    dog_count += 1
                    
        logger.info(f"Processed flat files: found {cat_count} cats and {dog_count} dogs.")
        
    X = np.array(features, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    
    logger.info(f"Loaded a total of {len(X)} preprocessed images. Feature shape: {X.shape if len(X) > 0 else 'Empty'}")
    return X, y

def preprocess_image(image_path, img_size=(64, 64), grayscale=True):
    """
    Processes a single image file: reads, resizes, converts color space, 
    normalizes, and flattens into a feature vector.
    
    Args:
        image_path (str): Path to the image file.
        img_size (tuple): Width and height of target image size.
        grayscale (bool): Convert image to grayscale if True.
        
    Returns:
        numpy.ndarray or None: Flattened normalized feature vector, or None if reading fails.
    """
    try:
        # Read image using OpenCV
        img = cv2.imread(image_path)
        if img is None:
            logger.warning(f"Failed to read image (corrupt or invalid format): {image_path}")
            return None
            
        # Resize image
        img_resized = cv2.resize(img, img_size, interpolation=cv2.INTER_AREA)
        
        # Color conversion
        if grayscale:
            img_processed = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
        else:
            # OpenCV loads in BGR; convert to RGB for standard pixel representation
            img_processed = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            
        # Normalize pixel values to [0, 1]
        img_normalized = img_processed.astype(np.float32) / 255.0
        
        # Flatten the image to a 1D vector
        return img_normalized.flatten()
        
    except Exception as e:
        logger.error(f"Error preprocessing image {image_path}: {e}")
        return None
