import os
import cv2
import numpy as np
import random
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

def generate_synthetic_image(is_cat=True, img_size=(64, 64)):
    """
    Generates a synthetic image of a cat (circle face with triangular ears)
    or a dog (square face with rectangular floppy ears) on a gray background.
    Adds random noise and minor variations to simulate real image variation.
    
    Args:
        is_cat (bool): True to generate a cat, False to generate a dog.
        img_size (tuple): Height and width of the generated image.
        
    Returns:
        numpy.ndarray: The generated image (3 channels, BGR format).
    """
    h, w = img_size
    # Create base background with some color variations
    bg_color = [random.randint(110, 140) for _ in range(3)]
    img = np.full((h, w, 3), bg_color, dtype=np.uint8)
    
    # Scale coordinates based on image size (assumes square img_size)
    scale = h / 64.0
    
    # Draw shapes
    if is_cat:
        # Cat face color: light gray
        face_color = [random.randint(180, 220) for _ in range(3)]
        # Head (circle in the center)
        center_x = int(w // 2)
        center_y = int(h // 2 + 4 * scale)
        radius = int(15 * scale)
        cv2.circle(img, (center_x, center_y), radius, face_color, -1)
        
        # Left ear (triangle pointing up)
        pt1 = [int(17 * scale), int(24 * scale)]
        pt2 = [int(25 * scale), int(24 * scale)]
        pt3 = [int(21 * scale), int(12 * scale)]
        pts_left = np.array([pt1, pt2, pt3], np.int32)
        cv2.fillPoly(img, [pts_left], face_color)
        
        # Right ear (triangle pointing up)
        pt4 = [int(39 * scale), int(24 * scale)]
        pt5 = [int(47 * scale), int(24 * scale)]
        pt6 = [int(43 * scale), int(12 * scale)]
        pts_right = np.array([pt4, pt5, pt6], np.int32)
        cv2.fillPoly(img, [pts_right], face_color)
        
        # Add tiny dark eyes
        cv2.circle(img, (int(27 * scale), int(34 * scale)), int(2 * scale), (20, 20, 20), -1)
        cv2.circle(img, (int(37 * scale), int(34 * scale)), int(2 * scale), (20, 20, 20), -1)
        
    else:
        # Dog face color: dark brown/gray
        face_color = [random.randint(60, 90) for _ in range(3)]
        # Head (square/rectangle in center)
        top_left = (int(20 * scale), int(24 * scale))
        bottom_right = (int(44 * scale), int(48 * scale))
        cv2.rectangle(img, top_left, bottom_right, face_color, -1)
        
        # Left floppy ear (rectangle hanging down the side)
        ear_left_tl = (int(14 * scale), int(24 * scale))
        ear_left_br = (int(20 * scale), int(40 * scale))
        cv2.rectangle(img, ear_left_tl, ear_left_br, face_color, -1)
        
        # Right floppy ear (rectangle hanging down the side)
        ear_right_tl = (int(44 * scale), int(24 * scale))
        ear_right_br = (int(50 * scale), int(40 * scale))
        cv2.rectangle(img, ear_right_tl, ear_right_br, face_color, -1)
        
        # Add tiny eyes
        cv2.circle(img, (int(28 * scale), int(32 * scale)), int(2 * scale), (220, 220, 220), -1)
        cv2.circle(img, (int(36 * scale), int(32 * scale)), int(2 * scale), (220, 220, 220), -1)

    # Add Gaussian/Uniform noise to make it challenging and realistic for ML
    noise = np.random.normal(0, 12, img.shape).astype(np.int16)
    img_noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    return img_noisy

def create_dataset(base_dir, num_cats, num_dogs, img_size=(64, 64)):
    """
    Creates the folder structure and generates synthetic images inside them.
    
    Args:
        base_dir (str): Base directory ('dataset/train' or 'dataset/test').
        num_cats (int): Number of cat images to generate.
        num_dogs (int): Number of dog images to generate.
        img_size (tuple): Image dimensions.
    """
    cats_dir = os.path.join(base_dir, 'cats')
    dogs_dir = os.path.join(base_dir, 'dogs')
    
    os.makedirs(cats_dir, exist_ok=True)
    os.makedirs(dogs_dir, exist_ok=True)
    
    logger.info(f"Generating synthetic images in {base_dir}...")
    
    # Generate cat images
    for i in range(num_cats):
        img = generate_synthetic_image(is_cat=True, img_size=img_size)
        file_path = os.path.join(cats_dir, f"cat_{i}.png")
        cv2.imwrite(file_path, img)
        
    # Generate dog images
    for i in range(num_dogs):
        img = generate_synthetic_image(is_cat=False, img_size=img_size)
        file_path = os.path.join(dogs_dir, f"dog_{i}.png")
        cv2.imwrite(file_path, img)
        
    logger.info(f"Successfully created: {num_cats} cats and {num_dogs} dogs in {base_dir}.")

def main():
    # Base directory of dataset
    root_dataset_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'dataset'))
    
    train_dir = os.path.join(root_dataset_dir, 'train')
    test_dir = os.path.join(root_dataset_dir, 'test')
    
    # Generate 100 train images (50 cats, 50 dogs)
    create_dataset(train_dir, num_cats=80, num_dogs=80, img_size=(64, 64))
    
    # Generate 30 test images (15 cats, 15 dogs)
    create_dataset(test_dir, num_cats=20, num_dogs=20, img_size=(64, 64))
    
    logger.info("Synthetic dataset generation complete!")

if __name__ == '__main__':
    main()
