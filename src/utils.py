import os
import logging
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

def setup_logging(log_level=logging.INFO):
    """
    Sets up the logging configuration for the project.
    
    Args:
        log_level (int): The logging level (e.g., logging.INFO, logging.DEBUG).
    """
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("project.log", mode='a', encoding='utf-8')
        ]
    )
    logger = logging.getLogger(__name__)
    logger.info("Logging initialized successfully.")
    return logger

def compute_metrics(y_true, y_pred):
    """
    Computes classification metrics: accuracy, precision, recall, and f1-score.
    
    Args:
        y_true (array-like): True binary labels (0 for Cat, 1 for Dog).
        y_pred (array-like): Predicted binary labels.
        
    Returns:
        dict: A dictionary containing the computed metrics.
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary', zero_division=0
    )
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    """
    Plots a heatmap for the confusion matrix and optionally saves it as an image.
    
    Args:
        y_true (array-like): True labels.
        y_pred (array-like): Predicted labels.
        class_names (list of str): List of class names (e.g. ['Cat', 'Dog']).
        save_path (str, optional): File path where the plot should be saved.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    
    # Custom high-quality styling for heatmap
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues', 
        xticklabels=class_names, 
        yticklabels=class_names,
        cbar=True,
        square=True,
        annot_kws={"size": 14, "weight": "bold"}
    )
    
    plt.title("Confusion Matrix Heatmap", fontsize=14, pad=15, weight='bold')
    plt.xlabel("Predicted Label", fontsize=12, labelpad=10)
    plt.ylabel("True Label", fontsize=12, labelpad=10)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        logging.info(f"Confusion matrix plot saved to {save_path}")
    
    plt.close()

def plot_predictions(X_flat, y_true, y_pred, class_names, img_size=(64, 64), num_samples=10, save_path=None):
    """
    Visualizes a grid of sample predictions, highlighting correct and incorrect ones.
    
    Args:
        X_flat (numpy.ndarray): Flattened feature matrix of shape (N, D).
        y_true (array-like): True labels.
        y_pred (array-like): Predicted labels.
        class_names (list of str): List of class names (e.g. ['Cat', 'Dog']).
        img_size (tuple): Original image height and width to reshape to.
        num_samples (int): Number of sample predictions to visualize.
        save_path (str, optional): File path where the plot should be saved.
    """
    num_samples = min(num_samples, len(X_flat))
    if num_samples == 0:
        logging.warning("No samples to plot predictions.")
        return
        
    # Pick random indices
    indices = random.sample(range(len(X_flat)), num_samples)
    
    # Determine grid layout
    cols = 5
    rows = (num_samples + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 3.5))
    axes = axes.flatten() if num_samples > 1 else [axes]
    
    for i, idx in enumerate(indices):
        img_flat = X_flat[idx]
        
        # Reshape image back to 2D
        # Handles both grayscale (2D) and color (3D) flattened inputs
        if len(img_flat) == img_size[0] * img_size[1]:
            img = img_flat.reshape(img_size)
            cmap = 'gray'
        else:
            img = img_flat.reshape((img_size[0], img_size[1], 3))
            cmap = None
            
        true_label = class_names[y_true[idx]]
        pred_label = class_names[y_pred[idx]]
        is_correct = y_true[idx] == y_pred[idx]
        
        # Plot image
        axes[i].imshow(img, cmap=cmap)
        axes[i].axis('off')
        
        # Label with green for correct, red for incorrect
        color = 'green' if is_correct else 'red'
        axes[i].set_title(
            f"True: {true_label}\nPred: {pred_label}", 
            color=color, 
            fontsize=10, 
            weight='bold'
        )
        
    # Turn off unused axes
    for j in range(num_samples, len(axes)):
        axes[j].axis('off')
        
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        logging.info(f"Predictions visualization saved to {save_path}")
        
    plt.close()
