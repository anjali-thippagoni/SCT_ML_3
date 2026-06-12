import os
import joblib
import logging
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

# Import modules from src
from utils import setup_logging, compute_metrics, plot_confusion_matrix, plot_predictions
from preprocess import load_and_preprocess_data

def train_and_evaluate_svm(X_train, y_train, X_test, y_test, kernel='rbf', C=1.0, gamma='scale'):
    """
    Trains an SVM classifier and evaluates it on the test set.
    
    Args:
        X_train (numpy.ndarray): Training features.
        y_train (numpy.ndarray): Training labels.
        X_test (numpy.ndarray): Testing features.
        y_test (numpy.ndarray): Testing labels.
        kernel (str): SVM kernel type ('linear', 'rbf', etc.).
        C (float): Regularization parameter.
        gamma (str/float): Kernel coefficient for RBF.
        
    Returns:
        tuple: (trained_model, metrics_dict, y_pred)
    """
    logging.info(f"Training SVM with kernel='{kernel}', C={C}...")
    
    # Initialize and fit model
    model = SVC(kernel=kernel, C=C, gamma=gamma, probability=True, random_state=42)
    model.fit(X_train, y_train)
    
    # Predict on test set
    y_pred = model.predict(X_test)
    
    # Compute metrics
    metrics = compute_metrics(y_test, y_pred)
    logging.info(f"SVM ({kernel} kernel) - Accuracy: {metrics['accuracy']:.4f}, F1-Score: {metrics['f1_score']:.4f}")
    
    return model, metrics, y_pred

def main():
    # Set up logger
    logger = setup_logging()
    
    # Define directories
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    train_dir = os.path.join(base_dir, 'dataset', 'train')
    test_dir = os.path.join(base_dir, 'dataset', 'test')
    models_dir = os.path.join(base_dir, 'models')
    screenshots_dir = os.path.join(base_dir, 'screenshots')
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(screenshots_dir, exist_ok=True)
    
    # Parameters
    img_size = (64, 64)
    grayscale = True
    class_names = ['Cat', 'Dog']
    
    # Load and preprocess datasets
    logger.info("Loading training dataset...")
    try:
        X_train, y_train = load_and_preprocess_data(train_dir, img_size=img_size, grayscale=grayscale)
    except FileNotFoundError:
        logger.error("Training dataset directory not found. Please run src/generate_dummy_data.py first.")
        return
        
    logger.info("Loading testing dataset...")
    try:
        X_test, y_test = load_and_preprocess_data(test_dir, img_size=img_size, grayscale=grayscale)
    except FileNotFoundError:
        logger.error("Testing dataset directory not found. Please run src/generate_dummy_data.py first.")
        return
        
    if len(X_train) == 0 or len(X_test) == 0:
        logger.error("Dataset is empty. Generate dummy data or add images to dataset/train and dataset/test.")
        return
        
    # Experiment 1: SVM with Linear Kernel
    linear_model, linear_metrics, y_pred_linear = train_and_evaluate_svm(
        X_train, y_train, X_test, y_test, kernel='linear', C=1.0
    )
    
    # Experiment 2: SVM with RBF Kernel
    rbf_model, rbf_metrics, y_pred_rbf = train_and_evaluate_svm(
        X_train, y_train, X_test, y_test, kernel='rbf', C=1.0, gamma='scale'
    )
    
    # Select best model based on F1 Score
    best_model_name = "Linear"
    best_model = linear_model
    best_metrics = linear_metrics
    y_pred_best = y_pred_linear
    
    if rbf_metrics['f1_score'] > linear_metrics['f1_score']:
        best_model_name = "RBF"
        best_model = rbf_model
        best_metrics = rbf_metrics
        y_pred_best = y_pred_rbf
        
    logger.info(f"Selected Best Model: SVM with {best_model_name} kernel.")
    
    # Print final classification report and confusion matrix for best model
    logger.info("\n--- Classification Report (Best Model) ---")
    logger.info("\n" + classification_report(y_test, y_pred_best, target_names=class_names))
    
    logger.info("--- Confusion Matrix (Best Model) ---")
    logger.info("\n" + str(confusion_matrix(y_test, y_pred_best)))
    
    # Generate and save plots for the best model
    cm_plot_path = os.path.join(screenshots_dir, 'confusion_matrix.png')
    plot_confusion_matrix(y_test, y_pred_best, class_names, save_path=cm_plot_path)
    
    pred_plot_path = os.path.join(screenshots_dir, 'prediction_results.png')
    plot_predictions(
        X_test, y_test, y_pred_best, class_names, 
        img_size=img_size, num_samples=10, save_path=pred_plot_path
    )
    
    # Save model and meta information using joblib
    model_save_path = os.path.join(models_dir, 'svm_cat_dog_model.pkl')
    model_package = {
        'model': best_model,
        'img_size': img_size,
        'grayscale': grayscale,
        'class_names': class_names,
        'metrics': best_metrics,
        'kernel': best_model_name
    }
    
    joblib.dump(model_package, model_save_path)
    logger.info(f"Best trained model saved to {model_save_path}")

if __name__ == '__main__':
    main()
