import os
import cv2
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Dataset path
DATASET_PATH = "Dataset"

# Categories
CATEGORIES = ["Cat", "Dog"]

# Image size
IMG_SIZE = 64

# Limit dataset size for faster training (use subset of images)
MAX_IMAGES_PER_CATEGORY = 200  # Use 200 images per category for reasonable training time

# Data containers
X = []
y = []

print("Loading dataset...")
print(f"Loading up to {MAX_IMAGES_PER_CATEGORY} images per category...")

# Load dataset
for category in CATEGORIES:

    folder_path = os.path.join(DATASET_PATH, category)
    label = CATEGORIES.index(category)
    
    print(f"\nLoading {category} images...")
    
    image_files = os.listdir(folder_path)
    total_images = len(image_files)
    print(f"Found {total_images} {category} images (will load {min(MAX_IMAGES_PER_CATEGORY, total_images)})")
    
    loaded_count = 0
    for idx, image_name in enumerate(image_files):
        
        # Limit number of images per category
        if loaded_count >= MAX_IMAGES_PER_CATEGORY:
            break
            
        try:
            image_path = os.path.join(folder_path, image_name)

            # Read image in grayscale
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            
            # Skip if image is None (corrupted or unreadable)
            if img is None:
                continue

            # Resize image
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            # Flatten image
            img = img.flatten()

            # Store data
            X.append(img)
            y.append(label)
            loaded_count += 1
            
            # Print progress every 100 images
            if loaded_count % 100 == 0:
                print(f"  Loaded {loaded_count}/{MAX_IMAGES_PER_CATEGORY} images...")

        except Exception as e:
            pass
    
    print(f"Successfully loaded {loaded_count} {category} images")

print("\nDataset loaded successfully.")

# Convert to numpy arrays
X = np.array(X)
y = np.array(y)

print("Total samples:", len(X))

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")

print("\nTraining SVM model...")
print("This may take several minutes depending on your system...")

# Create SVM model
model = SVC(kernel='linear', verbose=1)

# Train model
model.fit(X_train, y_train)

print("\nModel trained successfully.")

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

# Classification report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Save trained model
joblib.dump(model, "model.pkl")

print("\nModel saved as model.pkl")

# -----------------------------
# Single Image Prediction
# -----------------------------

# Load the trained model
print("\nLoading trained model...")
model = joblib.load("model.pkl")

# Test image prediction
test_image_path = "test_image.jpg"

print(f"\nAttempting to load test image from: {os.path.abspath(test_image_path)}")

if os.path.exists(test_image_path):
    print(f"File exists: {test_image_path}")
    print(f"File size: {os.path.getsize(test_image_path)} bytes")
    
    try:
        # Try to read the image
        img = cv2.imread(test_image_path)
        
        if img is None:
            print("Error: cv2.imread returned None. The image may be corrupted or in an unsupported format.")
            print("Attempting alternative reading method...")
            
            # Try PIL as fallback
            try:
                from PIL import Image
                pil_img = Image.open(test_image_path)
                print(f"Successfully opened with PIL. Image mode: {pil_img.mode}, Size: {pil_img.size}")
                
                # Convert to grayscale
                pil_img = pil_img.convert('L')
                # Convert to numpy array
                img = np.array(pil_img)
                print("Converted to grayscale numpy array")
            except Exception as e:
                print(f"PIL also failed: {str(e)}")
                img = None
        
        if img is not None:
            # Convert to grayscale if not already
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img.flatten().reshape(1, -1)
            
            prediction = model.predict(img)
            confidence = model.decision_function(img)
            
            predicted_label = "Cat" if prediction[0] == 0 else "Dog"
            print(f"\n✓ Prediction: {predicted_label}")
            print(f"  Confidence score: {confidence[0]:.4f}")
            
    except Exception as e:
        print(f"Error processing test image: {str(e)}")
        import traceback
        traceback.print_exc()
else:
    print(f"✗ Test image not found at: {os.path.abspath(test_image_path)}")