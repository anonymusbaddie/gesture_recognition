import cv2
import numpy as np
from skimage.feature import hog
import joblib
import sys

CATEGORIES = ["rock", "paper", "scissors"]

# Load model
model = joblib.load("gesture_svm_model.pkl")

# Image path from command line
image_path = sys.argv[1]

# Read image
img = cv2.imread(image_path)
img = cv2.resize(img, (128, 128))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Extract HOG
features = hog(
    gray,
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm='L2-Hys'
)

# Predict
prediction = model.predict([features])[0]

print("Predicted Gesture:", CATEGORIES[prediction])
