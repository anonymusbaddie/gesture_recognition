import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import joblib

# Load model
model = joblib.load("gesture_svm_model.pkl")

DATASET_PATH = "data"
CATEGORIES = ["rock", "paper", "scissors"]

X = []
y = []

# Load test data (use full dataset for evaluation visualization)
for label, category in enumerate(CATEGORIES):
    folder_path = os.path.join(DATASET_PATH, category)

    for file in os.listdir(folder_path):
        img_path = os.path.join(folder_path, file)
        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.resize(img, (128, 128))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        features = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm='L2-Hys'
        )

        X.append(features)
        y.append(label)

X = np.array(X)
y = np.array(y)

# Predict
y_pred = model.predict(X)

# Confusion Matrix
cm = confusion_matrix(y, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CATEGORIES)

disp.plot(cmap=plt.cm.Blues)
plt.title("Gesture Recognition Confusion Matrix")
plt.show()
