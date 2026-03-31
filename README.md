# Gesture Recognition for Human-Robot Interaction
### UC Berkeley ML/AI Capstone Project
### Author: Karthik T Vishnuraman
### Date: March 2026

---

## Project Overview

Imagine being able to control a robot or a smart device simply by waving your
hand or holding up your palm. This project builds a proof-of-concept system
that can recognize three common human gestures — **neutral** (doing nothing),
**stop** (raised hand), and **wave** (side-to-side hand motion) — using only
a camera and machine learning.

The system works by detecting key points on a person's body (such as shoulders
and wrists) from a video frame and using those measurements to classify which
gesture the person is performing. No wearable devices, no special equipment —
just a camera and a trained model.

This type of technology has real-world applications in:
- Human-robot interaction (telling a robot to stop or come closer)
- Accessibility tools (hands-free device control)
- Smart home systems (gesture-based commands)
- Automotive safety (driver gesture recognition)

---

## The Problem

Current gesture recognition systems either require expensive hardware (depth
cameras, motion capture suits) or rely on large, pre-existing datasets that
may not reflect real-world usage. This project asks:

> **Can we build a reliable gesture classifier from scratch using only a
> standard camera, a pre-trained pose detection model, and a small custom
> dataset?**

The answer, demonstrated in this project, is yes — at least for a controlled
proof-of-concept setting.

---

## Dataset

The dataset was built entirely from scratch for this project. No pre-existing
gesture dataset was used.

### How the data was collected

1. Three short videos were recorded on an iPhone — one video per gesture
   (neutral, stop, wave).
2. Every 10th frame was extracted from each video, up to 60 frames per gesture,
   giving **180 total frames**.
3. Each frame was processed using **MediaPipe Pose** — a pre-trained body
   landmark detection model developed by Google — to identify the positions
   of key body joints (shoulders and wrists).
4. From those joint positions, 15 measurements (features) were calculated
   that capture how the arms and hands are positioned relative to the body.

### Dataset summary

| Property | Value |
|---|---|
| Total samples | 180 |
| Samples per gesture | 60 (perfectly balanced) |
| Gesture classes | neutral, stop, wave |
| Number of features | 15 |
| Data collection method | Custom iPhone recordings + MediaPipe Pose |

### Features used

Rather than using all 33 body landmarks detected by MediaPipe, we focused on
the four most relevant joints for upper-body gesture recognition:

- Left shoulder and right shoulder
- Left wrist and right wrist

From these four joints, we calculated 15 features including:
- Raw joint positions (normalized to be independent of image size)
- Shoulder center position (midpoint between both shoulders)
- Wrist height relative to the shoulder center (is the hand raised or lowered?)
- Distance of each wrist from the shoulder center (how far is the arm extended?)
- Distance between the two wrists (are the hands together or spread apart?)

These features were specifically chosen because they capture the key physical
differences between the three gestures intuitively and efficiently.

---

## Methods

### Tools and Libraries

| Tool | Purpose |
|---|---|
| MediaPipe Pose | Body landmark detection from images |
| OpenCV | Image reading and annotation |
| pandas / numpy | Data handling and feature calculation |
| scikit-learn | Model training and evaluation |
| matplotlib / seaborn | Charts and visualizations |

### Machine Learning Pipeline

The project follows a standard machine learning workflow:

1. **Data collection** – Record videos, extract frames, detect body landmarks
2. **Feature engineering** – Calculate meaningful measurements from landmark positions
3. **Exploratory data analysis** – Understand the data before modeling
4. **Model training** – Train multiple classifiers on the dataset
5. **Model evaluation** – Compare models using accuracy, precision, recall, and F1-score
6. **Visual demo** – Verify the pipeline on real images with annotated predictions

### Models Trained and Compared

Four machine learning models were trained and compared:

| Model | Brief Description |
|---|---|
| **Logistic Regression** | A simple, interpretable linear classifier used as the baseline |
| **Random Forest** | An ensemble of decision trees that handles complex patterns well |
| **Support Vector Machine (SVM)** | Finds the best decision boundary between classes |
| **K-Nearest Neighbors (KNN)** | Classifies based on similarity to nearby training examples |

All models were trained on 70% of the data (126 samples) and evaluated on the
remaining 30% (54 samples) that were never seen during training.

---

## Results

### Model Performance

All four models achieved perfect performance on the held-out test set:

| Model | Test Accuracy | Notes |
|---|---|---|
| Logistic Regression | 100% | Simple and fully interpretable |
| Random Forest | 100% | Also provides feature importance scores |
| SVM | 100% | Strong performance on small datasets |
| KNN | 100% | Performs well when classes are clearly separated |

### Why 100% accuracy?

A perfect score might seem suspicious, but it is expected here for three
reasons:

1. **The three gestures are visually very different from each other.** A raised
   hand (stop) looks nothing like a relaxed arm (neutral) or a side-to-side
   wave. The engineered features capture these differences cleanly.

2. **The dataset is small and controlled.** All recordings were made by one
   person in one environment with consistent lighting and background. The model
   has not been tested in varied conditions.

3. **The features are highly informative.** Wrist height relative to the
   shoulder center alone is almost sufficient to separate the three classes —
   the model does not need to work hard to distinguish them.

This result should be interpreted as a **successful proof of concept**, not as
a guarantee of real-world robustness.

### Key Finding: What matters most

The Random Forest model provides a built-in measure of which features were most
useful for making predictions. The analysis showed that:

- **Wrist height relative to the shoulder center** was the single most
  important feature — whether the hand is raised or lowered is the clearest
  signal for gesture type.
- **Wrist distance from the shoulder center** was the second most important —
  how far the arm is extended helps separate wave from neutral.
- **Raw shoulder positions** contributed less because the shoulders stay
  relatively stable regardless of which gesture is being performed.

### Exploratory Data Analysis Findings

Before training any model, we visualized the data to confirm the features
were meaningful:

- The class distribution was perfectly balanced (60 samples per gesture),
  meaning the model could not "cheat" by always predicting the most common class.
- Feature distribution plots confirmed that wrist position and distance
  features separate the three gesture classes visually, even before any
  machine learning is applied.

---

## Limitations

This project is a proof of concept with several important limitations:

- **Single subject:** All data comes from one person. The model has not been
  tested on other individuals and may not generalize to people with different
  body proportions or movement styles.

- **Controlled environment:** Videos were recorded indoors with good lighting
  and a plain background. Performance in different lighting conditions or
  cluttered backgrounds is unknown.

- **Small dataset:** 180 samples (60 per gesture) is sufficient to demonstrate
  the concept but is far too small for a production system.

- **Static frames only:** Each frame is classified independently. The system
  does not use motion information (how the gesture moves over time), which
  limits its ability to distinguish gestures that look similar in a single frame.

- **Three gestures only:** Real human-robot interaction would require a much
  larger vocabulary of gestures.

---

## Suggestions for Next Steps

To move this from a proof of concept to a more robust system, the following
improvements are recommended:

1. **Collect data from multiple people** in different environments to make the
   model generalizable.

2. **Add more gesture classes** such as "point," "come here," "thumbs up," or
   "hands up" to make the system more useful in practice.

3. **Incorporate motion over time** by using sequences of frames rather than
   individual frames, allowing the model to recognize dynamic gestures like
   a wave more reliably.

4. **Test in real-world conditions** — varying lighting, different clothing,
   partial body visibility, and moving backgrounds.

5. **Explore more advanced models** such as deep learning approaches that can
   learn features directly from images without manual feature engineering.

6. **Deploy as a real-time system** using a live camera feed once the model
   is trained on a larger and more diverse dataset.

---

## Repository Structure

gesture_capstone_module_24/
│
├── notebooks/
│ ├── Capstone_Project_MLAI_1_module_20.ipynb # Data exploration and baseline classifier
│ └── Capstone_Project_MLAI_2_module_24.ipynb # Model comparison and findings
│
├── data/
│ └── processed
│ |   └──gesture_keypoints_features.csv # Final feature dataset (180 samples)
| |___raw_images
|    |___frames.zip
│
└── README.md # This file

---

## How to Reproduce

### Requirements
All code runs in Google Colab. No local installation is needed.

### Steps

**For Notebook 1 (EDA and Baseline Model):**

1. Open `Capstone_Project_MLAI_1_module_20.ipynb` in Google Colab
2. Run the first two cells to install dependencies:
   - `mediapipe==0.10.14`
   - `opencv-python`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`
3. When prompted, upload `frames.zip` (containing the `neutral/`, `stop/`,
   and `wave/` frame image folders)
4. Run all remaining cells from top to bottom
5. All outputs, charts, and model results will be reproduced automatically

**For Notebook 2 (Model Comparison and Final Results):**

1. Open `capstone_project_MLAI_2_module_24.ipynb` in Google Colab
2. Run the first cell to install dependencies (same libraries as above)
3. When prompted, upload `gesture_keypoints_features.csv` from the
   `data/processed/` folder in this repository
4. Run all remaining cells from top to bottom
5. All four model results, confusion matrices, feature importance chart,
   and comparison summary will be reproduced automatically

### Notes
- Each new Colab session requires reinstalling dependencies and re-uploading
  data files, as Colab does not persist files or packages between sessions.
- Dependency installation typically takes 1-2 minutes.
- Total runtime for each notebook is approximately 3-5 minutes.
