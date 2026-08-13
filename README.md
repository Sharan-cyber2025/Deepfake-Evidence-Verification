# Deepfake Evidence Verification

An AI-powered deepfake image detection and evidence verification system that uses EfficientNet-B0 and Explainable AI (XAI) techniques to classify digital images as REAL or FAKE.

The system is designed to support digital forensic analysis by providing prediction results, confidence scores, probability values, and supporting visual evidence.

---

## Team Members

| Name | Register Number |
|---|---|
| Sharan Prathyusha K. | 210425149056 |
| Lekha D | 210425149009 |

---

## Project Objective

The objective of this project is to develop a machine-learning-based system capable of detecting manipulated or deepfake images.

The system:

- Detects whether an image is REAL or FAKE
- Provides prediction confidence
- Calculates fake and real probabilities
- Uses deep learning for automatic feature extraction
- Provides supporting evidence using Explainable AI
- Can assist in digital forensic investigation

---

## Problem Statement

The rapid growth of AI-generated and manipulated media has made it increasingly difficult to distinguish authentic images from synthetic or altered content.

Traditional visual inspection may not reliably identify sophisticated manipulations.

Therefore, this project proposes an AI-based deepfake detection system that automatically analyzes image features and classifies them as REAL or FAKE while providing interpretable evidence for the prediction.

---

## Proposed Solution

The proposed system uses EfficientNet-B0, a convolutional neural network architecture, to learn visual patterns associated with real and manipulated images.

The overall workflow is:

```text
Input Image
     |
     v
Image Preprocessing
     |
     v
Image Resizing and Normalization
     |
     v
EfficientNet-B0
     |
     v
Deep Feature Extraction
     |
     v
Classification
     |
     v
REAL / FAKE
     |
     v
Confidence and Probability
     |
     v
Explainable AI
     |
     v
Evidence Summary

Machine Learning Approach
Learning Type
Supervised Learning
The model is trained using labeled images belonging to two classes:
0 -> FAKE
1 -> REAL
Model
EfficientNet-B0
EfficientNet-B0 is used because it provides a balance between classification performance, computational efficiency, model size, and feature extraction capability.
Dataset
The dataset is organized into three subsets:
datasets/
|
|-- train/
|   |-- fake/
|   `-- real/
|
|-- validation/
|   |-- fake/
|   `-- real/
|
`-- test/
    |-- fake/
    `-- real/
Dataset Distribution
Dataset	FAKE	REAL
Training	35,954	35,954
Validation	7,704	7,704
Testing	7,705	7,705
Total Images
95,? images
The exact total should be verified from the dataset before publishing the final README.
Dataset images are not included in this repository because of their size and distribution restrictions.
Preprocessing
Before feeding images into the neural network, preprocessing is performed to ensure consistent input.
The preprocessing pipeline includes:
Image loading
Image resizing
Tensor conversion
Pixel normalization
Dataset organization
Train, validation, and test separation
Why Preprocessing?
Preprocessing ensures that images have a consistent format and scale before being provided to the neural network.
This helps improve training stability and model performance.
Feature Extraction
EfficientNet-B0 automatically learns hierarchical visual features from the input images.
The network learns patterns such as:
Facial structures
Texture inconsistencies
Image artifacts
Local visual patterns
Manipulation-related features
These learned features are passed to the final classification layer.
Model Training
The training pipeline includes:
Dataset loading
Image preprocessing
EfficientNet-B0 initialization
Supervised training
Validation
Best-model selection
Model checkpoint saving
The model with the best validation performance is saved as:
models/best_model.pth
The trained model achieved a best validation accuracy of:
99.71%
Model Performance
The trained model was evaluated on 15,410 test images.
Test Results
Metric	Score
Accuracy	99.60%
Macro Precision	99.60%
Macro Recall	99.60%
Macro F1 Score	99.60%
Confusion Matrix
                 PREDICTED
              FAKE       REAL

ACTUAL FAKE    7673        32
ACTUAL REAL      29      7676
Prediction Results
Correct Predictions   : 15349 / 15410
Incorrect Predictions : 61 / 15410
FAKE Detection
Correctly identified fake     : 7673
Fake incorrectly called real  : 32
REAL Detection
Correctly identified real     : 7676
Real incorrectly called fake  : 29
Prediction System
The prediction module accepts an input image and produces:
Prediction
Confidence
Fake Probability
Real Probability
Evidence Summary
Example:
Prediction          : REAL
Model Confidence    : 99.85%

Fake Probability    : 0.15%
Real Probability    : 99.85%
Explainable AI
The project incorporates Explainable AI techniques to make the model's prediction easier to interpret.
Instead of providing only a classification result, the system aims to provide supporting visual evidence explaining which regions or patterns contributed to the prediction.
This is particularly useful in forensic applications where model decisions should not be treated as unexplained black-box outputs.
Technologies Used
Programming Language
Python
Deep Learning
PyTorch
Torchvision
EfficientNet-B0
Machine Learning
Supervised Learning
Image Classification
Deep Feature Extraction
Explainability
Grad-CAM
Explainable AI techniques
Development Tools
Visual Studio Code
Git
GitHub
Hardware Acceleration
The model can utilize Apple's MPS (Metal Performance Shaders) backend on compatible Apple Silicon devices.
Project Structure
Deepfake-Evidence-Verification/
|
|-- app.py
|
|-- models/
|   |-- model.py
|   |-- train.py
|   |-- evaluate.py
|   |-- predict.py
|   `-- best_model.pth
|
|-- preprocessing/
|   |-- resize_images.py
|   |-- extract_frames.py
|   `-- 03_split_dataset.py
|
|-- explainability/
|   |-- gradcam.py
|   |-- face_landmarks.py
|   `-- evidence_explainer.py
|
|-- frontend/
|   `-- app.py
|
|-- datasets/
|   `-- README.md
|
|-- requirements.txt
|-- .gitignore
`-- README.md
Installation
Clone the repository:
git clone https://github.com/Sharan-cyber2025/Deepfake-Evidence-Verification.git
Move into the project directory:
cd Deepfake-Evidence-Verification
Create a virtual environment:
python3 -m venv venv
Activate it on macOS or Linux:
source venv/bin/activate
Install the required dependencies:
pip install -r requirements.txt
Running the Project
Train the Model
python models/train.py
Evaluate the Model
python models/evaluate.py
Predict an Image
python models/predict.py
The prediction module analyzes the selected image and returns its classification, confidence, probabilities, and evidence summary.
Evaluation Report
After evaluation, the system generates an evaluation report containing:
Accuracy
Precision
Recall
F1 Score
Confusion Matrix
Class-wise performance
Example output file:
models/evaluation_report.txt
Digital Forensic Relevance
Deepfake media can be used to spread misinformation, impersonate individuals, manipulate evidence, and support fraudulent activities.
This project focuses on providing an additional computational layer for digital evidence analysis.
The system can potentially assist investigators by:
Screening suspicious images
Identifying possible manipulation
Providing confidence scores
Supporting visual interpretation
Prioritizing images for further forensic examination
Limitations
Although the model achieved high performance on the evaluated test dataset, model predictions should not be treated as absolute proof that an image is authentic or manipulated.
Performance can vary when the system encounters:
Completely new manipulation techniques
Unseen datasets
Heavy image compression
Low-resolution images
Significant image transformations
Adversarially manipulated inputs
Therefore, the system should be considered a decision-support tool and not a replacement for professional digital forensic examination.
Future Scope
Future improvements may include:
Video deepfake detection
Audio deepfake detection
Multimodal deepfake detection
Face-level manipulation localization
Advanced forensic artifact analysis
Improved cross-dataset generalization
Real-time deepfake detection
More advanced Explainable AI
Automated evidence report generation
Integration with digital forensic investigation workflows
Key Features
EfficientNet-B0 based deepfake detection
REAL / FAKE classification
Confidence score
Fake and Real probability
Explainable AI support
Evaluation metrics
Confusion matrix
Digital forensic evidence support
Apple MPS acceleration support
Current Result
The current trained model achieved:
Test Accuracy: 99.60%
on a test set containing:
15,410 images
The evaluation produced:
Correct Predictions   : 15,349
Incorrect Predictions : 61

Disclaimer
This project is developed for academic, research, and educational purposes.
AI-based predictions should be treated as supporting evidence and should be validated using appropriate forensic methods before being used for legal or investigative decisions.


Authors
Sharan Prathyusha K.
Register Number: 210425149056
Lekha D
Register Number: 21042514900
