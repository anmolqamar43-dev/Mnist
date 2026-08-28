# 🧠 MNIST Handwritten Digit Classifier

A Deep Learning-based web application that recognizes handwritten digits from **0 to 9** using the **MNIST dataset**.

The project uses **TensorFlow/Keras** to train the classification model and **FastAPI** to provide a simple web interface where users can upload an image and get the predicted digit.

## 📌 Project Overview

Handwritten digit recognition is a classic Computer Vision and Deep Learning problem.

In this project, an image of a handwritten digit is provided as input. The trained neural network processes the image and predicts which digit it represents.

### 🔄 Project Workflow

```text
MNIST Dataset
      ↓
Data Preprocessing
      ↓
Neural Network Training
      ↓
Model Evaluation
      ↓
Save Trained Model
      ↓
FastAPI Web Application
      ↓
Upload Digit Image
      ↓
Prediction
```

## 🚀 Features

* Recognizes handwritten digits from **0–9**
* Uses the MNIST dataset
* Image preprocessing before prediction
* Deep Learning model built with TensorFlow/Keras
* Trained model saved as a `.keras` file
* FastAPI backend
* Simple HTML/CSS frontend
* Real-time digit prediction through the web application

## 🛠️ Technologies Used

* **Python**
* **TensorFlow**
* **Keras**
* **NumPy**
* **FastAPI**
* **HTML**
* **CSS**
* **Uvicorn**

## 🧠 Model Architecture

The neural network contains:

* Flatten layer for converting the image into a one-dimensional array
* Dense hidden layers
* Output layer with **10 neurons**, representing digits `0–9`

Example:

```text
Input Image (28 × 28)
        ↓
     Flatten
        ↓
   Dense Layer
        ↓
   Dense Layer
        ↓
Output Layer (10 Classes)
        ↓
Predicted Digit
```

## 📊 Dataset

The project uses the **MNIST handwritten digit dataset**.

* Image size: `28 × 28` pixels
* Number of classes: `10`
* Classes: `0, 1, 2, 3, 4, 5, 6, 7, 8, 9`

## 📂 Project Structure

```text
MNIST-Digit-Classifier/
│
├── main.py
├── model.keras
├── requirements.txt
├── README.md
├── .gitignore
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
```

## ⚙️ Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Go to the project directory:

```bash
cd MNIST-Digit-Classifier
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Start the FastAPI server:

```bash
uvicorn main:app --reload
```

Then open the application in your browser.

```text
http://127.0.0.1:8000
```

## 📸 Application Screenshot

<img width="329" height="421" alt="image" src="https://github.com/user-attachments/assets/84296475-fcdf-4c8c-b8bf-c268a0250294" />
<img width="245" height="437" alt="image" src="https://github.com/user-attachments/assets/04cc578e-e492-45eb-8fcd-0983e1f9dbc3" />
<img width="802" height="408" alt="image" src="https://github.com/user-attachments/assets/b713ecb2-cc6c-4d54-ac09-9f99ef95281c" />


## 🎯 Learning Outcomes

Through this project, I gained practical experience in:

* Image classification
* Deep Learning fundamentals
* TensorFlow/Keras
* Data preprocessing
* Model training and evaluation
* Saving and loading trained models
* FastAPI application development
* Integrating Machine Learning models with a web application

## 🔮 Future Improvements

* Improve model accuracy
* Add a drawing canvas for handwritten digits
* Deploy the application online
* Improve the UI/UX
* Add prediction confidence scores

## 👩‍💻 Author

**Anmol Qamar**

Data Science Student | Machine Learning Enthusiast

---

⭐ If you find this project useful, feel free to explore the repository and share your feedback.

