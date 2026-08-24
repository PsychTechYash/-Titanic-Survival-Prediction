# 🚢 Titanic Survival Prediction

A Machine Learning project that predicts whether a passenger survived the Titanic disaster using demographic and travel-related information.

## 📌 Project Overview

This project uses the Titanic dataset to build classification models that predict passenger survival.

The project includes:

- Data loading and exploration
- Feature selection
- Missing value handling
- Categorical data encoding
- Feature scaling
- Model training
- Model evaluation and comparison

## 🎯 Objective

The objective is to predict the target variable:

```text
Survived
```

Possible values:

- `1` → Passenger survived
- `0` → Passenger did not survive

## 📊 Features Used

The prediction models use the following features:

- Passenger class
- Sex
- Age
- Number of siblings/spouses aboard
- Number of parents/children aboard
- Fare
- Port of embarkation

## 🤖 Machine Learning Models

This project implements:

1. Logistic Regression
2. Random Forest Classifier

## 📈 Evaluation Metrics

The models are evaluated using:

- Accuracy Score
- Classification Report
- Confusion Matrix

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn

## 📂 Project Structure

```text
titanic-survival-prediction/
│
├── titanic_survival_prediction.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/your-username/titanic-survival-prediction.git
```

Move into the project directory:

```bash
cd titanic-survival-prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python titanic_survival_prediction.py
```

## 🔄 Project Workflow

1. Load the Titanic dataset.
2. Select relevant passenger features.
3. Split the data into training and testing sets.
4. Handle missing numerical and categorical values.
5. Scale numerical features and encode categorical features.
6. Train Logistic Regression and Random Forest models.
7. Evaluate both models.
8. Compare their accuracy and identify the best-performing model.

## 🌍 Applications

This project demonstrates a typical binary classification workflow that can be extended to applications such as:

- Customer churn prediction
- Loan approval prediction
- Medical risk classification
- Employee attrition prediction

## 🚀 Future Improvements

- Hyperparameter tuning
- Additional feature engineering
- Cross-validation
- ROC-AUC evaluation
- Model deployment using Flask or Streamlit

## 👨‍💻 Author

**Yash Vardhan**

B.Tech CSE (AI)  
VIT Bhopal University

## 📜 License

This project is created for educational and learning purposes.
