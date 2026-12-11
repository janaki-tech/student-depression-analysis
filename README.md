# Student Depression Analysis Using Machine Learning

## Project Overview

Student Depression Analysis is a Machine Learning project developed to study student-related factors and their relationship with the depression status recorded in a dataset.

The project uses Python-based data analysis and classification techniques to build a Logistic Regression model. A Streamlit web application provides an interactive interface where users can enter student information and view the model's prediction.

The primary objective is to demonstrate the application of data preprocessing, exploratory data analysis, handling class imbalance, machine learning model development, and deployment through a web application.

## Project Objectives

- Analyze student-related information using data analysis techniques.
- Understand patterns and relationships among the available dataset features.
- Perform data cleaning and preprocessing.
- Handle missing values and categorical variables.
- Address class imbalance using SMOTE.
- Develop a classification model using Logistic Regression.
- Evaluate the model using appropriate classification metrics.
- Build an interactive application using Streamlit.

## Dataset Description

The dataset contains **4,464 records and 13 columns**.

It includes 12 input features and one target variable.

### Input Features

| Feature | Description |
|---|---|
| Gender | Gender category recorded in the dataset |
| Age | Age of the student |
| Family_background | Family background information |
| Relationship_status | Relationship status |
| Marital_status | Marital status |
| Living_style | Student's living arrangement |
| Current_semester | Current academic semester |
| CGPA | Cumulative Grade Point Average |
| friend_circle | Information about the student's friend circle |
| Health_condition | Health condition category |
| Cost_without_study | Cost-related information recorded in the dataset |
| Home_division | Home division category |

**Target Variable:** `Depression`

The target variable is used for classification.

## Technologies and Tools

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Imbalanced Data Handling:** Imbalanced-learn (SMOTE)
- **Model:** Logistic Regression
- **Web Framework:** Streamlit
- **Model Serialization:** Joblib
- **Development Environment:** Jupyter Notebook, VS Code

## Machine Learning Workflow

### 1. Data Loading and Exploration
Loaded the dataset using Pandas and examined its structure, dimensions, data types, statistical information, and feature distributions.

### 2. Data Preprocessing
Prepared the dataset for machine learning by identifying numerical and categorical columns and handling missing values.

### 3. Missing Value Handling
Used SimpleImputer:
- Median strategy for numerical features.
- Most frequent strategy for categorical features.

### 4. Categorical Encoding
Applied One-Hot Encoding to convert categorical variables into numerical representations.

### 5. Feature Scaling
Used StandardScaler to standardize numerical features.

### 6. Handling Class Imbalance
Applied SMOTE (Synthetic Minority Over-sampling Technique) to address class imbalance in the training data.

### 7. Model Development
Developed a Logistic Regression classification model using a machine learning pipeline that combines preprocessing, SMOTE, and classification.

### 8. Model Evaluation
Evaluated the classification model using suitable classification evaluation techniques, including:
- Confusion Matrix
- Precision
- Recall
- F1-Score
- Accuracy

### 9. Model Saving
Saved the trained machine learning pipeline using Joblib for reuse in the Streamlit application.

### 10. Web Application
Developed an interactive Streamlit application that accepts student information and displays the model's predicted class.

## Application Features

- Simple and interactive user interface.
- Student information input fields.
- Integrated trained machine learning pipeline.
- Prediction button for generating model output.
- Prediction result displayed directly in the application.

## Project Structure

```text
student-depression-analysis/
│
├── app.py
├── student_depression_model.pkl
├── requirements.txt
├── README.md
├── .gitignore
└── student_depression_analysis.ipynb
```

## Installation and Execution

### Prerequisites
- Python 3.10 or above
- pip
- Git

### Step 1: Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### Step 2: Navigate to the Project Directory

```bash
cd student-depression-analysis
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
streamlit run app.py
```

### Step 5: Access the Application

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## Future Enhancements

- Compare multiple classification algorithms.
- Improve model performance through hyperparameter tuning.
- Add interactive data visualizations.
- Include more detailed model evaluation results.
- Deploy the application to a cloud platform.
- Improve the user interface and application experience.

## Learning Outcomes

Through this project, I gained practical experience in:

- Data preprocessing and exploratory data analysis.
- Feature engineering and categorical encoding.
- Handling imbalanced datasets using SMOTE.
- Developing machine learning classification pipelines.
- Evaluating classification models.
- Saving and loading trained models using Joblib.
- Building interactive web applications using Streamlit.

## Disclaimer

This project is developed for academic and educational purposes. The model's output is a statistical prediction based on the dataset and should not be interpreted as a clinical assessment or mental-health diagnosis. It is not a substitute for professional mental-health support.

## Author

**Janaki Kulkarni**

GitHub: [Add your GitHub profile URL](https://github.com/)

**Project Domain:** Machine Learning | Data Science | Predictive Analytics | Streamlit
