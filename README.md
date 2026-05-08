# Titanic Survival Prediction
## About the Project
This is a simple machine learning project where I tried to predict whether a passenger survived the Titanic disaster or not.
I used basic features like age, gender, ticket class, fare, and family details to train the model and make predictions

## Dataset
The dataset used is the classic Titanic dataset (`train.csv`), which contains information about passengers such as:

* Passenger class (Pclass)
* Gender (Sex)
* Age
* Number of siblings/spouses (SibSp)
* Number of parents/children (Parch)
* Fare paid
* Port of embarkation (Embarked)
* 
## What I Did
* Cleaned the data by handling missing values
* Converted categorical data into numerical form using encoding
* Created some extra features:

  * **FamilySize** = number of family members onboard
  * **PricePerHead** = fare divided by number of people
  * 
## Model Used
I used **Gradient Boosting Classifier** from scikit-learn to train the model.

## Performance
The model is evaluated using an 80/20 train-test split and accuracy score.

## How to Run the Project
1. Install the required libraries:
pip install -r requirements.txt
2. Run the Python file:
python code/prediction.py

## Project Structure
Titanic-Survival-Prediction/
│── code/
│   └── prediction.py
│── data/
│   └── train.csv
│── requirements.txt
│── README.md

## Author

Chinmay
