import pandas as pd 
import joblib 
from sklearn.model_selection import train_test_split 
from sklearn.tree import DecisionTreeClassifier 
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report 
# Step 2: Load dataset 
data = pd.read_csv("loan_train.csv") 
# Step 3: Display first 5 rows 
print(data.head()) 
# Step 4: Check dataset information 
print(data.info()) 
# Step 5: Check missing values 
print(data.isnull().sum()) 
# Step 6: Drop Loan_ID because it is not useful for prediction 
data = data.drop("Loan_ID", axis=1) 
# Step 7: Fill missing values 
data["Gender"] = data["Gender"].fillna(data["Gender"].mode()[0]) 
data["Married"] = data["Married"].fillna(data["Married"].mode()[0]) 
data["Dependents"] = data["Dependents"].fillna(data["Dependents"].mode()[0]) 
data["Self_Employed"] = data["Self_Employed"].fillna(data["Self_Employed"].mode()[0]) 
data["LoanAmount"] = data["LoanAmount"].fillna(data["LoanAmount"].median()) 
data["Loan_Amount_Term"] = data["Loan_Amount_Term"].fillna(data["Loan_Amount_Term"].mode()[0]) 
data["Credit_History"] = data["Credit_History"].fillna(data["Credit_History"].mode()[0]) 
# Step 8: Convert Dependents value 3+ into 3 
data["Dependents"] = data["Dependents"].replace("3+", "3") 
 
# Step 9: Convert categorical columns into numeric form 
data["Gender"] = data["Gender"].map({"Male": 1, "Female": 0}) 
data["Married"] = data["Married"].map({"Yes": 1, "No": 0}) 
data["Education"] = data["Education"].map({"Graduate": 1, "Not Graduate": 0}) 
data["Self_Employed"] = data["Self_Employed"].map({"Yes": 1, "No": 0}) 
data["Property_Area"] = data["Property_Area"].map({ 
    "Rural": 0, 
    "Semiurban": 1, 
    "Urban": 2 
}) 
data["Loan_Status"] = data["Loan_Status"].map({"Y": 1, "N": 0}) 
 
# Step 10: Convert Dependents column into integer 
data["Dependents"] = data["Dependents"].astype(int) 
 
# Step 11: Separate input features and target variable 
X = data.drop("Loan_Status", axis=1) 
y = data["Loan_Status"] 
 
# Step 12: Split dataset into training and testing data 
X_train, X_test, y_train, y_test = train_test_split( 
    X, 
    y, 
    test_size=0.2, 
    random_state=42 
) 
 
# Step 13: Create Decision Tree model 
model = DecisionTreeClassifier( 
    criterion="gini", 
    max_depth=4, 
    random_state=42 
) 
 
# Step 14: Train the model 
model.fit(X_train, y_train) 
# Step 15: Predict test data 
y_pred = model.predict(X_test) 
# Step 16: Evaluate the model 
accuracy = accuracy_score(y_test, y_pred) 
cm = confusion_matrix(y_test, y_pred) 
report = classification_report(y_test, y_pred) 
print("Accuracy:", accuracy) 
print("Confusion Matrix:") 
print(cm) 
print("Classification Report:") 
print(report) 
# Step 17: Save trained model 
joblib.dump(model, "loan_model.pkl") 
# Step 18: Save feature column names 
joblib.dump(X.columns, "loan_features.pkl") 
print("Model and features saved successfully!")
