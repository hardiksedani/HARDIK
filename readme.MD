# Machine Learning Experiments 2–10
# Experiment 2 – Implement Linear Regression Using Python

## Part A: Linear Regression with generated sample data

**Dataset:** Generated inside the program using NumPy.

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed(0)
x = np.random.rand(100, 1)
y = 2 + 3 * x + np.random.rand(100, 1)

model = LinearRegression()
model.fit(x, y)
y_predicted = model.predict(x)

mse = mean_squared_error(y, y_predicted)
r2 = r2_score(y, y_predicted)

print("Slope:", model.coef_)
print("Intercept:", model.intercept_)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

plt.scatter(x, y, s=10)
plt.xlabel("x-Values from 0 to 1")
plt.ylabel("y-Values")
plt.plot(x, y_predicted, color="r")
plt.show()
```

## Part B: Linear Regression with Agriculture Irrigation dataset

**Dataset:** `agriculture_irrigation_linear_regression_100_2chatgpt.csv`

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = pd.read_csv("agriculture_irrigation_linear_regression_100_2chatgpt.csv")

print("First 5 Rows of Dataset")
print(data.head())

X = data[["Temperature", "Humidity", "Rainfall_mm", "SoilMoisture"]]
y = data["WaterRequirement_Litres"]

model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)

mae = mean_absolute_error(y, y_pred)
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y, y_pred)

print("\n----------- Linear Regression Results -----------")
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
print("Mean Absolute Error (MAE):", round(mae, 2))
print("Mean Squared Error (MSE):", round(mse, 2))
print("Root Mean Squared Error (RMSE):", round(rmse, 2))
print("R2 Score:", round(r2, 4))

comparison = pd.DataFrame({"Actual": y, "Predicted": y_pred})
print("\nActual vs Predicted Values")
print(comparison.head(10))

plt.figure(figsize=(8, 6))
plt.scatter(y, y_pred, color="blue")
plt.plot([y.min(), y.max()], [y.min(), y.max()], color="red", linewidth=2)
plt.title("Actual vs Predicted Water Requirement")
plt.xlabel("Actual Water Requirement")
plt.ylabel("Predicted Water Requirement")
plt.grid(True)
plt.show()
```

---

# Experiment 3 – Logistic Regression Using Python

**Dataset:** `climate_heatwave_100.csv`

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

# Load and display the dataset
df = pd.read_csv("climate_heatwave_100.csv")
print("First Five Records")
print(df.head())
print("\nDataset Information")
print(df.info())
print("\nMissing Values")
print(df.isnull().sum())

# Encode the text columns
for column in ["City", "Region", "Heatwave"]:
    df[column] = LabelEncoder().fit_transform(df[column])

df.drop("Date", axis=1, inplace=True)
X = df.drop("Heatwave", axis=1)
y = df["Heatwave"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print("\nModel Evaluation")
print("Accuracy    :", round(accuracy, 4))
print("Precision   :", round(precision, 4))
print("Recall      :", round(recall, 4))
print("F1 Score    :", round(f1, 4))
print("ROC-AUC Score:", round(roc_auc, 4))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix")
print(cm)

print("\nClassification Report")
print(classification_report(y_test, y_pred))

print("\nModel Parameters")
print("Intercept:", model.intercept_[0])
print("\nCoefficients:")
for feature, coef in zip(X.columns, model.coef_[0]):
    print(f"{feature:15s} : {coef:.4f}")

result = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred})
print("\nSample Predictions")
print(result.head(10))

fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color="blue", linewidth=2,
         label=f"ROC Curve (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], color="red", linestyle="--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Receiver Operating Characteristic (ROC) Curve")
plt.xlim([0, 1])
plt.ylim([0, 1.05])
plt.legend(loc="lower right")
plt.grid(True)
plt.show()
```

---

# Experiment 4 – Linear Regression Using Gradient Descent

**Dataset:** `agriculture_irrigation_linear_regression_100_2chatgpt.csv`

The supplied practical uses `SoilMoisture` as the input and generates the target values using the same formula shown in the PDF.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = pd.read_csv("agriculture_irrigation_linear_regression_100_2chatgpt.csv")

print("=" * 80)
print("First Five Records")
print(data.head())
print("\nDataset Shape:", data.shape)
print("\nColumn Names:")
print(data.columns)
print("\nDataset Information")
print(data.info())
print("\nStatistical Summary")
print(data.describe())

X = data["SoilMoisture"].values
np.random.seed(42)
Y = 25 + 2.5 * X + np.random.normal(0, 3, len(X))

X_norm = (X - X.mean()) / X.std()
m = len(X_norm)
theta0 = 0
theta1 = 0
learning_rate = 0.01
iterations = 1000
cost_history = []

for i in range(iterations):
    predictions = theta0 + theta1 * X_norm
    error = predictions - Y
    cost = np.sum(error ** 2) / (2 * m)
    cost_history.append(cost)

    d_theta0 = np.sum(error) / m
    d_theta1 = np.sum(error * X_norm) / m
    theta0 -= learning_rate * d_theta0
    theta1 -= learning_rate * d_theta1

    if i == 0:
        print(f"Initial Cost (Iteration 1)       : {cost:.4f}")
    elif (i + 1) % 200 == 0 and (i + 1) < iterations:
        print(f"Intermediate Cost (Iteration {i + 1:4d}) : {cost:.4f}")
    elif i + 1 == iterations:
        print(f"Final Cost (Iteration {iterations:4d})      : {cost:.4f}")

predictions = theta0 + theta1 * X_norm
mse = np.mean((Y - predictions) ** 2)
rmse = np.sqrt(mse)
ss_total = np.sum((Y - np.mean(Y)) ** 2)
ss_residual = np.sum((Y - predictions) ** 2)
r2 = 1 - (ss_residual / ss_total)

print("\nTraining Completed Successfully")
print("\nTheta0 (Intercept):", round(theta0, 4))
print("Theta1 (Slope):", round(theta1, 4))
print("\nModel Evaluation")
print("Mean Squared Error :", round(mse, 4))
print("Root Mean Squared Error:", round(rmse, 4))
print("R2 Score :", round(r2, 4))

result = pd.DataFrame({"Actual": Y, "Predicted": predictions})
print("\nFirst 10 Actual vs Predicted Values")
print(result.head(10))

x_line = np.linspace(X_norm.min(), X_norm.max(), 100)
y_line = theta0 + theta1 * x_line

plt.figure(figsize=(8, 5))
plt.scatter(X_norm, Y, label="Actual Data")
plt.plot(x_line, y_line, linewidth=3, label="Regression Line")
plt.title("Univariate Linear Regression using Gradient Descent")
plt.xlabel("Normalized Soil Moisture")
plt.ylabel("Yield")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(range(1, iterations + 1), cost_history, linewidth=2)
plt.title("Cost Function vs Iterations")
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 5))
plt.scatter(Y, predictions, label="Predictions")
min_val = min(Y.min(), predictions.min())
max_val = max(Y.max(), predictions.max())
plt.plot([min_val, max_val], [min_val, max_val], linewidth=2, label="Ideal Line")
plt.title("Actual vs Predicted Values")
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.legend()
plt.grid(True)
plt.show()
```

---

# Experiment 5 – K-Nearest Neighbors (KNN) Classification

**Dataset:** `satellite_telemetry_100.csv`

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

df = pd.read_csv("satellite_telemetry_100.csv")
print(df.head())
print(df.info())

# Separate inputs and output
df = df.drop(columns=["Timestamp"])
X = df.drop(columns=["Success"])
y = df["Success"]
print(X.head())
print(y.head())

categorical_features = ["DataType", "Payload", "Priority", "Mode"]
numeric_features = ["Battery", "SignalStrength_dBm"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

scaler = StandardScaler()
X_train_num = scaler.fit_transform(X_train[numeric_features])
X_test_num = scaler.transform(X_test[numeric_features])

encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
X_train_cat = encoder.fit_transform(X_train[categorical_features])
X_test_cat = encoder.transform(X_test[categorical_features])

X_train_processed = np.hstack([X_train_num, X_train_cat])
X_test_processed = np.hstack([X_test_num, X_test_cat])

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_processed, y_train)
y_pred = knn.predict(X_test_processed)

print("Predicted values:")
print(y_pred)
print("\nActual values:")
print(y_test.values)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=knn.classes_)
display.plot(cmap=plt.cm.Blues)
plt.show()
```

---

# Experiment 6 – Decision Tree Classification

## Part 1: Employee Salary Classification

**Dataset:** `salaries.csv`

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix, classification_report

df = pd.read_csv("salaries.csv")
print("First 5 rows:")
print(df.head())
print("\nDataset Shape:")
print(df.shape)
print("\nColumns:")
print(df.columns)

X = df[["company", "job", "degree"]].copy()
y = df["salary_more_then_100k"]
label_encoders = {}

for column in X.columns:
    encoder = LabelEncoder()
    X[column] = encoder.fit_transform(X[column])
    label_encoders[column] = encoder

print("\nEncoded Features:")
print(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)
print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

model = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)
model.fit(X_train, y_train)
print("\nDecision Tree training completed.")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
cm = confusion_matrix(y_test, y_pred)

print("\nAccuracy:", round(accuracy, 4))
print("Accuracy (%):", round(accuracy * 100, 2))
print("\nPrecision:", round(precision, 4))
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["Salary <= 100K", "Salary > 100K"],
    zero_division=0
))

plt.figure(figsize=(18, 10))
plot_tree(model, feature_names=X.columns,
          class_names=["<=100K", ">100K"], filled=True, rounded=True)
plt.title("Decision Tree - Employee Salary Classification")
plt.show()

new_employee = pd.DataFrame({
    "company": ["google"],
    "job": ["business manager"],
    "degree": ["masters"]
})

for column in new_employee.columns:
    new_employee[column] = label_encoders[column].transform(new_employee[column])

prediction = model.predict(new_employee)
print("\nNew Employee Prediction:")
if prediction[0] == 1:
    print("Employee is predicted to earn MORE than 100K.")
else:
    print("Employee is predicted to earn 100K or LESS.")
```

## Part 2: Titanic Survival Prediction

**Dataset:** `titanic.csv`

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix, classification_report

df = pd.read_csv("titanic.csv")
print("First 5 rows:")
print(df.head())
print("\nDataset Shape:")
print(df.shape)
print("\nColumns:")
print(df.columns)

features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
X = df[features].copy()
y = df["Survived"]

# These fills are present in the original practical because Titanic has missing values.
X["Age"] = X["Age"].fillna(X["Age"].median())
X["Fare"] = X["Fare"].fillna(X["Fare"].median())
X["Embarked"] = X["Embarked"].fillna(X["Embarked"].mode()[0])

X = pd.get_dummies(X, columns=["Sex", "Embarked"], drop_first=True)
print("\nProcessed Features:")
print(X.head())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

model = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)
model.fit(X_train, y_train)
print("\nDecision Tree training completed.")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\nAccuracy:", round(accuracy, 4))
print("Accuracy (%):", round(accuracy * 100, 2))
print("\nPrecision:", round(precision, 4))
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["Did Not Survive", "Survived"]
))

plt.figure(figsize=(20, 10))
plot_tree(model, feature_names=X.columns,
          class_names=["Did Not Survive", "Survived"],
          filled=True, rounded=True)
plt.title("Decision Tree - Titanic Survival")
plt.show()

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("Titanic Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.xticks([0, 1], ["Did Not Survive", "Survived"])
plt.yticks([0, 1], ["Did Not Survive", "Survived"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.colorbar()
plt.show()

new_passenger = pd.DataFrame({
    "Pclass": [1], "Sex": ["female"], "Age": [25],
    "SibSp": [0], "Parch": [0], "Fare": [80], "Embarked": ["C"]
})
new_passenger["Sex_male"] = (new_passenger["Sex"] == "male").astype(int)
new_passenger["Embarked_Q"] = (new_passenger["Embarked"] == "Q").astype(int)
new_passenger["Embarked_S"] = (new_passenger["Embarked"] == "S").astype(int)
new_passenger = new_passenger.drop(columns=["Sex", "Embarked"])
new_passenger = new_passenger.reindex(columns=X.columns, fill_value=0)

prediction = model.predict(new_passenger)
print("\nNew Passenger Prediction:")
if prediction[0] == 1:
    print("Passenger is predicted to SURVIVE.")
else:
    print("Passenger is predicted to NOT SURVIVE.")
```

---

# Experiment 7 – Support Vector Machine (SVM)

**Dataset:** `climate_svm_binary_dataset.xlsx`

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_excel("climate_svm_binary_dataset.xlsx")
print(df.head())
print(df.shape)
print(df.columns)

X = df[[
    "Temperature_C", "Humidity_Percent", "Rainfall_mm",
    "Wind_Speed_kmh", "Pressure_hPa"
]]
y = df["Climate_Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = SVC(kernel="linear", C=1.0)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
print("Accuracy (%):", accuracy * 100)

class_order = ["Normal", "Extreme"]
cm = confusion_matrix(y_test, y_pred, labels=class_order)
print("Confusion Matrix:")
print(cm)
print("Classification Report:")
print(classification_report(y_test, y_pred, labels=class_order, target_names=class_order))

# Temperature vs humidity
plt.figure(figsize=(8, 5))
for climate in df["Climate_Class"].unique():
    subset = df[df["Climate_Class"] == climate]
    plt.scatter(subset["Temperature_C"], subset["Humidity_Percent"],
                label=climate, s=80)
plt.xlabel("Temperature (°C)")
plt.ylabel("Humidity (%)")
plt.title("Temperature vs Humidity by Climate Class")
plt.legend()
plt.grid(True)
plt.show()

# Temperature vs rainfall
plt.figure(figsize=(8, 5))
for climate in df["Climate_Class"].unique():
    subset = df[df["Climate_Class"] == climate]
    plt.scatter(subset["Temperature_C"], subset["Rainfall_mm"],
                label=climate, s=80)
plt.xlabel("Temperature (°C)")
plt.ylabel("Rainfall (mm)")
plt.title("Temperature vs Rainfall by Climate Class")
plt.legend()
plt.grid(True)
plt.show()

# Feature distribution
plt.figure(figsize=(10, 6))
df[["Temperature_C", "Humidity_Percent", "Rainfall_mm",
    "Wind_Speed_kmh", "Pressure_hPa"]].boxplot()
plt.title("Distribution of Climate Features")
plt.ylabel("Value")
plt.xticks(rotation=20)
plt.grid(True)
plt.show()

# SVM decision boundary using temperature and humidity
X_vis = df[["Temperature_C", "Humidity_Percent"]]
y_vis = df["Climate_Class"]
scaler_vis = StandardScaler()
X_vis_scaled = scaler_vis.fit_transform(X_vis)
svm_vis = SVC(kernel="linear", C=1.0)
svm_vis.fit(X_vis_scaled, y_vis)

plt.figure(figsize=(8, 6))
for climate in y_vis.unique():
    subset = X_vis_scaled[y_vis == climate]
    plt.scatter(subset[:, 0], subset[:, 1], s=80, label=climate)

x_min = X_vis_scaled[:, 0].min() - 1
x_max = X_vis_scaled[:, 0].max() + 1
y_min = X_vis_scaled[:, 1].min() - 1
y_max = X_vis_scaled[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500),
                     np.linspace(y_min, y_max, 500))
Z = svm_vis.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
class_values = {name: i for i, name in enumerate(y_vis.unique())}
Z_numeric = np.vectorize(class_values.get)(Z)

plt.contourf(xx, yy, Z_numeric, alpha=0.2, cmap="coolwarm")
plt.xlabel("Standardized Temperature")
plt.ylabel("Standardized Humidity")
plt.title("SVM Decision Boundary")
plt.legend()
plt.grid(True)
plt.show()
```

---

# Experiment 8 – Random Forest Regression

**Dataset used here:** `battery_btms_100.csv`

The provided Experiment 8 PDF uses `temps.csv`, which was not uploaded. This version keeps the same Random Forest Regressor, 100 trees, 80/20 split, evaluation metrics, and first-tree visualization, but uses `BatteryTemp` as the target from your uploaded battery sensor dataset.

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.tree import plot_tree

df = pd.read_csv("battery_btms_100.csv")
print("First 5 rows:")
print(df.head())
print("\nColumn names:")
print(df.columns.tolist())

X = df[["Voltage", "Current", "CoolantTemp", "FlowRate", "Pressure"]]
y = df["BatteryTemp"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Results:")
print(f"Predicted Value: {y_pred[0]:.2f}")
print(f"Actual Value: {y_test.iloc[0]:.2f}")
print(f"Mean Squared Error: {mse:.2f}")
print(f"R-squared Score: {r2:.2f}")

fig, ax = plt.subplots(figsize=(20, 10), dpi=300)
plot_tree(model.estimators_[0], feature_names=X.columns,
          filled=True, rounded=True, ax=ax)
plt.tight_layout()
fig.savefig("model_individualtree.png")
plt.show()
```

---

# Experiment 9 – K-Means Clustering

**Dataset:** `Country_data.csv` (provided as a separate file alongside this README)

```python
import os
import warnings
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid")

df = pd.read_csv("Country_data.csv")
features = df.drop(columns=["country"])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

wcss_list = []
silhouette_list = []

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    wcss_list.append(kmeans.inertia_)
    if k >= 2:
        silhouette_list.append(silhouette_score(X_scaled, labels))

optimal_k = 3
kmeans_model = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
labels = kmeans_model.fit_predict(X_scaled)
df["Cluster"] = labels

cluster_map = {
    0: "Developed",
    1: "Underdeveloped (High Priority)",
    2: "Developing"
}
df["Economic_Group"] = df["Cluster"].map(cluster_map)

centroids_orig = scaler.inverse_transform(kmeans_model.cluster_centers_)
centroids_df = pd.DataFrame(centroids_orig, columns=features.columns)

wcss_val = kmeans_model.inertia_
sil_val = silhouette_score(X_scaled, labels)
db_val = davies_bouldin_score(X_scaled, labels)
ch_val = calinski_harabasz_score(X_scaled, labels)

df.to_csv("Categorized_Country_Data.csv", index=False)

print("=" * 70)
print("       K-MEANS CLUSTERING EVALUATION METRICS")
print("=" * 70)
print("\n[1] ELBOW METHOD & SILHOUETTE SCORE PER K VALUE:")
print(f"{'K':<5} | {'WCSS / Inertia':<18} | {'Silhouette Score':<18}")
for k in range(1, 11):
    w_val = wcss_list[k - 1]
    s_val = f"{silhouette_list[k - 2]:.4f}" if k >= 2 else "N/A"
    print(f"{k:<5} | {w_val:<18.2f} | {s_val:<18}")

print("\n[2] FINAL MODEL EVALUATION METRICS (For K=3):")
print(f"Within-Cluster Sum of Squares (WCSS / Inertia): {wcss_val:.2f}")
print(f"Silhouette Score: {sil_val:.4f}")
print(f"Davies-Bouldin Index: {db_val:.4f}")
print(f"Calinski-Harabasz Index: {ch_val:.4f}")

print("\n[3] CLUSTER DISTRIBUTION (COUNT & PERCENTAGE):")
counts = df["Economic_Group"].value_counts()
for label, count in counts.items():
    pct = count / len(df) * 100
    print(f"{label:<35}: {count:3d} countries ({pct:.1f}%)")

print("\n[4] MEAN INDICATOR VALUES BY CLUSTER (ORIGINAL UNITS):")
mean_df = df.groupby("Economic_Group")[features.columns].mean().round(2).T
print(mean_df.to_string())
print("=" * 70)

fig, axes = plt.subplots(1, 3, figsize=(20, 5))

axes[0].plot(range(1, 11), wcss_list, marker="o", linestyle="--",
             color="#2b5c8f", linewidth=2, markersize=7)
axes[0].set_title("1. Elbow Method For Optimal K", fontsize=13, fontweight="bold", pad=12)
axes[0].set_xlabel("Number of Clusters (K)")
axes[0].set_ylabel("WCSS (Inertia)")
axes[0].axvline(x=3, color="#c0392b", linestyle=":", linewidth=2,
                label="Elbow Point at K=3")
axes[0].legend()

sns.scatterplot(data=df, x="gdpp", y="child_mort", hue="Economic_Group",
                palette="viridis", ax=axes[1], s=70, edgecolor="k", alpha=0.85)
axes[1].scatter(centroids_df["gdpp"], centroids_df["child_mort"],
                c="red", s=220, marker="X", edgecolor="black",
                label="Cluster Centroids", zorder=10)
axes[1].set_title("2. K-Means: GDP per Capita vs Child Mortality", fontsize=13,
                  fontweight="bold", pad=12)
axes[1].set_xlabel("GDP per Capita ($)")
axes[1].set_ylabel("Child Mortality (per 1,000)")
axes[1].legend()

sns.scatterplot(data=df, x="income", y="child_mort", hue="Economic_Group",
                palette="viridis", ax=axes[2], s=70, edgecolor="k", alpha=0.85)
axes[2].scatter(centroids_df["income"], centroids_df["child_mort"],
                c="red", s=220, marker="X", edgecolor="black",
                label="Cluster Centroids", zorder=10)
axes[2].set_title("3. K-Means: Net Income vs Child Mortality", fontsize=13,
                  fontweight="bold", pad=12)
axes[2].set_xlabel("Net Income Per Person ($)")
axes[2].set_ylabel("Child Mortality (per 1,000)")
axes[2].legend()

plt.tight_layout()
plt.savefig("kmeans_direct_features.png", dpi=300)
plt.show()
```

---

# Experiment 10 – Principal Component Analysis (PCA)

**Dataset:** `parkinsons.data`

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

data = pd.read_csv("parkinsons.data")
print("Original Dataset Shape:", data.shape)
print(data.head())

X = data.drop(columns=["name", "status"], errors="ignore")
y = data["status"]
X = X.select_dtypes(include="number")
print("\nNumber of Input Features:", X.shape[1])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X_scaled)

pca_data = pd.DataFrame(X_reduced, columns=["PC1", "PC2"], index=data.index)
pca_data["Status"] = y

print("\nReduced Dataset:")
print(pca_data.head())
print("\nReduced Dataset Shape:", pca_data.shape)
print("\nPrincipal Components:")
print("PC1 = First Principal Component")
print("PC2 = Second Principal Component")
print("\nExplained Variance Ratio:")
print("PC1:", round(pca.explained_variance_ratio_[0] * 100, 2), "%")
print("PC2:", round(pca.explained_variance_ratio_[1] * 100, 2), "%")

total_variance = sum(pca.explained_variance_ratio_) * 100
print("Total Variance Retained:", round(total_variance, 2), "%")

plt.figure(figsize=(9, 6))
for status, label in [(0, "Healthy"), (1, "Parkinson's Disease")]:
    subset = pca_data[pca_data["Status"] == status]
    plt.scatter(subset["PC1"], subset["PC2"], label=label, alpha=0.7)

plt.xlabel("Principal Component 1 (PC1)")
plt.ylabel("Principal Component 2 (PC2)")
plt.title("PCA Visualization of Parkinson's Disease Dataset")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

loadings = pd.DataFrame(pca.components_.T, index=X.columns, columns=["PC1", "PC2"])
print("\nFeature Contributions to Principal Components:")
print(loadings.round(3))
```

---

## Output reminder

The printed metrics and plots are generated when you run each program. They are not hard-coded in this README. I tested all 11 Python code blocks using the uploaded datasets; each block ran without a code error. Experiment 8 uses the battery dataset substitution described above, so its numerical output is expected to be different from the `temps.csv` output in the PDF. Experiment 2 and Experiment 4 share the same uploaded agriculture CSV, but use it for different tasks.
