import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score


# Read the data file.
# The student-mat.csv file needs to be in the same folder as this program.
folder = Path(__file__).resolve().parent
data = pd.read_csv(folder / "student-mat.csv", sep=";")

print("Number of students:", len(data))
print("Missing values:", data.isnull().sum().sum())
print("\nFinal grade information:")
print(data["G3"].describe())


# This makes a folder for the charts if it does not already exist.
chart_folder = folder / "charts"
if not chart_folder.exists():
    chart_folder.mkdir()


# Grade distribution chart
plt.hist(data["G3"], bins=21, color="skyblue", edgecolor="black")
plt.axvline(10, color="red", linestyle="--")
plt.title("Final Grade Distribution")
plt.xlabel("Final Grade")
plt.ylabel("Number of Students")
plt.savefig(chart_folder / "grade_distribution.png")
plt.close()


# Study time compared with final grade
plt.scatter(data["studytime"], data["G3"], color="blue", alpha=0.5)
plt.title("Study Time vs Final Grade")
plt.xlabel("Study Time (1 to 4)")
plt.ylabel("Final Grade")
plt.savefig(chart_folder / "studytime_vs_grade.png")
plt.close()

study_time_correlation = data["studytime"].corr(data["G3"])
print("\nStudy time correlation with final grade:", round(study_time_correlation, 3))


# Absences compared with final grade
plt.scatter(data["absences"], data["G3"], color="orange", alpha=0.5)
plt.title("Absences vs Final Grade")
plt.xlabel("Number of Absences")
plt.ylabel("Final Grade")
plt.savefig(chart_folder / "absences_vs_grade.png")
plt.close()

absence_correlation = data["absences"].corr(data["G3"])
print("Absences correlation with final grade:", round(absence_correlation, 3))


# Parent education and grades
# Medu is mother's education. Fedu is father's education.
data["parent_education"] = (data["Medu"] + data["Fedu"]) / 2
parent_grades = data.groupby("parent_education")["G3"].mean()

plt.bar(parent_grades.index, parent_grades.values, color="green")
plt.title("Parent Education vs Final Grade")
plt.xlabel("Average Parent Education")
plt.ylabel("Average Final Grade")
plt.savefig(chart_folder / "parent_education_vs_grade.png")
plt.close()

parent_correlation = data["parent_education"].corr(data["G3"])
print("Parent education correlation with final grade:", round(parent_correlation, 3))


# Internet access and grades
plt.boxplot([
    data[data["internet"] == "no"]["G3"],
    data[data["internet"] == "yes"]["G3"]
], tick_labels=["No internet", "Internet"])
plt.title("Internet Access vs Final Grade")
plt.ylabel("Final Grade")
plt.savefig(chart_folder / "internet_vs_grade.png")
plt.close()

internet_yes_average = data[data["internet"] == "yes"]["G3"].mean()
internet_no_average = data[data["internet"] == "no"]["G3"].mean()
print("\nAverage grade with internet:", round(internet_yes_average, 2))
print("Average grade without internet:", round(internet_no_average, 2))


# Correlation heatmap
# Only use number columns because text columns cannot be used in a correlation.
number_data = data.select_dtypes(include="number")
plt.figure(figsize=(12, 9))
sns.heatmap(number_data.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig(chart_folder / "correlation_heatmap.png")
plt.close()

print("\nCorrelations with final grade:")
print(number_data.corr()["G3"].sort_values())


# MACHINE LEARNING SECTION

# Change yes/no internet answers into 1/0 so the models can use them.
data["internet_number"] = data["internet"].map({"yes": 1, "no": 0})

# These are the 5 features requested in the project.
X = data[["studytime", "absences", "internet_number", "failures", "age"]]
y = data["G3"]

# 25% of the data is saved for testing the model.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)


# Linear Regression: predicting the final grade
linear_regression = LinearRegression()
linear_regression.fit(X_train, y_train)

predicted_grades = linear_regression.predict(X_test)
mae = mean_absolute_error(y_test, predicted_grades)

print("\nLinear Regression")
print("Mean absolute error:", round(mae, 2))


# Pass or fail: 1 means pass and 0 means fail.
data["pass_fail"] = 0
data.loc[data["G3"] >= 10, "pass_fail"] = 1

X = data[["studytime", "absences", "internet_number", "failures", "age"]]
y = data["pass_fail"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)


# Logistic Regression: pass/fail prediction
logistic_regression = LogisticRegression(max_iter=1000)
logistic_regression.fit(X_train, y_train)

logistic_prediction = logistic_regression.predict(X_test)

print("\nLogistic Regression")
print("Accuracy:", round(accuracy_score(y_test, logistic_prediction), 3))
print("Precision:", round(precision_score(y_test, logistic_prediction), 3))
print("Recall:", round(recall_score(y_test, logistic_prediction), 3))


# Decision Tree: pass/fail prediction
tree = DecisionTreeClassifier(random_state=42)
tree.fit(X_train, y_train)

tree_prediction = tree.predict(X_test)

print("\nDecision Tree")
print("Accuracy:", round(accuracy_score(y_test, tree_prediction), 3))
print("Precision:", round(precision_score(y_test, tree_prediction), 3))
print("Recall:", round(recall_score(y_test, tree_prediction), 3))


# Feature importance chart
# This uses correlation to show which requested feature is most related to G3.
features_for_chart = ["studytime", "absences", "internet_number", "failures", "age"]
feature_correlation = data[features_for_chart + ["G3"]].corr()["G3"].drop("G3")
feature_correlation = feature_correlation.sort_values()

plt.barh(feature_correlation.index, feature_correlation.values, color="purple")
plt.axvline(0, color="black")
plt.title("Feature Importance")
plt.xlabel("Correlation with Final Grade")
plt.savefig(chart_folder / "feature_importance.png")
plt.close()

print("\nFeature importance:")
print(feature_correlation)
print("\nThe strongest factor is:", feature_correlation.abs().idxmax())
print("\nThe charts are saved in the charts folder.")
