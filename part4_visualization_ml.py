# ============================================================
# Part 4 — Student Performance Analysis & Prediction
# Analyse a student dataset, create visualizations, and build
# a machine learning model to predict pass/fail.
# ============================================================

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend so plots save without display issues
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import numpy as np

# ---------------------- TASK 1 ----------------------
# Data Exploration with Pandas (5 marks)
# Load the dataset and explore it.
# ----------------------------------------------------

print("=" * 50)
print("TASK 1 — Data Exploration with Pandas")
print("=" * 50)

# load the CSV file
df = pd.read_csv("students.csv")

# 1. print the first 5 rows
print("\n1. First 5 rows:")
print(df.head())

# 2. shape and data types
print(f"\n2. Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print("\nData types:")
print(df.dtypes)

# 3. summary statistics for numeric columns
print("\n3. Summary statistics:")
print(df.describe())

# 4. count of students who passed and failed
print("\n4. Pass/Fail counts:")
print(df["passed"].value_counts().rename({1: "Pass", 0: "Fail"}))

# 5. average score per subject, separately for pass and fail
subject_cols = ["math", "science", "english", "history", "pe"]
print("\n5. Average score per subject for PASSING students:")
pass_avgs = df[df["passed"] == 1][subject_cols].mean()
print(pass_avgs.round(2))

print("\n   Average score per subject for FAILING students:")
fail_avgs = df[df["passed"] == 0][subject_cols].mean()
print(fail_avgs.round(2))

# 6. student with the highest overall average across all 5 subjects
df["avg_score"] = df[subject_cols].mean(axis=1)
top_student_idx = df["avg_score"].idxmax()
top_student = df.loc[top_student_idx]
print(f"\n6. Top student: {top_student['name']} (average: {top_student['avg_score']:.2f})")


# ---------------------- TASK 2 ----------------------
# Data Visualization with Matplotlib (8 marks)
# Create 5 different plots and save each as a .png file.
# ----------------------------------------------------

print("\n" + "=" * 50)
print("TASK 2 — Data Visualization with Matplotlib")
print("=" * 50)

# Plot 1: Bar Chart — Average score per subject
print("\nCreating Plot 1: Bar Chart (average per subject)...")
subject_averages = df[subject_cols].mean()

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(subject_averages.index, subject_averages.values, color=["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"])
ax.set_title("Average Score Per Subject", fontsize=14, fontweight="bold")
ax.set_xlabel("Subject")
ax.set_ylabel("Average Score")
# put the actual values on top of each bar
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 1, f"{height:.1f}", ha="center", fontsize=10)
plt.tight_layout()
plt.savefig("plot1_bar.png", dpi=150)
plt.close()
print("  Saved: plot1_bar.png")

# Plot 2: Histogram — Distribution of math scores
print("Creating Plot 2: Histogram (math scores)...")
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(df["math"], bins=5, color="#4C72B0", edgecolor="black", alpha=0.7)
# add a vertical dashed line at the mean
mean_math = df["math"].mean()
ax.axvline(mean_math, color="red", linestyle="--", linewidth=2, label=f"Mean: {mean_math:.1f}")
ax.set_title("Distribution of Math Scores", fontsize=14, fontweight="bold")
ax.set_xlabel("Math Score")
ax.set_ylabel("Frequency")
ax.legend()
plt.tight_layout()
plt.savefig("plot2_histogram.png", dpi=150)
plt.close()
print("  Saved: plot2_histogram.png")

# Plot 3: Scatter Plot — study_hours_per_day vs avg_score, coloured by passed
print("Creating Plot 3: Scatter Plot (study hours vs avg score)...")
fig, ax = plt.subplots(figsize=(10, 6))

# I'm plotting pass and fail separately so I can give each group its own color
pass_df = df[df["passed"] == 1]
fail_df = df[df["passed"] == 0]

ax.scatter(pass_df["study_hours_per_day"], pass_df["avg_score"], c="#55A868", label="Pass", s=80, edgecolors="black")
ax.scatter(fail_df["study_hours_per_day"], fail_df["avg_score"], c="#C44E52", label="Fail", s=80, edgecolors="black")

ax.set_title("Study Hours vs Average Score", fontsize=14, fontweight="bold")
ax.set_xlabel("Study Hours Per Day")
ax.set_ylabel("Average Score")
ax.legend()
plt.tight_layout()
plt.savefig("plot3_scatter.png", dpi=150)
plt.close()
print("  Saved: plot3_scatter.png")

# Plot 4: Box Plot — attendance_pct for Pass vs Fail
print("Creating Plot 4: Box Plot (attendance by pass/fail)...")
fig, ax = plt.subplots(figsize=(10, 6))

pass_attendance = df[df["passed"] == 1]["attendance_pct"].tolist()
fail_attendance = df[df["passed"] == 0]["attendance_pct"].tolist()

ax.boxplot([pass_attendance, fail_attendance], labels=["Pass", "Fail"],
           patch_artist=True,
           boxprops=dict(facecolor="#55A868", alpha=0.7),
           medianprops=dict(color="black", linewidth=2))
ax.set_title("Attendance Distribution: Pass vs Fail", fontsize=14, fontweight="bold")
ax.set_ylabel("Attendance %")
plt.tight_layout()
plt.savefig("plot4_boxplot.png", dpi=150)
plt.close()
print("  Saved: plot4_boxplot.png")

# Plot 5: Line Plot — math and science scores per student
print("Creating Plot 5: Line Plot (math & science per student)...")
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(df["name"], df["math"], marker="o", label="Math", linewidth=2, color="#4C72B0")
ax.plot(df["name"], df["science"], marker="s", linestyle="--", label="Science", linewidth=2, color="#C44E52")
ax.set_title("Math and Science Scores by Student", fontsize=14, fontweight="bold")
ax.set_xlabel("Student")
ax.set_ylabel("Score")
plt.xticks(rotation=45, ha="right")
ax.legend()
plt.tight_layout()
plt.savefig("plot5_line.png", dpi=150)
plt.close()
print("  Saved: plot5_line.png")


# ---------------------- TASK 3 ----------------------
# Data Visualization with Seaborn (4 marks)
# Create 2 Seaborn plots.
# ----------------------------------------------------

print("\n" + "=" * 50)
print("TASK 3 — Data Visualization with Seaborn")
print("=" * 50)

# Plot 6: Seaborn bar plot — average math & science by pass/fail
print("\nCreating Plot 6: Seaborn Bar Plot (math & science by pass/fail)...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

sns.barplot(data=df, x="passed", y="math", ax=ax1, palette=["#C44E52", "#55A868"])
ax1.set_title("Average Math Score by Pass/Fail", fontsize=13, fontweight="bold")
ax1.set_xticklabels(["Fail", "Pass"])
ax1.set_ylabel("Math Score")

sns.barplot(data=df, x="passed", y="science", ax=ax2, palette=["#C44E52", "#55A868"])
ax2.set_title("Average Science Score by Pass/Fail", fontsize=13, fontweight="bold")
ax2.set_xticklabels(["Fail", "Pass"])
ax2.set_ylabel("Science Score")

plt.tight_layout()
plt.savefig("plot6_seaborn_bar.png", dpi=150)
plt.close()
print("  Saved: plot6_seaborn_bar.png")

# Plot 7: Seaborn scatter with regression — attendance vs avg_score
print("Creating Plot 7: Seaborn Scatter + Regression (attendance vs avg score)...")
fig, ax = plt.subplots(figsize=(10, 6))

# plot regression for each group separately (Pass and Fail)
sns.regplot(data=df[df["passed"] == 1], x="attendance_pct", y="avg_score",
            label="Pass", color="#55A868", scatter_kws={"s": 80, "edgecolors": "black"}, ax=ax)
sns.regplot(data=df[df["passed"] == 0], x="attendance_pct", y="avg_score",
            label="Fail", color="#C44E52", scatter_kws={"s": 80, "edgecolors": "black"}, ax=ax)

ax.set_title("Attendance vs Average Score (with Regression)", fontsize=14, fontweight="bold")
ax.set_xlabel("Attendance %")
ax.set_ylabel("Average Score")
ax.legend()
plt.tight_layout()
plt.savefig("plot7_seaborn_scatter.png", dpi=150)
plt.close()
print("  Saved: plot7_seaborn_scatter.png")

# Comparison comment (required by the assignment)
# Seaborn is definitely more convenient for statistical plots — the barplot
# automatically computes means and adds confidence intervals, and regplot
# adds a regression line with one call. With Matplotlib, I had to manually
# compute averages, separate data by groups, and place labels myself.
# Seaborn's API is higher-level, so it needs less code for the same result.
# However, Matplotlib gives you more granular control when you need custom layouts.

print("\n# Note on Seaborn vs Matplotlib:")
print("# Seaborn is simpler for statistical plots — barplot auto-computes means")
print("# and regplot adds regression lines in one call. Matplotlib gives more")
print("# control but requires more manual work for things like grouping by category.")


# ---------------------- TASK 4 ----------------------
# Machine Learning with scikit-learn (8 marks + 2 bonus)
# Build a classifier to predict pass/fail.
# ----------------------------------------------------

print("\n" + "=" * 50)
print("TASK 4 — Machine Learning with scikit-learn")
print("=" * 50)

# Step 1 — Prepare Data
# features are the numeric columns (excluding 'name' and 'passed')
feature_cols = ["math", "science", "english", "history", "pe", "attendance_pct", "study_hours_per_day"]
X = df[feature_cols]
y = df["passed"]

# keep the original df intact — only drop 'name' from X, not from df
# split into 80% train and 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\n  Training set: {len(X_train)} samples")
print(f"  Test set:     {len(X_test)} samples")

# scale features — fit on training data only, then transform both
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 2 — Train Model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# training accuracy
train_accuracy = model.score(X_train_scaled, y_train)
print(f"\n  Training accuracy: {train_accuracy:.2%}")

# Step 3 — Evaluate
# test predictions
y_pred = model.predict(X_test_scaled)
test_accuracy = model.score(X_test_scaled, y_test)
print(f"  Test accuracy:     {test_accuracy:.2%}")

# print per-student predictions
print("\n  Per-student predictions (test set):")
for i in range(len(X_test)):
    # get the original row index to look up the name
    original_idx = X_test.index[i]
    student_name = df.loc[original_idx, "name"]
    actual = "Pass" if y_test.iloc[i] == 1 else "Fail"
    predicted = "Pass" if y_pred[i] == 1 else "Fail"
    match = "✅" if actual == predicted else "❌"
    print(f"    {student_name:<10} | Actual: {actual:<4} | Predicted: {predicted:<4} | {match}")

# Step 4 — Feature Importance
print("\n  Feature coefficients (sorted by absolute value):")
coefficients = model.coef_[0]  # one value per feature
feature_importance = list(zip(feature_cols, coefficients))
# sort by absolute value, largest first
feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)

for name, coef in feature_importance:
    direction = "→ Pass" if coef > 0 else "→ Fail"
    print(f"    {name:<25} {coef:>8.4f}  ({direction})")

# create horizontal bar chart for feature coefficients
print("\nCreating feature importance chart...")
fig, ax = plt.subplots(figsize=(10, 6))
features = [fi[0] for fi in feature_importance]
coefs = [fi[1] for fi in feature_importance]
colors = ["#55A868" if c > 0 else "#C44E52" for c in coefs]

ax.barh(features, coefs, color=colors, edgecolor="black")
ax.set_title("Feature Coefficients (Logistic Regression)", fontsize=14, fontweight="bold")
ax.set_xlabel("Coefficient Value")
ax.axvline(0, color="black", linewidth=0.8)
plt.tight_layout()
plt.savefig("plot8_feature_importance.png", dpi=150)
plt.close()
print("  Saved: plot8_feature_importance.png")

# Step 5 — Predict for a New Student (Bonus — 2 marks)
print("\nStep 5 (Bonus) — Predict for a new student:")
new_student = [[75, 70, 60, 65, 80, 82, 3.2]]  # order must match feature columns
new_student_scaled = scaler.transform(new_student)
prediction = model.predict(new_student_scaled)
probability = model.predict_proba(new_student_scaled)

result = "Pass" if prediction[0] == 1 else "Fail"
pass_prob = probability[0][1]
fail_prob = probability[0][0]

print(f"  New student data: math=75, science=70, english=60, history=65, pe=80, attendance=82%, study=3.2h")
print(f"  Prediction: {result}")
print(f"  Probability — Pass: {pass_prob:.2%}, Fail: {fail_prob:.2%}")

print("\n" + "=" * 50)
print("All tasks completed!")
print("=" * 50)
