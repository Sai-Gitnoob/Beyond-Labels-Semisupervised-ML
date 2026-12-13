import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
# Importing the libraries

df_labeled = pd.read_csv('/data/small_labeled_flowers.csv')
df_unlabeled = pd.read_csv('/data/larger_unlabeled_flowers.csv')
# Importing the data

print(f"Loaded labeled data shape: {df_labeled.shape}")
print(f"Loaded unlabeled data shape: {df_unlabeled.shape}")
print("\nLabeled data sample:")
print(df_labeled.head(3))
# Display of the data and the data metrics

X_labeled = df_labeled.drop(columns=['species'])
y_labeled = df_labeled['species']

X_train, X_test, y_train, y_test = train_test_split(
    X_labeled, y_labeled, test_size=0.3, random_state=42, stratify=y_labeled
)
# Splitting the data into parts for training and testing

print(f"Training split size: {X_train.shape[0]}")
print(f"Test split size: {X_test.shape[0]}")

initial_model = RandomForestClassifier(random_state=42)
initial_model.fit(X_train, y_train)
# Using simple random forest for testing

initial_pred = initial_model.predict(X_test)
initial_acc = accuracy_score(y_test, initial_pred)
print(f"Initial Model Accuracy on Test Set: {initial_acc:.4f}")
# We are done with the predictions of the smaller labeled data
# This is the very simple approach using the labeled data
# But what about the largely available unlabeled data

X_unlabeled = df_unlabeled.copy()

probs = initial_model.predict_proba(X_unlabeled) #initial model is 'Random Forest Classifier'

max_probs = np.max(probs, axis=1)
pseudo_preds = initial_model.predict(X_unlabeled)
# What this does is maps the pseudo prediction of the unlabeled data (with max probablities)
# These probabilities are calculated using the predictions of the Random Forest's individual decision trees, aggregated across the forest.

threshold = 0.85
# THis is the amount of confidence a model should have in order to accept the class as final 
high_conf_indices = max_probs >= threshold

X_pseudo = X_unlabeled[high_conf_indices]
y_pseudo = pseudo_preds[high_conf_indices]
# Choose only the high confidence indices 

print(f"Total unlabeled samples: {X_unlabeled.shape[0]}")
print(f"Selected pseudo-labeled samples (confidence >= {threshold}): {X_pseudo.shape[0]}")

pseudo_df = X_pseudo.copy()
pseudo_df['species'] = y_pseudo
pseudo_df.to_csv("pseudo_labels.csv", index=False)
print("Saved pseudo_labels.csv successfully.")
# Making pseudo labels using the model

X_combined = pd.concat([X_train, X_pseudo], axis=0)
y_combined = pd.concat([y_train, pd.Series(y_pseudo)])
# Making a larger training dataset using the combined values of the pseudo and the labeled data that we had 

final_model = RandomForestClassifier(random_state=42)
final_model.fit(X_combined, y_combined)
# making a new model for predictions

final_pred = final_model.predict(X_test)
final_acc = accuracy_score(y_test, final_pred)


print(f"Initial Model Accuracy: {initial_acc:.4f}")
print(f"Final Model Accuracy (Expanded Data): {final_acc:.4f}")
print(f"Performance Improvement: {(final_acc - initial_acc)*100:.2f}%")
# finding the difference and the improvement in the predictions 

import matplotlib.pyplot as plt
import numpy as np

models = ['Initial Model\n(Small Labeled Data)', 'Final Model\n(Expanded Combined Data)']
accuracies = [initial_acc * 100, final_acc * 100]
# Defining the values

plt.figure(figsize=(8, 6))
bars = plt.bar(models, accuracies, color=['blue', 'Green'], width=0.5)
# Using bar chart with models on the x and accuracies on the y axis
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 1,
             f'{height:.2f}%',
             ha='center', va='bottom', fontsize=12, fontweight='bold')

    # Just centering the text that we write on the bar 

plt.ylim(0, 115)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.title('Performance Comparison: Initial vs. Final Semi-Supervised Model', fontsize=14, pad=15)
plt.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig('accuracy_comparison.png', dpi=300)
plt.show()

print("Saved accuracy_comparison.png successfully.")