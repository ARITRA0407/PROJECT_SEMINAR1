import os
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# -------------------------------
# Path setup
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(BASE_DIR, '..', 'csv')
COLLEGE_CSV_PATH = os.path.join(CSV_DIR, 'college.csv')

# Load dataset
df = pd.read_csv(COLLEGE_CSV_PATH)

# -------------------------------
# One-hot encode multiple categorical columns
# -------------------------------
cols_to_onehot = [c for c in ['Institute', 'District', 'Location', 'Website'] if c in df.columns]
if not cols_to_onehot:
    raise ValueError("No suitable columns found for Apriori one-hot encoding.")
df_onehot = pd.get_dummies(df[cols_to_onehot].astype(str))

# -------------------------------
# Split train/test
# -------------------------------
train_df, test_df = train_test_split(df_onehot, test_size=0.2, random_state=42)

# -------------------------------
# Run Apriori and generate rules
# -------------------------------
frequent_itemsets = apriori(train_df, min_support=0.001, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.5)

if rules.empty:
    print("No rules generated. Try lowering min_support or using more categorical columns.")
else:
    # -------------------------------
    # Association-rule metrics
    # -------------------------------
    num_itemsets = len(frequent_itemsets)
    avg_support = frequent_itemsets['support'].mean()
    max_support = frequent_itemsets['support'].max()
    min_support = frequent_itemsets['support'].min()

    num_rules = len(rules)
    avg_confidence = rules['confidence'].mean()
    max_confidence = rules['confidence'].max()
    min_confidence = rules['confidence'].min()
    avg_lift = rules['lift'].mean()
    max_lift = rules['lift'].max()
    min_lift = rules['lift'].min()

    # Coverage metrics
    antecedent_coverage = sum([train_df[list(r['antecedents'])].all(axis=1).sum() for _, r in rules.iterrows()]) / len(train_df)
    consequent_coverage = sum([train_df[list(r['consequents'])].all(axis=1).sum() for _, r in rules.iterrows()]) / len(train_df)

    # -------------------------------
    # Optional numeric comparison: assign "predicted value" using rule matches
    # -------------------------------
    # Here we use a simple scoring: number of matched rules per row
    test_scores = []
    for idx, row in test_df.iterrows():
        score = 0
        for _, rule in rules.iterrows():
            if all(row[a]==1 for a in rule['antecedents']):
                score += 1
        test_scores.append(score)

    # Since we don't have numeric target, we can still compute variance-like metrics
    test_scores = np.array(test_scores)
    mean_score = np.mean(test_scores)
    std_score = np.std(test_scores)
    mae_score = mean_absolute_error(np.zeros_like(test_scores), test_scores)
    mse_score = mean_squared_error(np.zeros_like(test_scores), test_scores)

    # -------------------------------
    # Save results
    # -------------------------------
    OUTPUT_FILE = os.path.join(BASE_DIR, 'association_rules_evaluation.txt')
    with open(OUTPUT_FILE, 'w') as f:
        f.write(f"Number of frequent itemsets: {num_itemsets}\n")
        f.write(f"Average support: {avg_support:.4f}\n")
        f.write(f"Max support: {max_support:.4f}\n")
        f.write(f"Min support: {min_support:.4f}\n\n")

        f.write(f"Number of rules generated: {num_rules}\n")
        f.write(f"Average confidence: {avg_confidence:.4f}\n")
        f.write(f"Max confidence: {max_confidence:.4f}\n")
        f.write(f"Min confidence: {min_confidence:.4f}\n")
        f.write(f"Average lift: {avg_lift:.4f}\n")
        f.write(f"Max lift: {max_lift:.4f}\n")
        f.write(f"Min lift: {min_lift:.4f}\n\n")

        f.write(f"Antecedent coverage: {antecedent_coverage:.4f}\n")
        f.write(f"Consequent coverage: {consequent_coverage:.4f}\n\n")

        f.write(f"Mean rule match score (numeric): {mean_score:.4f}\n")
        f.write(f"Std of rule match score: {std_score:.4f}\n")
        f.write(f"MAE of rule match score: {mae_score:.4f}\n")
        f.write(f"MSE of rule match score: {mse_score:.4f}\n")

    print(f"Evaluation completed. Results saved in {OUTPUT_FILE}")
