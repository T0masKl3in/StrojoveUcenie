import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

class AdvancedBagging:
    def __init__(self, base_model, n_estimators=50):
        self.base_model = base_model
        self.n_estimators = n_estimators
        self.models = []
        self.oob_indices = []

    def bootstrap_sample(self, X, y):
        n = len(X)
        indices = np.random.choice(n, n, replace=True)
        oob = list(set(range(n)) - set(indices))
        return X[indices], y[indices], oob

    def fit(self, X, y):
        self.models = []
        self.oob_indices = []

        for _ in range(self.n_estimators):
            X_sample, y_sample, oob = self.bootstrap_sample(X, y)

            model = self.base_model(max_depth=None)
            model.fit(X_sample, y_sample)

            self.models.append(model)
            self.oob_indices.append(oob)

    def predict(self, X):
        preds = np.array([model.predict(X) for model in self.models])

        final = []
        for i in range(len(X)):
            values, counts = np.unique(preds[:, i], return_counts=True)
            final.append(values[np.argmax(counts)])
        return np.array(final)

    def oob_score(self, X, y):
        n = len(X)
        votes = [[] for _ in range(n)]

        for model, oob in zip(self.models, self.oob_indices):
            if len(oob) == 0:
                continue

            preds = model.predict(X[oob])
            for idx, pred in zip(oob, preds):
                votes[idx].append(pred)

        final_preds = []
        valid_idx = []

        for i in range(n):
            if len(votes[i]) > 0:
                values, counts = np.unique(votes[i], return_counts=True)
                final_preds.append(values[np.argmax(counts)])
                valid_idx.append(i)

        return accuracy_score(y[valid_idx], np.array(final_preds))

def load_data(drop_seed=True):
    df = pd.read_csv("cbb.csv")

    df['TARGET'] = df['POSTSEASON'].notna().astype(int)

    drop_cols = ['TEAM', 'POSTSEASON']
    if drop_seed:
        drop_cols.append('SEED')

    df = df.drop(drop_cols, axis=1)

    df = pd.get_dummies(df, columns=['CONF'])

    X = df.drop('TARGET', axis=1).values
    y = df['TARGET'].values

    return train_test_split(X, y, test_size=0.2, random_state=42)

def evaluate(y_true, y_pred, name="Model"):
    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall:", recall_score(y_true, y_pred))
    print("F1:", f1_score(y_true, y_pred))


def run():
    print("\n=== DATA LEAKAGE EXPERIMENT ===")

    for drop_seed in [False, True]:
        label = "WITHOUT LEAKAGE" if drop_seed else "WITH LEAKAGE"
        print(f"\n--- {label} ---")

        X_train, X_test, y_train, y_test = load_data(drop_seed)

        # Single tree
        tree = DecisionTreeClassifier()
        tree.fit(X_train, y_train)
        pred_tree = tree.predict(X_test)

        # Bagging
        bag = AdvancedBagging(DecisionTreeClassifier, n_estimators=50)
        bag.fit(X_train, y_train)
        pred_bag = bag.predict(X_test)

        evaluate(y_test, pred_tree, "Decision Tree")
        evaluate(y_test, pred_bag, "Bagging")

        print("OOB Score:", bag.oob_score(X_train, y_train))

        compare_models_plot(res_tree := accuracy_score(y_test, pred_tree),
                            res_bag := accuracy_score(y_test, pred_bag))
        plot_conf_matrix(y_test, pred_tree, "Decision Tree Confusion Matrix")
        plot_conf_matrix(y_test, pred_bag, "Bagging Confusion Matrix")
        metrics_plot(y_test, pred_tree, pred_bag)
        oob_vs_test_plot(bag.oob_score(X_train, y_train),
                         accuracy_score(y_test, pred_bag))

def stability_test():
    print("\n=== STABILITY TEST ===")

    X_train, X_test, y_train, y_test = load_data(drop_seed=True)

    runs = 10
    tree_scores = []
    bag_scores = []

    for _ in range(runs):
        tree = DecisionTreeClassifier()
        tree.fit(X_train, y_train)
        tree_scores.append(accuracy_score(y_test, tree.predict(X_test)))

        bag = AdvancedBagging(DecisionTreeClassifier, n_estimators=50)
        bag.fit(X_train, y_train)
        bag_scores.append(accuracy_score(y_test, bag.predict(X_test)))

    print("Tree variance:", np.var(tree_scores))
    print("Bagging variance:", np.var(bag_scores))

def estimator_analysis():
    print("\n=== ESTIMATOR ANALYSIS ===")

    X_train, X_test, y_train, y_test = load_data(drop_seed=True)

    est = [1, 5, 10, 20, 50, 100]
    scores = []

    for n in est:
        bag = AdvancedBagging(DecisionTreeClassifier, n_estimators=n)
        bag.fit(X_train, y_train)
        pred = bag.predict(X_test)

        scores.append(accuracy_score(y_test, pred))
        print(f"{n} estimators -> {scores[-1]}")

    plt.figure()
    plt.plot(est, scores, marker='o')
    plt.xlabel("Number of estimators")
    plt.ylabel("Accuracy")
    plt.title("Bagging scaling behavior")
    plt.grid()
    plt.show()

def compare_models_plot(tree_acc, bag_acc):
    models = ["Decision Tree", "Bagging"]
    scores = [tree_acc, bag_acc]

    plt.figure()
    plt.bar(models, scores)
    plt.title("Model Comparison")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.grid(axis='y')
    plt.show()

def plot_conf_matrix(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm)

    disp.plot()
    plt.title(title)
    plt.show()

def metrics_plot(y_true, pred_tree, pred_bag):
    metrics_tree = [
        precision_score(y_true, pred_tree),
        recall_score(y_true, pred_tree),
        f1_score(y_true, pred_tree)
    ]

    metrics_bag = [
        precision_score(y_true, pred_bag),
        recall_score(y_true, pred_bag),
        f1_score(y_true, pred_bag)
    ]

    labels = ["Precision", "Recall", "F1"]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure()
    plt.bar(x - width/2, metrics_tree, width, label='Tree')
    plt.bar(x + width/2, metrics_bag, width, label='Bagging')

    plt.xticks(x, labels)
    plt.title("Metrics Comparison")
    plt.legend()
    plt.grid(axis='y')
    plt.show()

def oob_vs_test_plot(oob_score, test_score):
    labels = ["OOB Score", "Test Accuracy"]
    values = [oob_score, test_score]

    plt.figure()
    plt.bar(labels, values)
    plt.title("OOB vs Test Accuracy")
    plt.ylim(0, 1)
    plt.grid(axis='y')
    plt.show()

if __name__ == "__main__":
    run()
    stability_test()
    estimator_analysis()
