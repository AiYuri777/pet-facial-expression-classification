import os
import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt

from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, BaggingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, f1_score, recall_score


seed = 314

# 1.Loading & Reading data
base_path = r"C:\Users\Ruby\Desktop\314 Project" # Base dataset path 
train_dir = os.path.join(base_path, "train")
test_dir = os.path.join(base_path, "test")

# Emotion categories
categories = {"Happy": 0, "Angry": 1, "Sad": 2}
train_data = []
test_data = []

# Training images
for label in categories:
    folder = os.path.join(train_dir, label)
    for file in os.listdir(folder):
        if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
            path = os.path.join(folder, file)
            train_data.append([path, categories[label]])
train_df = pd.DataFrame(train_data, columns=["filepath", "label"])
print("Train size:", len(train_df))
print(train_df.head())

# Test images
for file in os.listdir(test_dir):
    if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        path = os.path.join(test_dir, file)
        test_data.append(path)
test_df = pd.DataFrame(test_data, columns=["filepath"])
print("Test size:", len(test_df))
print(test_df.head())

# 2. Feature extraction
extractor = EfficientNetV2B0(weights='imagenet', include_top=False, input_shape=(224, 224, 3), pooling='avg')

def get_features(img_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    x = np.expand_dims(img, axis=0)
    x = preprocess_input(x)
    feat = extractor.predict(x, verbose=0)
    return feat.flatten()

def load_dataset(data_path, is_train=True):
    X, y, names = [], [], []
    if is_train:
        for label_name, label_idx in categories.items():
            folder = os.path.join(data_path, label_name)
            for img_name in os.listdir(folder):
                if img_name.startswith('.'): continue
                X.append(get_features(os.path.join(folder, img_name)))
                y.append(label_idx)
        return np.array(X), np.array(y)

    else:
        files = sorted([f for f in os.listdir(data_path) if not f.startswith('.')])
        for img_name in files:
            X.append(get_features(os.path.join(data_path, img_name)))
            names.append(img_name)
        return np.array(X), names

X_train_raw, y_train = load_dataset(train_dir, is_train=True)
X_test_raw, test_filenames = load_dataset(test_dir, is_train=False)
print("Training feature shape:", X_train_raw.shape)
print("Test feature shape:", X_test_raw.shape)

# 3. Scaling & PCA
scaler_vis = StandardScaler()
X_train_scaled_vis = scaler_vis.fit_transform(X_train_raw)

print("Original feature dimension:", X_train_raw.shape[1])

# PCA for visualization only
pca_vis = PCA(n_components=2, random_state=seed)
X_vis = pca_vis.fit_transform(X_train_scaled_vis)
plt.figure(figsize=(7,5))
colors = {0: "gold", 1: "indianred", 2: "skyblue"}
for class_idx, class_name in enumerate(categories):
    plt.scatter(
        X_vis[y_train == class_idx, 0],
        X_vis[y_train == class_idx, 1],
        label=class_name,
        color=colors[class_idx],
        s=60,
        alpha=0.8
    )

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA Visualization of CNN Features")
plt.legend()
plt.show()

# 4. Fitting Models
models = {
    "Logistic_L2": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=seed)),
        ("model", LogisticRegression(penalty="l2", solver="lbfgs", max_iter=3000, random_state=seed))
    ]),
    "Logistic_L1": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=seed)),
        ("model", LogisticRegression(penalty="l1", solver="saga", max_iter=3000, random_state=seed))
    ]),
    "LDA": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=seed)),
        ("model", LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto"))
    ]),
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=seed)),
        ("model", SVC(kernel="rbf", C=3, gamma="scale"))
    ]),
    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=seed)),
        ("model", KNeighborsClassifier(n_neighbors=7))
    ]),
    "DecisionTree": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=seed)),
        ("model", DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=seed))
    ]),
    "Bagging": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=seed)),
        ("model", BaggingClassifier(estimator=DecisionTreeClassifier(random_state=seed),
                                    n_estimators=100, random_state=seed))
    ]),
    "RandomForest": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=seed)),
        ("model", RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=seed))
    ]),
    "Boosting": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=seed)),
        ("model", GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, random_state=seed))
    ]),
    "NeuralNetwork": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=seed)),
        ("model", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=seed))
    ])
}

# 5. CV
results = []
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
for name, model in models.items():
    print("Running", name)
    scores = cross_validate(model, X_train_raw, y_train, cv=cv, scoring=["accuracy", "f1_macro"], n_jobs=-1)
    results.append({"Model": name,
        "Accuracy Mean": scores["test_accuracy"].mean(),
        "Accuracy SD": scores["test_accuracy"].std(),
        "F1 Mean": scores["test_f1_macro"].mean(),
        "F1 SD": scores["test_f1_macro"].std()
    })

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="F1 Mean", ascending=False).reset_index(drop=True)
print(results_df)

# Visualization
plt.figure(figsize=(8, 5))
plt.bar(results_df["Model"], results_df["Accuracy Mean"])
plt.xticks(rotation=45, ha="right")
plt.ylabel("Mean 5-Fold CV Accuracy")
plt.title("Model Comparison")
plt.tight_layout()
plt.show()


# 6. Tuned SVM, Tuned NN and sad boosting
svm_model = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.95, random_state=seed)),
    ("model", SVC(class_weight="balanced", probability=True))
])

param_grid = {
    "model__C": [0.1, 1, 10, 100],
    "model__gamma": ["scale", "auto"],
    "model__kernel": ["rbf"]
}

grid_svm = GridSearchCV(
    estimator=svm_model,
    param_grid=param_grid,
    cv=5,
    scoring="f1_macro"
)

grid_svm.fit(X_train_raw, y_train)

print("\nBest SVM parameters:", grid_svm.best_params_)
print("Best SVM CV F1:", grid_svm.best_score_)

nn_model = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.95, random_state=seed)),
    ("model", MLPClassifier(max_iter=500, random_state=seed))
])

param_grid_nn = {
    "model__hidden_layer_sizes": [(64,), (128,), (128, 64)],
    "model__alpha": [0.0001, 0.001],
    "model__learning_rate_init": [0.001, 0.01]
}

grid_nn = GridSearchCV(
    nn_model,
    param_grid_nn,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1
)

grid_nn.fit(X_train_raw, y_train)

print("Best NN params:", grid_nn.best_params_)
print("Best NN F1:", grid_nn.best_score_)

print("SVM PCA components:", grid_svm.best_estimator_.named_steps["pca"].n_components_)
print("NN PCA components:", grid_nn.best_estimator_.named_steps["pca"].n_components_)
# CV check for sad boosting
cv_proba = cross_val_predict(
    grid_svm.best_estimator_,
    X_train_raw,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)
sad_idx = categories["Sad"]

for factor in [1.0, 1.1, 1.2, 1.3, 1.4]:
    adjusted_proba = cv_proba.copy()
    adjusted_proba[:, sad_idx] = adjusted_proba[:, sad_idx] * factor
    y_pred_adj = np.argmax(adjusted_proba, axis=1)

    macro_f1 = f1_score(y_train, y_pred_adj, average="macro")
    sad_recall = recall_score(y_train, y_pred_adj, labels=[sad_idx], average=None)[0]

    print(f"Sad factor = {factor}")
    print("Macro F1:", round(macro_f1, 4))
    print("Sad recall:", round(sad_recall, 4))
    print()

# CI
def bootstrap_accuracy(y_true, y_pred, n_boot=1000):
    n = len(y_true)
    accs = []

    for _ in range(n_boot):
        idx = np.random.choice(np.arange(n), size=n, replace=True)
        acc = accuracy_score(y_true[idx], y_pred[idx])
        accs.append(acc)

    return np.percentile(accs, [2.5, 97.5])

y_pred_cv = cross_val_predict(grid_svm.best_estimator_, X_train_raw, y_train, cv=cv)
ci = bootstrap_accuracy(y_train, y_pred_cv)
print("95% CI for accuracy:", ci)

# CV for sad boosted model
cv_proba = cross_val_predict(
    grid_svm.best_estimator_,
    X_train_raw,
    y_train,
    cv=cv,
    method="predict_proba"
)

sad_idx = categories["Sad"]
sad_factor = 1.1

# apply boosting
proba_boosted = cv_proba.copy()
proba_boosted[:, sad_idx] = proba_boosted[:, sad_idx] * sad_factor

y_pred_boosted = np.argmax(proba_boosted, axis=1)

def bootstrap_f1(y_true, y_pred, n_boot=1000):
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = np.random.choice(np.arange(n), size=n, replace=True)
        vals.append(f1_score(y_true[idx], y_pred[idx], average="macro"))
    return np.percentile(vals, [2.5, 97.5])

def bootstrap_sad_recall(y_true, y_pred, sad_idx, n_boot=1000):
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = np.random.choice(np.arange(n), size=n, replace=True)
        r = recall_score(y_true[idx], y_pred[idx], labels=[sad_idx], average=None)[0]
        vals.append(r)
    return np.percentile(vals, [2.5, 97.5])

ci_f1_boosted = bootstrap_f1(y_train, y_pred_boosted)
ci_sad_recall = bootstrap_sad_recall(y_train, y_pred_boosted, sad_idx)

print("Sad-boosted 95% CI (macro F1):", ci_f1_boosted)
print("Sad-boosted 95% CI (Sad recall):", ci_sad_recall)

# Confusion matrix
# Tuned SVM
y_pred_svm = cross_val_predict(grid_svm.best_estimator_, X_train_raw, y_train, cv=cv)
cm_svm = confusion_matrix(y_train, y_pred_svm)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_svm, display_labels=list(categories.keys()))
disp.plot(cmap="Purples")
plt.title("Confusion Matrix: Tuned SVM")
plt.show()

# Tuned NNS
y_pred_nn = cross_val_predict(grid_nn.best_estimator_, X_train_raw, y_train, cv=cv)
cm_nn = confusion_matrix(y_train, y_pred_nn)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_nn, display_labels=list(categories.keys()))
disp.plot(cmap="Greens")
plt.title("Confusion Matrix: Tuned Neural Network")
plt.show()

# Sad-boosted
cm_boosted = confusion_matrix(y_train, y_pred_boosted)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_boosted, display_labels=list(categories.keys()))
disp.plot(cmap="Oranges")
plt.title("Confusion Matrix: Sad-Boosted SVM")
plt.show()

# 7. Final prediction on test set
best_model = grid_svm.best_estimator_
best_model.fit(X_train_raw, y_train)

label_map = {0: "Happy", 1: "Angry", 2: "Sad"}

# Normal tuned
test_pred = best_model.predict(X_test_raw)
pred_labels = [label_map[i] for i in test_pred]
pred_df = pd.DataFrame({
    "id": test_filenames,
    "label": pred_labels
})

pred_df.to_csv("test_predictions.csv", index=False)

# Sad boosted
test_proba = best_model.predict_proba(X_test_raw)
test_proba_boosted = test_proba.copy()
test_proba_boosted[:, sad_idx] = test_proba_boosted[:, sad_idx] * sad_factor

test_pred_boosted = np.argmax(test_proba_boosted, axis=1)
pred_labels_boosted = [label_map[i] for i in test_pred_boosted]
pred_df_boosted = pd.DataFrame({
    "id": test_filenames,
    "label": pred_labels_boosted
})
pred_df_boosted.to_csv("test_predictions_1.1.csv", index=False)