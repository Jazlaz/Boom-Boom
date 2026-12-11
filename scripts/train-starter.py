"""Fit the public starter models without exporting audio or per-clip features.

Run from the project root after extracting the private features:
  npx --no-install esbuild scripts/extract-starter-features.ts --bundle --platform=node --outfile=dataset/.extract-starter.cjs
  node dataset/.extract-starter.cjs
  python scripts/train-starter.py
"""

import json
from pathlib import Path
from runpy import run_path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def export_tree(tree, pap_column):
    nodes = []
    for node, left in enumerate(tree.children_left):
        if left < 0:
            values = tree.value[node][0]
            nodes.append(float(values[pap_column] / values.sum()))
        else:
            nodes.append([
                int(tree.feature[node]), float(tree.threshold[node]),
                int(left), int(tree.children_right[node]),
            ])
    return nodes


def score_export(forest, features):
    probabilities = []
    for tree in forest:
        node = tree[0]
        while isinstance(node, list):
            feature, threshold, left, right = node
            node = tree[left if features[feature] <= threshold else right]
        probabilities.append(node)
    return sum(probabilities) / len(probabilities)


def aggregate_prototypes(features, labels):
    """Pool at least eight same-label examples into each public prototype."""
    minimum_size = 8
    centers = []
    center_labels = []
    for label in ("kick", "snare"):
        samples = features[labels == label]
        if len(samples) < minimum_size:
            raise ValueError(f"Too few examples to derive {label} prototypes.")
        count = min(16, len(samples) // minimum_size)
        assignments = KMeans(n_clusters=count, n_init=10, random_state=42).fit_predict(samples)
        groups = [samples[assignments == group] for group in np.unique(assignments)]
        while min(map(len, groups)) < minimum_size:
            smallest = min(range(len(groups)), key=lambda index: len(groups[index]))
            part = groups.pop(smallest)
            center = part.mean(axis=0)
            closest = min(range(len(groups)), key=lambda index: np.sum((groups[index].mean(axis=0) - center) ** 2))
            groups[closest] = np.concatenate((groups[closest], part))
        for group in groups:
            centers.append(group.mean(axis=0))
            center_labels.append(label)
    centers = np.asarray(centers)
    if np.any(np.all(centers[:, None, :] == features[None, :, :], axis=2)):
        raise ValueError("A prototype duplicates an individual training example.")
    return centers, np.asarray(center_labels)


def save_model(root, name, feature_count, fields):
    public = {"version": 1, "featureCount": feature_count, **fields}
    path = root / f"src/starter-{name}.json"
    path.write_text(json.dumps(public, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {path.relative_to(root)} ({path.stat().st_size:,} bytes).")


def report(name, predicted, labels):
    correct = np.asarray(predicted) == labels
    boom = labels == "kick"
    print(f"{name}: {correct.sum()}/{len(labels)} correct, "
          f"Boom {correct[boom].sum()}/{boom.sum()}, Pap {correct[~boom].sum()}/{(~boom).sum()}.")


def main():
    root = Path(__file__).resolve().parents[1]
    with (root / "dataset/.starter-features.json").open(encoding="utf-8") as file:
        examples = json.load(file)
    training = [item for item in examples if item["training"]]
    holdout = [item for item in examples if not item["training"]]
    if not holdout or {item["group"] for item in training} & {item["group"] for item in holdout}:
        raise ValueError("The starter requires a separate set of held-out takes.")
    fit_classifier = run_path(str(root / "src/voice-model.py"))["fit_classifier"]
    train_features = np.asarray([item["features"] for item in training])
    train_labels = np.asarray([item["label"] for item in training])
    heldout_features = np.asarray([item["features"] for item in holdout])
    heldout_labels = np.asarray([item["label"] for item in holdout])
    model = fit_classifier(train_features, train_labels, "rf")
    pap_column = list(model.classes_).index("snare")
    trees = [export_tree(estimator.tree_, pap_column) for estimator in model.estimators_]

    features = np.asarray([item["features"] for item in examples], dtype=np.float32)
    expected = model.predict_proba(features)[:, pap_column]
    actual = np.asarray([score_export(trees, item) for item in features])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    print(f"Trained on {len(training)} samples. Held out {len(holdout)} clips from {len({item['group'] for item in holdout})} takes.")
    holdout_scores = model.predict_proba(heldout_features)[:, pap_column]
    feature_count = train_features.shape[1]
    report("Random Forest at 35% Pap threshold", np.where(holdout_scores >= 0.35, "snare", "kick"), heldout_labels)
    save_model(root, "forest", feature_count, {"trees": trees})

    linear = fit_classifier(train_features, train_labels, "svm")
    scaler, estimator = linear.steps[0][1], linear.steps[1][1]
    weights = estimator.coef_[0] / scaler.scale_
    intercept = float(estimator.intercept_[0] - scaler.mean_ @ weights)
    np.testing.assert_allclose(heldout_features @ weights + intercept, linear.decision_function(heldout_features), atol=1e-12)
    report("Linear SVM", linear.predict(heldout_features), heldout_labels)
    save_model(root, "svm", feature_count, {"weights": weights.tolist(), "intercept": intercept})

    scaler = StandardScaler().fit(train_features)
    centers, center_labels = aggregate_prototypes(scaler.transform(train_features), train_labels)
    scaled_holdout = scaler.transform(heldout_features)
    scale_fields = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
    print(f"Built {len(centers)} aggregate prototypes for KNN and RBF SVM.")

    knn = KNeighborsClassifier(n_neighbors=3, weights="distance", algorithm="brute", n_jobs=1).fit(centers, center_labels)
    report("KNN with aggregate prototypes", knn.predict(scaled_holdout), heldout_labels)
    save_model(root, "knn", feature_count, {
        **scale_fields, "neighbors": knn.n_neighbors,
        "prototypes": [[int(label == "snare"), center.tolist()] for label, center in zip(center_labels, centers)],
    })

    gamma = 1 / feature_count
    rbf = SVC(kernel="rbf", gamma=gamma).fit(centers, center_labels)
    terms = [[float(weight), vector.tolist()] for weight, vector in zip(rbf.dual_coef_[0], rbf.support_vectors_)]
    intercept = float(rbf.intercept_[0])
    squared_distances = np.sum((scaled_holdout[:, None, :] - rbf.support_vectors_[None, :, :]) ** 2, axis=2)
    np.testing.assert_allclose(
        np.exp(-gamma * squared_distances) @ rbf.dual_coef_[0] + intercept, rbf.decision_function(scaled_holdout), atol=1e-12,
    )
    report("RBF SVM with aggregate prototypes", rbf.predict(scaled_holdout), heldout_labels)
    save_model(root, "rbf", feature_count, {**scale_fields, "gamma": gamma, "intercept": intercept, "terms": terms})


if __name__ == "__main__":
    main()
