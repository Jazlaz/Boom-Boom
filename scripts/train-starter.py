"""Fit the public starter models without exporting audio or per-clip features.

Run from the project root after extracting the private features:
  npx --no-install esbuild scripts/extract-starter-features.ts --bundle --platform=node --outfile=dataset/.extract-starter.cjs
  node dataset/.extract-starter.cjs
  python scripts/augment-voices.py
  python scripts/train-starter.py

Skip the augmentation command to fit a baseline from the original clips.
"""

import json
from pathlib import Path
from runpy import run_path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# The extractor emits regional MFCCs, then flux, then absolute MFCC deltas.
MFCC_COUNT = 36
FLUX_COUNT = MFCC_COUNT + 6
FULL_COUNT = FLUX_COUNT + 12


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


def aggregate_prototypes(features, labels, sources):
    """Pool at least eight distinct original clips into each public prototype."""
    minimum_size = 8
    centers = []
    center_labels = []
    for label in ("kick", "snare"):
        indices = np.flatnonzero(labels == label)
        originals = len(np.unique(sources[indices]))
        if originals < minimum_size:
            raise ValueError(f"Too few examples to derive {label} prototypes.")
        count = min(16, originals // minimum_size)
        assignments = KMeans(n_clusters=count, n_init=10, random_state=42).fit_predict(features[indices])
        groups = [indices[assignments == group] for group in np.unique(assignments)]
        while True:
            sizes = [len(np.unique(sources[group])) for group in groups]
            if min(sizes) >= minimum_size:
                break
            part = groups.pop(int(np.argmin(sizes)))
            center = features[part].mean(axis=0)
            closest = min(range(len(groups)), key=lambda index: np.sum((features[groups[index]].mean(axis=0) - center) ** 2))
            groups[closest] = np.concatenate((groups[closest], part))
        for group in groups:
            centers.append(features[group].mean(axis=0))
            center_labels.append(label)
    centers = np.asarray(centers)
    if any(np.any(np.all(center == features, axis=1)) for center in centers):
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


def training_arrays(training):
    features, labels, sources = [], [], []
    for index, item in enumerate(training):
        variants = [item["features"], *item.get("voices", [])]
        features.extend(variants)
        labels.extend([item["label"]] * len(variants))
        sources.extend([item.get("id", index)] * len(variants))
    return np.asarray(features), np.asarray(labels), np.asarray(sources)


def prototype_data(features, labels, sources):
    scaler = StandardScaler().fit(features)
    centers, center_labels = aggregate_prototypes(scaler.transform(features), labels, sources)
    fields = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
    return scaler, centers, center_labels, fields


def main():
    root = Path(__file__).resolve().parents[1]
    with (root / "dataset/.starter-features.json").open(encoding="utf-8") as file:
        examples = json.load(file)
    training = [item for item in examples if item["training"]]
    holdout = [item for item in examples if not item["training"]]
    if not holdout or {item["group"] for item in training} & {item["group"] for item in holdout}:
        raise ValueError("The starter requires a separate set of held-out takes.")
    fit_classifier = run_path(str(root / "src/voice-model.py"))["fit_classifier"]
    train_features, train_labels, sources = training_arrays(training)
    heldout_features = np.asarray([item["features"] for item in holdout])
    heldout_labels = np.asarray([item["label"] for item in holdout])
    if train_features.shape[1] != FULL_COUNT:
        raise ValueError("Rebuild the feature extractor and regenerate the starter features.")
    model = fit_classifier(train_features[:, :FLUX_COUNT], train_labels, "rf")
    pap_column = list(model.classes_).index("snare")
    trees = [export_tree(estimator.tree_, pap_column) for estimator in model.estimators_]

    features = np.asarray([item["features"][:FLUX_COUNT] for item in examples], dtype=np.float32)
    expected = model.predict_proba(features)[:, pap_column]
    actual = np.asarray([score_export(trees, item) for item in features])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    print(f"Trained on {len(training)} originals and {len(train_features) - len(training)} variants.")
    print(f"Held out {len(holdout)} clips from {len({item['group'] for item in holdout})} takes.")
    holdout_scores = model.predict_proba(heldout_features[:, :FLUX_COUNT])[:, pap_column]
    report("Random Forest at 35% Pap threshold", np.where(holdout_scores >= 0.35, "snare", "kick"), heldout_labels)
    save_model(root, "forest", FLUX_COUNT, {"trees": trees})

    linear = fit_classifier(train_features, train_labels, "svm")
    scaler, estimator = linear.steps[0][1], linear.steps[1][1]
    weights = estimator.coef_[0] / scaler.scale_
    intercept = float(estimator.intercept_[0] - scaler.mean_ @ weights)
    np.testing.assert_allclose(heldout_features @ weights + intercept, linear.decision_function(heldout_features), atol=1e-12)
    report("Linear SVM", linear.predict(heldout_features), heldout_labels)
    save_model(root, "svm", FULL_COUNT, {"weights": weights.tolist(), "intercept": intercept})

    # KNN and RBF use different feature spaces, so each needs its own clusters.
    knn_scaler, centers, center_labels, scale_fields = prototype_data(
        train_features[:, :MFCC_COUNT], train_labels, sources)
    knn = KNeighborsClassifier(n_neighbors=3, weights="distance", algorithm="brute", n_jobs=1).fit(centers, center_labels)
    report("KNN with aggregate prototypes", knn.predict(knn_scaler.transform(heldout_features[:, :MFCC_COUNT])), heldout_labels)
    save_model(root, "knn", MFCC_COUNT, {
        **scale_fields, "neighbors": knn.n_neighbors,
        "prototypes": [[int(label == "snare"), center.tolist()] for label, center in zip(center_labels, centers)],
    })

    rbf_scaler, centers, center_labels, scale_fields = prototype_data(
        train_features[:, :FLUX_COUNT], train_labels, sources)
    scaled_holdout = rbf_scaler.transform(heldout_features[:, :FLUX_COUNT])
    gamma = 1 / FLUX_COUNT
    rbf = SVC(kernel="rbf", gamma=gamma).fit(centers, center_labels)
    terms = [[float(weight), vector.tolist()] for weight, vector in zip(rbf.dual_coef_[0], rbf.support_vectors_)]
    intercept = float(rbf.intercept_[0])
    squared_distances = np.sum((scaled_holdout[:, None, :] - rbf.support_vectors_[None, :, :]) ** 2, axis=2)
    np.testing.assert_allclose(
        np.exp(-gamma * squared_distances) @ rbf.dual_coef_[0] + intercept, rbf.decision_function(scaled_holdout), atol=1e-12,
    )
    report("RBF SVM with aggregate prototypes", rbf.predict(scaled_holdout), heldout_labels)
    save_model(root, "rbf", FLUX_COUNT, {**scale_fields, "gamma": gamma, "intercept": intercept, "terms": terms})

    probes = [(f, item["label"]) for item in holdout for f in item.get("probes", [])]
    if probes:
        print(f"Stress test on {len(probes)} simulated versions of the held-out clips:")
        simulated, labels = map(np.asarray, zip(*probes))
        scores = model.predict_proba(simulated[:, :FLUX_COUNT])[:, pap_column]
        report("Random Forest at 35% Pap threshold", np.where(scores >= 0.35, "snare", "kick"), labels)
        report("Linear SVM", linear.predict(simulated), labels)
        report("KNN", knn.predict(knn_scaler.transform(simulated[:, :MFCC_COUNT])), labels)
        report("RBF SVM", rbf.predict(rbf_scaler.transform(simulated[:, :FLUX_COUNT])), labels)


if __name__ == "__main__":
    main()
