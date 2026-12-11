"""Fit the public starter model and export only decision trees.

Run from the project root after extracting the private features:
  npx --no-install esbuild scripts/extract-starter-features.ts --bundle --platform=node --outfile=dataset/.extract-starter.cjs
  node dataset/.extract-starter.cjs
  python scripts/train-starter.py
"""

import json
from pathlib import Path
from runpy import run_path

import numpy as np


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


def main():
    root = Path(__file__).resolve().parents[1]
    with (root / "dataset/.starter-features.json").open(encoding="utf-8") as file:
        examples = json.load(file)
    training = [item for item in examples if item["training"]]
    holdout = [item for item in examples if not item["training"]]
    if not holdout or {item["group"] for item in training} & {item["group"] for item in holdout}:
        raise ValueError("The starter requires a separate set of held-out takes.")
    fit_classifier = run_path(str(root / "src/voice-model.py"))["fit_classifier"]
    model = fit_classifier([item["features"] for item in training], [item["label"] for item in training], "rf")
    pap_column = list(model.classes_).index("snare")
    trees = [export_tree(estimator.tree_, pap_column) for estimator in model.estimators_]

    features = np.asarray([item["features"] for item in examples], dtype=np.float32)
    expected = model.predict_proba(features)[:, pap_column]
    actual = np.asarray([score_export(trees, item) for item in features])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    holdout_scores = model.predict_proba([item["features"] for item in holdout])[:, pap_column]
    labels = np.asarray([item["label"] == "snare" for item in holdout])
    correct = (holdout_scores >= 0.35) == labels
    print(f"Trained on {len(training)} samples. Held out {len(holdout)} clips from {len({item['group'] for item in holdout})} takes.")
    print(f"At the default 35% Pap threshold: {correct.sum()}/{len(holdout)} correct, "
          f"Boom {correct[~labels].sum()}/{(~labels).sum()}, Pap {correct[labels].sum()}/{labels.sum()}.")
    print(f"Exported scores match the fitted model on all {len(examples)} examples.")

    public = {"version": 1, "featureCount": int(model.n_features_in_), "trees": trees}
    path = root / "src/starter-forest.json"
    path.write_text(json.dumps(public, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(trees)} trees to {path.relative_to(root)} ({path.stat().st_size:,} bytes).")


if __name__ == "__main__":
    main()
