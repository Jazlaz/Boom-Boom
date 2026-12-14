import base64
import json
import pickle

def fit_classifier(features, labels, architecture):
    if architecture == "rf":
        from sklearn.ensemble import RandomForestClassifier

        classifier = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=1
        )
    else:
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        if architecture == "svm":
            from sklearn.svm import LinearSVC

            estimator = LinearSVC(dual="auto", max_iter=10000, random_state=42)
        elif architecture == "rbf":
            from sklearn.svm import SVC

            estimator = SVC(kernel="rbf")
        elif architecture == "knn":
            from sklearn.neighbors import KNeighborsClassifier

            estimator = KNeighborsClassifier(
                n_neighbors=3, weights="distance", algorithm="brute", n_jobs=1
            )
        else:
            raise ValueError(f"Unknown classifier: {architecture}")
        classifier = make_pipeline(StandardScaler(), estimator)
    return classifier.fit(features, labels)


_classifiers = {}


def pack_models():
    return json.dumps({
        architecture: base64.b64encode(
            pickle.dumps(classifier, protocol=pickle.HIGHEST_PROTOCOL)
        ).decode("ascii")
        for architecture, classifier in _classifiers.items()
    })


def train(examples_json):
    global _classifiers
    examples = json.loads(examples_json)
    features = [example["features"] for example in examples]
    # Only the personal forest benefited from adding band ratios and flux.
    mfcc = [row[:36] for row in features]
    labels = [example["label"] for example in examples]
    _classifiers = {
        architecture: fit_classifier(features if architecture == "rf" else mfcc, labels, architecture)
        for architecture in ("knn", "rf", "svm", "rbf")
    }
    return pack_models()


def restore_legacy(weights):
    global _classifiers
    _classifiers = pickle.loads(base64.b64decode(weights))


def restore_model(architecture, weights):
    _classifiers[architecture] = pickle.loads(base64.b64decode(weights))


def match(features_json, architecture):
    if not _classifiers:
        raise RuntimeError("Train the model before matching a take.")
    features = json.loads(features_json)
    if not features:
        return "[]"
    classifier = _classifiers[architecture]
    # Validation sends one shared matrix. Saved 36-feature forests also use its MFCC prefix.
    features = [row[:classifier.n_features_in_] for row in features]
    labels = classifier.predict(features).tolist()
    if architecture == "rf":
        pap_column = list(classifier.classes_).index("snare")
        scores = classifier.predict_proba(features)[:, pap_column]
    elif architecture == "knn":
        scores = classifier.predict_proba(features).max(axis=1)
    else:
        scores = abs(classifier.decision_function(features))
    return json.dumps([
        {"label": label, "score": float(score)} for label, score in zip(labels, scores)
    ])
