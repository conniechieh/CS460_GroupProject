"""Model definitions. Add new models here and select them with `model.name` in config.yaml."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def get_model(cfg_model):
    name = cfg_model["name"]
    if name == "logistic":
        # Heavily regularised and class-balanced: small data, rare positive class.
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=cfg_model["logistic_C"], class_weight="balanced", max_iter=2000))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                      class_weight="balanced", random_state=0)
    raise ValueError(f"unknown model '{name}' (expected logistic or random_forest)")


def feature_importance(clf, feature_names):
    """Signed coefficients (logistic) or impurity importances (forest), as {name: value}."""
    est = clf[-1] if hasattr(clf, "steps") else clf
    values = est.coef_[0] if hasattr(est, "coef_") else est.feature_importances_
    return dict(zip(feature_names, values))
