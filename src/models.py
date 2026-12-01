"""Model pipelines and the (small) hyper-parameter grids used to tune them."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import RANDOM_STATE
from .data import SKEWED


def _linear_preprocessor(features):
    """Median-impute -> log1p on skewed columns -> standardize. Needed for LR and SVM,
    which are sensitive to feature scale; trees only need imputation."""
    skewed = [f for f in features if f in SKEWED]
    other = [f for f in features if f not in SKEWED]
    log_block = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    plain_block = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([("skewed", log_block, skewed), ("other", plain_block, other)])


def build(name: str, features, **params) -> Pipeline:
    """Return an unfitted pipeline for model `name` on the given feature list."""
    if name == "Logistic Regression":
        model = LogisticRegression(class_weight="balanced", max_iter=2000, C=params.get("C", 1.0))
        return Pipeline([("prep", _linear_preprocessor(features)), ("model", model)])

    if name == "SVM (RBF)":
        model = SVC(kernel="rbf", class_weight="balanced", C=params.get("C", 1.0),
                    gamma=params.get("gamma", "scale"), cache_size=1000, random_state=RANDOM_STATE)
        return Pipeline([("prep", _linear_preprocessor(features)), ("model", model)])

    impute = SimpleImputer(strategy="median")
    if name == "Decision Tree":
        model = DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE,
                                       max_depth=params.get("max_depth", 6),
                                       min_samples_leaf=params.get("min_samples_leaf", 200))
    elif name == "Random Forest":
        model = RandomForestClassifier(n_estimators=params.get("n_estimators", 300),
                                       max_depth=params.get("max_depth", 12),
                                       min_samples_leaf=params.get("min_samples_leaf", 20),
                                       max_features="sqrt", class_weight="balanced_subsample",
                                       n_jobs=-1, random_state=RANDOM_STATE)
    elif name == "Gradient Boosting (benchmark)":
        model = HistGradientBoostingClassifier(learning_rate=params.get("learning_rate", 0.05),
                                               max_leaf_nodes=params.get("max_leaf_nodes", 31),
                                               max_iter=params.get("max_iter", 400),
                                               min_samples_leaf=params.get("min_samples_leaf", 100),
                                               early_stopping=True, validation_fraction=0.1,
                                               class_weight="balanced", random_state=RANDOM_STATE)
    else:
        raise ValueError(name)
    return Pipeline([("prep", impute), ("model", model)])


# Small grids: enough to show tuning was done, small enough to run in minutes.
PARAM_GRIDS = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1.0, 10.0]},
    "Decision Tree": {"model__max_depth": [4, 6, 8, 10], "model__min_samples_leaf": [50, 200, 500]},
    "Random Forest": {"model__max_depth": [8, 12, 16], "model__min_samples_leaf": [20, 50],
                      "model__n_estimators": [200]},
    "SVM (RBF)": {"model__C": [0.3, 1.0, 3.0], "model__gamma": ["scale", 0.03]},
    "Gradient Boosting (benchmark)": {"model__learning_rate": [0.05, 0.1],
                                      "model__max_leaf_nodes": [15, 31]},
}

MODEL_ORDER = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM (RBF)",
               "Gradient Boosting (benchmark)"]


def scores(pipe, X):
    """Risk score: probability of default where available, SVM decision value otherwise.
    Only the ranking matters for ROC-AUC / PR-AUC / KS."""
    if hasattr(pipe, "predict_proba") and not isinstance(pipe[-1], SVC):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)
