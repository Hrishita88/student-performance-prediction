"""The models. Regressors predict the average score, a logistic regression gives the chance of passing."""

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import CATEGORICAL

RANDOM_STATE = 42


def make_preprocessor():
    return ColumnTransformer(
        [
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            )
        ]
    )


def make_model(estimator):
    return make_pipeline(make_preprocessor(), StandardScaler(), estimator)


def regression_models():
    """Every model that is compared. Each one is a fresh, unfitted pipeline."""
    return {
        "Linear regression": make_model(LinearRegression()),
        "Ridge regression": make_model(Ridge(alpha=1.0)),
        "PCA + ridge regression": make_model(
            make_pipeline(PCA(n_components=0.95), Ridge(alpha=1.0))
        ),
        "Random forest": make_model(
            RandomForestRegressor(
                n_estimators=300, min_samples_leaf=5, random_state=RANDOM_STATE
            )
        ),
        "Gradient boosting": make_model(
            GradientBoostingRegressor(random_state=RANDOM_STATE)
        ),
        "Neural network (ANN)": make_model(
            TransformedTargetRegressor(
                regressor=MLPRegressor(
                    hidden_layer_sizes=(32, 16),
                    alpha=1e-2,
                    max_iter=2000,
                    early_stopping=True,
                    random_state=RANDOM_STATE,
                ),
                transformer=StandardScaler(),
            )
        ),
    }


def classifier():
    """Logistic regression: gives a probability of passing, not just yes or no."""
    return make_model(LogisticRegression(max_iter=1000))
