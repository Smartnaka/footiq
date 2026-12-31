from sklearn.pipeline import Pipeline

from ml.pipeline import make_classifier_candidates


def test_classifier_registry_contains_all_expected_candidates():
    candidates = make_classifier_candidates()

    assert set(candidates) == {
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
        "xgboost",
        "lightgbm",
        "catboost",
    }


def test_all_classifier_candidates_are_probability_pipelines():
    candidates = make_classifier_candidates()

    for candidate in candidates.values():
        assert isinstance(candidate, Pipeline)
        assert "imputer" in candidate.named_steps
        assert hasattr(candidate.named_steps["model"], "predict_proba")
