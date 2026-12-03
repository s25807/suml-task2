import pytest
from app.predict import predict

VALID_SPECIES = {"setosa", "versicolor", "virginica"}

def test_prediction_returns_valid_class():
    features = [5.1, 3.5, 1.4, 0.2]
    result = predict(features)
    
    assert result in {"setosa", "vericolor", "virginica"}

@pytest.mark.parametrize(
    "features, expected",
    [
        ([5.1, 3.5, 1.4, 0.2], "setosa"),
        ([7.0, 3.2, 4.7, 1.4], "versicolor"),
        ([6.3, 3.3, 6.0, 2.5], "virginica"),
    ],
)

def test_prediction_matches_known_species(features, expected):
    assert predict(features) == expected

@pytest.mark.parametrize("features", [[], [5.1, 3.5, 1.4], [5.1, 3.5, 1.4, 0.2, 9.9]])
def test_wrong_number_of_features_raises(features):
    with pytest.raises(ValueError):
        predict(features)
