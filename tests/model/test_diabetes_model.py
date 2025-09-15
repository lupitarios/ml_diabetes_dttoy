import pytest
from unittest import mock
import os

# Target function to be tested predict_diabetes
@mock.patch('src.model.diabetes_model.RandomForestRegressor')
@mock.patch('src.model.diabetes_model.pickle.dump')
@mock.patch('src.model.diabetes_model.open', mock.mock_open())
def test_diabetes_model_training(mock_open, mock_pickle_dump, mock_rf_regressor):
    from src.model import diabetes_model

    # Check if the model was trained and saved
    mock_rf_regressor.assert_called_once()
    mock_rf_regressor.return_value.fit.assert_called_once()
    mock_open.assert_called_with(os.path.normpath('artifacts\\diabetes_model.pkl'), 'wb')
    mock_pickle_dump.assert_called_once_with(mock_rf_regressor.return_value, mock_open())
#@mock.patch('src.model.diabetes_model.train_test_split')