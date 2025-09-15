import os
import sys
import pytest

# Add the src directory to the sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, 'src')
sys.path.append(SRC_DIR)
print("Source directory added to sys.path:", SRC_DIR)

from src.api.diabetes_endpoint import app as diabetes_app

@pytest.fixture(scope="session")
def test_app():
    return diabetes_app