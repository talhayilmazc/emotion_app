
import os
import pytest
from emotion_pkg.emotion_detector import emotion_predictor, EmptyTextError

@pytest.fixture(scope="session", autouse=True)
def configure_env():
    if not os.getenv("NLU_APIKEY") or not os.getenv("NLU_URL"):
        pytest.skip("NLU API not configured.")

def test_format():
    result = emotion_predictor("I am happy today")
    assert "emotion" in result
    assert "scores" in result

def test_empty():
    with pytest.raises(EmptyTextError):
        emotion_predictor("")
