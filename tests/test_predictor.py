"""Unit tests for the Press Freedom predictor, derived features, and validator."""

import pytest
from predictor import (
    validate_indicators,
    calculate_derived_features,
    classify_rsf_situation,
    predict_press_freedom,
    FEATURE_NAMES,
)


def test_calculate_derived_features():
    """Verify danger index and variance computation."""
    res = calculate_derived_features(
        politic_score=80.0,
        economic_score=70.0,
        legislative_score=75.0,
        social_score=85.0,
        security_score=90.0,
        journalist_killed=1,
        media_workers_killed=0,
        journalist_imprisoned=2,
        media_workers_imprisoned=1,
    )
    assert res["Press_Danger_Index"] == 4.0
    assert res["Score_Min"] == 70.0
    assert res["Score_Range"] == 20.0
    assert res["Score_Mean"] == 80.0
    assert res["Score_Variance"] > 0


def test_validate_indicators_valid():
    """Test validation on normal input."""
    raw = {
        "Region": "Europe - Central Asia",
        "Politic Score": 82.5,
        "Economic Score": 78.0,
        "Legislative Score": 88.0,
        "Social Score": 84.5,
        "Security Score": 92.0,
        "Journalist Killed": 0,
        "Media Workers Killed": 0,
        "Journalist Imprisoned": 0,
        "Media Workers Imprisoned": 0,
    }
    cleaned = validate_indicators(raw)
    assert cleaned["Politic Score"] == 82.5
    assert cleaned["Region"] == "Europe - Central Asia"


def test_validate_indicators_out_of_range():
    """Test rejection when scores exceed 100 or casualties are negative."""
    with pytest.raises(ValueError, match="must be within"):
        validate_indicators({
            "Politic Score": 105.0,
            "Economic Score": 50.0,
            "Legislative Score": 50.0,
            "Social Score": 50.0,
            "Security Score": 50.0,
        })

    with pytest.raises(ValueError, match="cannot be negative"):
        validate_indicators({
            "Politic Score": 50.0,
            "Economic Score": 50.0,
            "Legislative Score": 50.0,
            "Social Score": 50.0,
            "Security Score": 50.0,
            "Journalist Killed": -1,
        })


def test_classify_rsf_situation():
    """Test RSF score band boundaries."""
    assert classify_rsf_situation(88.5) == "Good"
    assert classify_rsf_situation(85.0) == "Good"
    assert classify_rsf_situation(75.0) == "Satisfactory"
    assert classify_rsf_situation(70.0) == "Satisfactory"
    assert classify_rsf_situation(60.0) == "Problematic"
    assert classify_rsf_situation(55.0) == "Problematic"
    assert classify_rsf_situation(45.0) == "Difficult"
    assert classify_rsf_situation(40.0) == "Difficult"
    assert classify_rsf_situation(35.0) == "Very Serious"
    assert classify_rsf_situation(10.0) == "Very Serious"


def test_predict_press_freedom_heuristic():
    """Test fallback prediction with clean RSF classification."""
    indicators = {
        "Region": "Africa",
        "Politic Score": 30.0,
        "Economic Score": 25.0,
        "Legislative Score": 35.0,
        "Social Score": 20.0,
        "Security Score": 15.0,
        "Journalist Killed": 3,
        "Media Workers Killed": 2,
        "Journalist Imprisoned": 10,
        "Media Workers Imprisoned": 1,
    }
    res = predict_press_freedom(indicators)
    assert res["situation"] == "Very Serious"
    assert res["method"] == "rsf_heuristic"
    assert res["derived"]["Press_Danger_Index"] == 16.0
