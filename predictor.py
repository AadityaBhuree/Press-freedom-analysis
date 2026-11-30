"""
Inference and indicator analysis module for Press Freedom Analysis.
Provides pure-Python/NumPy calculation of derived indicators,
range validation, RSF scoring classification, and model-agnostic inference.
"""

from typing import Any, Dict, Optional
import numpy as np
import pandas as pd


FEATURE_NAMES = [
    'Region', 'Politic Score', 'Economic Score', 'Legislative Score',
    'Social Score', 'Security Score', 'Journalist Killed',
    'Media Workers Killed', 'Journalist Imprisoned', 'Media Workers Imprisoned',
    'Press_Danger_Index', 'Score_Variance', 'Score_Range', 'Score_Min'
]

RSF_CLASSIFICATION_THRESHOLDS = [
    (85.0, "Good"),
    (70.0, "Satisfactory"),
    (55.0, "Problematic"),
    (40.0, "Difficult"),
    (0.0, "Very Serious"),
]


def validate_indicators(indicators: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate input indicators for realistic ranges and non-negative constraints.
    Raises ValueError on invalid ranges.
    """
    score_keys = [
        'Politic Score', 'Economic Score', 'Legislative Score',
        'Social Score', 'Security Score'
    ]
    casualty_keys = [
        'Journalist Killed', 'Media Workers Killed',
        'Journalist Imprisoned', 'Media Workers Imprisoned'
    ]

    cleaned: Dict[str, Any] = {}

    for k in score_keys:
        if k not in indicators:
            raise ValueError(f"Missing required score indicator: '{k}'")
        try:
            val = float(indicators[k])
        except (ValueError, TypeError):
            raise ValueError(f"Score '{k}' must be a numeric value, got {indicators[k]!r}")
        if not (0.0 <= val <= 100.0):
            raise ValueError(f"Score '{k}' must be within [0.0, 100.0], got {val}")
        cleaned[k] = val

    for k in casualty_keys:
        val_raw = indicators.get(k, 0)
        try:
            val = int(val_raw)
        except (ValueError, TypeError):
            raise ValueError(f"Casualty indicator '{k}' must be an integer, got {val_raw!r}")
        if val < 0:
            raise ValueError(f"Casualty indicator '{k}' cannot be negative, got {val}")
        cleaned[k] = val

    cleaned['Region'] = str(indicators.get('Region', 'Global')).strip()
    return cleaned


def calculate_derived_features(
    politic_score: float,
    economic_score: float,
    legislative_score: float,
    social_score: float,
    security_score: float,
    journalist_killed: int = 0,
    media_workers_killed: int = 0,
    journalist_imprisoned: int = 0,
    media_workers_imprisoned: int = 0,
) -> Dict[str, float]:
    """
    Compute derived danger index and statistical dispersion across subscores.
    """
    press_danger = float(journalist_killed + media_workers_killed + journalist_imprisoned + media_workers_imprisoned)
    subscores = [float(politic_score), float(economic_score), float(legislative_score), float(social_score), float(security_score)]
    
    score_var = float(np.var(subscores))
    score_range = float(np.max(subscores) - np.min(subscores))
    score_min = float(np.min(subscores))
    score_mean = float(np.mean(subscores))

    return {
        "Press_Danger_Index": press_danger,
        "Score_Variance": score_var,
        "Score_Range": score_range,
        "Score_Min": score_min,
        "Score_Mean": score_mean,
    }


def classify_rsf_situation(score: float) -> str:
    """
    Standard Reporters Without Borders (RSF) 5-tier situation classification
    based on the aggregate or mean score index.
    """
    if score >= 85.0:
        return "Good"
    elif score >= 70.0:
        return "Satisfactory"
    elif score >= 55.0:
        return "Problematic"
    elif score >= 40.0:
        return "Difficult"
    else:
        return "Very Serious"


def predict_press_freedom(
    indicators: Dict[str, Any],
    model: Optional[Any] = None,
    scaler: Optional[Any] = None,
    region_encoder: Optional[Any] = None,
    label_map: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate country press freedom situation using an ML model if available,
    or falling back gracefully to RSF standard rule scoring.
    """
    valid_data = validate_indicators(indicators)
    derived = calculate_derived_features(
        politic_score=valid_data['Politic Score'],
        economic_score=valid_data['Economic Score'],
        legislative_score=valid_data['Legislative Score'],
        social_score=valid_data['Social Score'],
        security_score=valid_data['Security Score'],
        journalist_killed=valid_data['Journalist Killed'],
        media_workers_killed=valid_data['Media Workers Killed'],
        journalist_imprisoned=valid_data['Journalist Imprisoned'],
        media_workers_imprisoned=valid_data['Media Workers Imprisoned'],
    )

    if model is not None:
        try:
            region_name = valid_data['Region']
            if region_encoder is not None:
                try:
                    region_encoded = int(region_encoder.transform([region_name])[0])
                except Exception:
                    region_encoded = 0
            else:
                region_encoded = 0

            row = [
                region_encoded,
                valid_data['Politic Score'],
                valid_data['Economic Score'],
                valid_data['Legislative Score'],
                valid_data['Social Score'],
                valid_data['Security Score'],
                valid_data['Journalist Killed'],
                valid_data['Media Workers Killed'],
                valid_data['Journalist Imprisoned'],
                valid_data['Media Workers Imprisoned'],
                derived['Press_Danger_Index'],
                derived['Score_Variance'],
                derived['Score_Range'],
                derived['Score_Min'],
            ]
            feature_df = pd.DataFrame([row], columns=FEATURE_NAMES)
            scaled_df = pd.DataFrame(scaler.transform(feature_df), columns=FEATURE_NAMES) if scaler else feature_df
            pred_idx = int(model.predict(scaled_df)[0])
            pred_situation = label_map.get(pred_idx, str(pred_idx)) if label_map else str(pred_idx)

            probabilities = None
            if hasattr(model, "predict_proba"):
                try:
                    raw_probs = model.predict_proba(scaled_df)[0]
                    if label_map:
                        probabilities = {label_map.get(i, str(i)): float(prob) for i, prob in enumerate(raw_probs)}
                    else:
                        probabilities = {str(i): float(prob) for i, prob in enumerate(raw_probs)}
                except Exception:
                    pass

            return {
                "situation": pred_situation,
                "method": "ml_model",
                "derived": derived,
                "probabilities": probabilities,
            }
        except Exception:
            pass

    # Heuristic fallback based on RSF standard scoring
    situation = classify_rsf_situation(derived['Score_Mean'])
    return {
        "situation": situation,
        "method": "rsf_heuristic",
        "derived": derived,
        "probabilities": None,
    }
