import pytest, numpy as np
from monitoring.drift_detector import compute_psi

def test_psi_no_drift():
    np.random.seed(42)
    a = np.random.normal(0, 1, 1000)
    b = np.random.normal(0, 1, 1000)
    assert compute_psi(a, b) < 0.1

def test_psi_high_drift():
    np.random.seed(42)
    a = np.random.normal(0, 1, 1000)
    b = np.random.normal(5, 1, 1000)
    assert compute_psi(a, b) > 0.2
