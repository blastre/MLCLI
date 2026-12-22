import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture
def classification_csv(tmp_path):
    rng = np.random.default_rng(42)
    n = 120
    age = rng.integers(18, 70, size=n)
    income = rng.normal(50000, 15000, size=n)
    plan = rng.choice(["basic", "premium", "enterprise"], size=n)
    churn = ((income < 48000) | (plan == "basic")).astype(int)
    # add a little noise
    flip = rng.random(n) < 0.08
    churn = np.where(flip, 1 - churn, churn)
    df = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "plan": plan,
            "churn": np.where(churn == 1, "yes", "no"),
        }
    )
    df.loc[::10, "income"] = np.nan
    path = tmp_path / "churn.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def regression_csv(tmp_path):
    rng = np.random.default_rng(7)
    n = 120
    area = rng.uniform(500, 4000, size=n)
    rooms = rng.integers(1, 6, size=n)
    price = 50000 + 180 * area + 12000 * rooms + rng.normal(0, 5000, size=n)
    df = pd.DataFrame({"area": area, "rooms": rooms, "price": price})
    path = tmp_path / "houses.csv"
    df.to_csv(path, index=False)
    return str(path)
