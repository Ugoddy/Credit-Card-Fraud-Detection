import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def risky_txn():
    return {
        "trans_date_trans_time": "2020-06-21 01:14:00", "category": "shopping_net", "amt": 950.0,
        "gender": "F", "dob": "1952-03-14", "lat": 40.71, "long": -74.01, "city_pop": 8336000,
        "merch_lat": 40.2, "merch_long": -74.8, "secs_since_last_txn": 600, "txn_count_24h": 4,
        "amt_sum_24h": 2100, "amt_ratio_to_card_mean": 9.5,
    }


@pytest.fixture
def normal_txn():
    return {
        "trans_date_trans_time": "2020-06-21 14:10:00", "category": "grocery_pos", "amt": 45.5,
        "gender": "M", "dob": "1985-07-01", "lat": 40.71, "long": -74.01, "city_pop": 8336000,
        "merch_lat": 40.9, "merch_long": -74.3,
    }
