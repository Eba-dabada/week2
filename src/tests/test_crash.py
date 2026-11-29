import pandas as pd
import pytest
from src.split import get_split_indices


@pytest.mark.parametrize("bad_y", [
    ["yes", "no", "maybe", "maybe", "yes", "no", "yes", "no", "yes", "no"],
    ["yes", "no", None, None, "yes", "no", "yes", "no", "yes", "no"],
])
def test_get_split_indices_invalid_y_raises(bad_y):
    df = pd.DataFrame({
        "age": range(len(bad_y)),
        "y": bad_y,
    })

    with pytest.raises(ValueError, match="Invalid target labels"):
        get_split_indices(df)