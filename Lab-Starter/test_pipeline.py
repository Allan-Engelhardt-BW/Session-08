import pytest
import pandera.polars as pa
import polars as pl
from pipeline import load_data

# TODO: Define a ReservingSchema using pandera.polars
# It should check:
# 1. "Paid" column is Float64 and >= 0
# 2. "CaseReserves" column is Float64 and >= 0
# 3. "CohortYear" is Int64 and within range [2000, 2030]

# schema = pa.DataFrameSchema({ ... })

def test_data_quality():
    """
    Test that the input data meets our quality standards.
    """
    # Load the data (we test Q4 data which has known issues)
    df = load_data("data/reserves_q4.csv")
    
    # TODO: Validate the dataframe against your schema
    # schema.validate(df)
    
    # If the data is bad, this test should FAIL.
    pass
