import pytest
import pandera.polars as pa
import polars as pl
from pipeline import load_data

# Define the schema
schema = pa.DataFrameSchema({
    "PolicyID": pa.Column(pl.Int64, checks=pa.Check.ge(1)),
    "CohortYear": pa.Column(pl.Int64, checks=pa.Check.in_range(2000, 2030)),
    "Paid": pa.Column(pl.Float64, checks=pa.Check.ge(0)),
    "CaseReserves": pa.Column(pl.Float64, checks=pa.Check.ge(0)),
    "Incurred": pa.Column(pl.Float64, checks=pa.Check.ge(0)),
})

def test_data_quality():
    """
    Test that the input data meets our quality standards.
    """
    # Load the data (we test Q4 data which has known issues)
    # In a real pipeline, this path would be dynamic
    df = load_data("data/reserves_q4.csv")
    
    # Validate the dataframe
    # This is expected to FAIL for Q4 data due to the negative paid claim
    try:
        schema.validate(df)
    except pa.errors.SchemaError as e:
        pytest.fail(f"Data validation failed: {e}")

def test_q3_data_quality():
    """
    Test that Q3 data passes (sanity check).
    """
    df = load_data("data/reserves_q3.csv")
    schema.validate(df)
