import polars as pl

def load_data(path):
    """Load reserving data."""
    return pl.read_csv(path)

def calculate_chainladder(df):
    """
    Dummy chainladder calculation.
    In reality, this would use the chainladder package (which uses pandas),
    but for this exercise we stick to manual calculation in Polars.
    """
    # Simple aggregation for demonstration
    summary = (
        df.group_by("CohortYear")
        .agg([
            pl.col("Paid").sum(),
            pl.col("Incurred").sum()
        ])
        .sort("CohortYear")
    )
    
    # Add a dummy IBNR factor (10% of Incurred)
    summary = summary.with_columns([
        (pl.col("Incurred") * 0.10).alias("IBNR"),
        (pl.col("Incurred") * 1.10).alias("Ultimate")
    ])
    
    return summary

if __name__ == "__main__":
    # Example usage
    df = load_data("data/reserves_q3.csv")
    result = calculate_chainladder(df)
    print(result.head())
