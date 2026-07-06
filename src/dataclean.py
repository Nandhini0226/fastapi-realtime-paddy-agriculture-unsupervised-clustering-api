import pandas as pd


def clean_data(df: pd.DataFrame) -> pd.DataFrame:


    # Create a copy
    df = df.copy()

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Strip whitespace from text columns
    text_columns = df.select_dtypes(include=["object", "category"]).columns

    for col in text_columns:
        df[col] = df[col].astype(str).str.strip()

    # Fill missing values in numerical columns with the median
    numerical_columns = df.select_dtypes(include=["number"]).columns

    for col in numerical_columns:
        df[col] = df[col].fillna(df[col].median())

    return df