import pandas as pd
import os
from dotenv import load_dotenv
from pathlib import Path
# Get the project root directory
project_root = Path(__file__).parent.parent.parent
env_path = project_root / '.env'
# Load environment variables from .env file
load_dotenv(dotenv_path=env_path)
def load_azure_blob(blob_name, account_name, container_name, sas_token):
    """
    Load a file from Azure Blob Storage into a pandas DataFrame
    Args:
        blob_name: Path to the file in the container (e.g., 'folder/file.parquet')
        account_name: Azure storage account name
        container_name: Container name
        sas_token: SAS token for authentication
    Returns:
        pandas DataFrame
    """
    # Check for None values
    if not account_name:
        raise ValueError("AZURE_ACCOUNT_NAME is not set. Check your .env file.")
    if not container_name:
        raise ValueError("AZURE_CONTAINER_NAME is not set. Check your .env file.")
    if not sas_token:
        raise ValueError("AZURE_SAS_TOKEN is not set. Check your .env file.")
    # Clean SAS token
    sas_token = sas_token.lstrip('?')
    # Build the full URL
    url = f"https://{account_name}.blob.core.windows.net/{container_name}/{blob_name}?{sas_token}"
    # Load based on file type
    if blob_name.endswith('.parquet') or blob_name.endswith('.pq'):
        return pd.read_parquet(url)
    else:
        return pd.read_csv(url)
# Get credentials from environment variables
ACCOUNT_NAME = os.getenv('DATACO_BLOB_NAME')
CONTAINER_NAME = os.getenv('DATACO_CONTAINER_NAME')
SAS_TOKEN = os.getenv('DATACO_SAS_TOKEN')
# Debug: Print to verify environment variables are loaded
print(f"Account Name: {ACCOUNT_NAME}")
print(f"Container Name: {CONTAINER_NAME}")
print(f"SAS Token loaded: {SAS_TOKEN is not None}")
print(f".env file location: {env_path}")
print(f".env file exists: {env_path.exists()}")
print("-" * 50)
# List of all parquet part files in the dataco_supplychain folder
parquet_files = [
    'dataco_supplychain/part-00000-9aedbbb3-9816-439b-84b2-c326ee928e51-c000.snappy.parquet',
    'dataco_supplychain/part-00001-9aedbbb3-9816-439b-84b2-c326ee928e51-c000.snappy.parquet',
    'dataco_supplychain/part-00002-9aedbbb3-9816-439b-84b2-c326ee928e51-c000.snappy.parquet',
    'dataco_supplychain/part-00003-9aedbbb3-9816-439b-84b2-c326ee928e51-c000.snappy.parquet',
]
# Load all parquet files
print("Loading parquet files...")
dfs = []
for i, file in enumerate(parquet_files, 1):
    print(f"Loading file {i}/{len(parquet_files)}: {file}")
    df = load_azure_blob(file, ACCOUNT_NAME, CONTAINER_NAME, SAS_TOKEN)
    dfs.append(df)
    print(f"  Rows: {len(df)}, Columns: {len(df.columns)}")
# Combine all parts into one DataFrame
print("-" * 50)
print("Combining all parts...")
dataco_df = pd.concat(dfs, ignore_index=True)
# Display results
print(f"\nFinal DataFrame:")
print(f"Total rows: {len(dataco_df):,}")
print(f"Total columns: {len(dataco_df.columns)}")
print(f"\nColumn names:")
print(dataco_df.columns.tolist())
print(f"\nFirst few rows:")
print(dataco_df.head())
print(f"\nDataFrame info:")
print(dataco_df.info())
# Save the DataFrame to a CSV file
output_path = r'D:\Projects\DataCo Analytics\data\processed\dataco_supply_chain_data.parquet'
dataco_df.to_parquet(output_path, index=False)
print(f"\n✅ Saved to: {output_path}")