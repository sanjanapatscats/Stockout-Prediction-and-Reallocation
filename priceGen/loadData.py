"""Loading FreshRetailNet-50K from Hugging Face or from local parquet files."""
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from config import hfDatasetName, rawToCamelColumns


def downloadDataset(localDir):
    """Download train and eval splits from Hugging Face and save them as parquet. Returns the file paths."""
    from datasets import load_dataset  # imported here so local-only runs do not need the package

    localDir = Path(localDir)
    localDir.mkdir(parents=True, exist_ok=True)
    datasetDict = load_dataset(hfDatasetName)
    paths = []
    for splitName, split in datasetDict.items():
        path = localDir / f"{splitName}.parquet"
        split.to_parquet(str(path))
        paths.append(path)
    return paths


def findParquetFiles(inputPath):
    """Accept a single parquet file or a folder of them."""
    inputPath = Path(inputPath)
    if inputPath.is_file():
        return [inputPath]
    files = sorted(inputPath.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {inputPath}")
    return files


def iterBatches(parquetPaths, rawColumns, batchSize=200_000):
    """Yield pandas batches with camelCase column names, reading only the requested columns."""
    for path in parquetPaths:
        parquetFile = pq.ParquetFile(path)
        for batch in parquetFile.iter_batches(batch_size=batchSize, columns=rawColumns):
            yield batch.to_pandas().rename(columns=rawToCamelColumns)
