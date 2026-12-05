"""Prints (and saves) a small random sample of priced SKUs with their archetype, tier and price range.

Usage: python makeSampleTable.py --outDir outputs --n 10 --seed 42
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def loadSkuTable(outDir):
    """SKU prices joined with the tier of each SKU's second-level category."""
    outDir = Path(outDir)
    prices = pd.read_csv(outDir / "skuPrices.csv")
    labels = json.loads((outDir / "categoryLabels.json").read_text())["second"]
    prices["priceTier"] = prices["secondCategoryId"].map(lambda c: labels[str(c)]["priceTier"])
    return prices


def buildSample(prices, n, seed):
    sample = prices.sample(n=n, random_state=seed).sort_values("basePrice")
    table = pd.DataFrame({
        "productId": sample["productId"],
        "secondCategoryId": sample["secondCategoryId"],
        "archetype": sample["archetype"],
        "priceTier": sample["priceTier"],
        "categoryRangeCny": sample["rangeLow"].astype(str) + " - " + sample["rangeHigh"].astype(str),
        "basePriceCny": sample["basePrice"],
    })
    return table.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outDir", default="outputs")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42, help="change for a different random sample")
    args = parser.parse_args()

    table = buildSample(loadSkuTable(args.outDir), args.n, args.seed)
    print(table.to_string(index=False))
    savePath = Path(args.outDir) / "sampleTable.csv"
    table.to_csv(savePath, index=False)
    print(f"\nsaved to {savePath}")


if __name__ == "__main__":
    main()
