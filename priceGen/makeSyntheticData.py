"""TEST FIXTURE ONLY: builds a small fake dataset with the same schema as FreshRetailNet-50K.

It lets us test the pipeline end to end without the real data. It is NOT real data and the pipeline
results on it say nothing about the real dataset.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# archetype -> (popularity 0-1, morning peak?, temperature effect, hidden true price)
hiddenTypes = {
    "staple": (0.95, True, 0.0, 6.0),
    "veg": (0.85, False, -0.1, 5.0),
    "fruit": (0.6, False, 0.4, 14.0),
    "meat": (0.5, False, 0.0, 28.0),
    "premium": (0.15, False, 0.0, 90.0),
}


def makeHourProfile(morningPeak, rng):
    profile = np.ones(24) * 0.02
    profile[6:22] = rng.uniform(0.3, 1.0, 16)
    peakHours = slice(6, 10) if morningPeak else slice(16, 20)
    profile[peakHours] *= 4
    profile[:6] = 0
    return profile / profile.sum()


def buildCatalog(rng):
    rows, typeNames, productId = [], list(hiddenTypes), 0
    for firstId in range(10):
        typeName = typeNames[firstId % len(typeNames)]
        for secondId in range(firstId * 3, firstId * 3 + 3):
            for thirdId in range(secondId * 3, secondId * 3 + 3):
                for _ in range(rng.integers(3, 7)):
                    rows.append({"management_group_id": firstId // 4, "first_category_id": firstId,
                                 "second_category_id": secondId, "third_category_id": thirdId,
                                 "product_id": productId, "hiddenType": typeName})
                    productId += 1
    return pd.DataFrame(rows)


def buildRows(catalog, nStores, nDays, rng):
    dates = pd.date_range("2024-03-28", periods=nDays)
    temps = 15 + 12 * np.linspace(0, 1, nDays) + rng.normal(0, 1, nDays)
    parts = []
    for sku in catalog.itertuples():
        popularity, morningPeak, tempEffect, truePrice = hiddenTypes[sku.hiddenType]
        stores = rng.choice(nStores, max(1, int(nStores * popularity * rng.uniform(0.6, 1.0))), replace=False)
        profile = makeHourProfile(morningPeak, rng)
        for store in stores:
            rate = popularity * rng.uniform(0.5, 3) * (1 + tempEffect * (temps - temps.mean()) / 5).clip(0.1)
            daily = rng.poisson(rate * (0.3 + popularity)) * 0.1 * 3
            hours = np.array([np.round(rng.multinomial(int(round(d / 0.1)), profile) * 0.1, 1) for d in daily])
            discount = np.where(rng.random(nDays) < 0.15, rng.choice([0.5, 0.75, 0.9, 1.05], nDays), 1.0)
            parts.append(pd.DataFrame({
                "city_id": store % 5, "store_id": store, "management_group_id": sku.management_group_id,
                "first_category_id": sku.first_category_id, "second_category_id": sku.second_category_id,
                "third_category_id": sku.third_category_id, "product_id": sku.product_id,
                "dt": dates.strftime("%Y-%m-%d"), "sale_amount": hours.sum(axis=1),
                "hours_sale": list(hours), "stock_hour6_22_cnt": rng.integers(0, 6, nDays).astype("int32"),
                "hours_stock_status": [np.zeros(24, dtype="int32")] * nDays, "discount": discount,
                "holiday_flag": 0, "activity_flag": 0, "precpt": 0.0, "avg_temperature": temps,
                "avg_humidity": 60.0, "avg_wind_level": 1.5,
            }))
    return pd.concat(parts, ignore_index=True)


def makeSyntheticData(outDir, seed=7, nStores=24, nDays=60):
    rng = np.random.default_rng(seed)
    outDir = Path(outDir)
    outDir.mkdir(parents=True, exist_ok=True)
    catalog = buildCatalog(rng)
    data = buildRows(catalog, nStores, nDays, rng)
    data.to_parquet(outDir / "train.parquet", index=False)
    truth = catalog.assign(hiddenTruePrice=catalog["hiddenType"].map(lambda t: hiddenTypes[t][3]))
    truth.to_csv(outDir / "syntheticTruth.csv", index=False)
    return len(data), len(catalog)


if __name__ == "__main__":
    nRows, nSkus = makeSyntheticData(sys.argv[1])
    print(f"wrote {nRows} rows, {nSkus} SKUs")
