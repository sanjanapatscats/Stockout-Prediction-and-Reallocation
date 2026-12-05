"""Tiers 1-2: label anonymized categories by COMPARING their sales behavior with each other.

For each level (first, then second) we build one table with a row per category. Every sales statistic is
shown as a percentile rank across all categories at that level (0 = lowest, 100 = highest), so the LLM sees
what is unusual about each category. The LLM returns ONLY an archetype for every row. The code (not the LLM)
then assigns each second-level category a price tier by staple rank inside its archetype, and turns
archetype + tier into a price range (see priceBands.py).

Labels are guesses from behavior, never ground truth. Results are cached so re-runs cost nothing.
"""
import json
from pathlib import Path

import pandas as pd

from config import archetypes, llmMaxRetries
from priceBands import assignTiers, deriveRange

childColumn = {"firstCategoryId": "secondCategoryId", "secondCategoryId": "thirdCategoryId"}
rankSources = {"stapleRank": "stapleMean", "morningRank": "morningShare", "eveningRank": "eveningShare",
               "tempRank": "tempCorr", "activeHoursRank": "activeHours", "coverageRank": "coverage"}

systemPrompt = (
    "You are a fresh-grocery analyst for an online Chinese fresh retailer (like Dingdong). Product categories "
    "are anonymized ids. You only see how each category sells, compared with all the others. Infer what each "
    "category most likely is. Respond with JSON only."
)

statsGuide = f"""Columns: nSkus = products in the category; nChildren = sub-categories; every *Rank column is a percentile
(0-100) across ALL categories in this table, so 50 is typical and 95 is extreme.
- stapleRank: high = sold constantly, in many stores, every day (everyday staple); low = rare or niche.
- morningRank / eveningRank: share of sales at 6-10h / 16-20h. High morning suggests breakfast items (dairy, eggs, bakery);
  high evening suggests dinner ingredients (meat, poultry, vegetables).
- tempRank / tempCorr: how sales move with temperature. tempCorr clearly positive = summer items (fruit, cold drinks),
  clearly negative = winter items (hotpot ingredients, heavier meats).
- activeHoursRank: how many hours of the day it sells. coverageRank: share of stores that carry it.
Typical fresh-grocery assortment: fruitsAndVegetables (usually the biggest group), meat, poultry, seafood, dairy, eggs,
tofuAndPlantProtein, bakeryAndBreakfast, readyToCook, beverages. Use the DIFFERENCES between rows. Do not give every
category the same archetype unless the statistics are truly identical."""

answerFormat = (
    f'Allowed archetypes: {archetypes}\n'
    'Return JSON: {"categories": [{"id": <int>, "archetype": ..., "confidence": 0-1}, ...]} '
    "with exactly one entry for every id in the table. Do not give prices."
)


def aggregateLevelStats(features, level):
    """One row per category at this level, plus percentile ranks across the categories."""
    grouped = features.groupby(level)
    stats = grouped.agg(
        nSkus=("productId", "nunique"), stapleMean=("stapleScore", "mean"),
        morningShare=("morningShare", "mean"), eveningShare=("eveningShare", "mean"),
        tempCorr=("tempCorr", "mean"), activeHours=("activeHoursPerDay", "mean"),
        coverage=("storeCoverage", "mean"),
    )
    stats["nChildren"] = grouped[childColumn[level]].nunique()
    for rankName, source in rankSources.items():
        stats[rankName] = (stats[source].rank(pct=True) * 100).round().astype(int)
    stats["tempCorr"] = stats["tempCorr"].round(2)
    return stats


def buildTable(stats, parentArchetypes=None):
    """The rows shown to the LLM (and passed to the mock as context)."""
    columns = ["nSkus", "nChildren", "stapleRank", "morningRank", "eveningRank",
               "tempRank", "tempCorr", "activeHoursRank", "coverageRank"]
    table = stats[columns].copy()
    if parentArchetypes is not None:
        table.insert(0, "parentArchetype", parentArchetypes)
    return table


def buildPrompt(levelName, table, hasParent):
    parentNote = (" The parentArchetype column is the label already given to the parent category; "
                  "usually stay in the same family unless the statistics clearly disagree." if hasParent else "")
    return (f"{statsGuide}\n\nLevel: {levelName}-level categories ({len(table)} rows).{parentNote}\n\n"
            f"{table.to_csv(index=True, index_label='id')}\n{answerFormat}")


def extractValidLabels(answer):
    """Keep only well-formed entries, keyed by integer id."""
    valid = {}
    items = answer.get("categories") if isinstance(answer, dict) else None
    for item in items if isinstance(items, list) else []:
        try:
            categoryId = int(item["id"])
            confidence = min(1.0, max(0.0, float(item.get("confidence", 0.5))))
        except (KeyError, TypeError, ValueError):
            continue
        if item.get("archetype") in archetypes:
            valid[categoryId] = {"archetype": item["archetype"], "confidence": confidence}
    return valid


def askForLabels(llmClient, prompt, table):
    """Call the LLM (retrying on bad JSON or missing ids) and return the best set of valid labels."""
    expectedIds = {int(i) for i in table.index}
    context = {"rows": table.reset_index().rename(columns={table.index.name or "index": "id"}).to_dict("records")}
    best = {}
    for _ in range(llmMaxRetries):
        try:
            answer = json.loads(llmClient.complete(systemPrompt, prompt, context))
        except json.JSONDecodeError:
            continue
        valid = {k: v for k, v in extractValidLabels(answer).items() if k in expectedIds}
        if len(valid) > len(best):
            best = valid
        if expectedIds <= set(best):
            break
    return best


def labelLevel(features, level, levelName, llmClient, parentLabels=None):
    stats = aggregateLevelStats(features, level)
    parentArchetypes = None
    if parentLabels is not None:  # second level: attach the parent's archetype to each row
        parentOf = features.groupby(level)["firstCategoryId"].first()
        parentArchetypes = parentOf.map(lambda p: parentLabels[int(p)]["archetype"])
    table = buildTable(stats, parentArchetypes)
    table.index.name = "id"
    found = askForLabels(llmClient, buildPrompt(levelName, table, parentLabels is not None), table)

    labels = {}
    for categoryId in (int(i) for i in table.index):
        if categoryId in found:
            label = dict(found[categoryId], usedFallback=False)
        else:  # LLM never gave a valid answer for this id: inherit the parent's archetype (or 'other')
            fallbackArchetype = parentArchetypes.loc[categoryId] if parentArchetypes is not None else "other"
            label = {"archetype": fallbackArchetype, "confidence": 0.0, "usedFallback": True}
        labels[categoryId] = label
    return labels, stats


def addTiersAndRanges(labels, stats):
    """Second level only: rule-based tier (staple rank inside archetype), then the CNY range from the band."""
    archetypeByCategory = pd.Series({categoryId: label["archetype"] for categoryId, label in labels.items()})
    tiers = assignTiers(stats["stapleMean"], archetypeByCategory)
    for categoryId, label in labels.items():
        label["priceTier"] = tiers.loc[categoryId]
        label["priceLowCny"], label["priceHighCny"] = deriveRange(label["archetype"], label["priceTier"])
    return labels


def labelAllCategories(features, llmClient, cachePath):
    """Run both labeling tiers, or load them from the cache if it exists."""
    cachePath = Path(cachePath)
    if cachePath.exists():
        cached = json.loads(cachePath.read_text())
        return ({int(k): v for k, v in cached["first"].items()},
                {int(k): v for k, v in cached["second"].items()})
    firstLabels, _ = labelLevel(features, "firstCategoryId", "first", llmClient)
    secondLabels, secondStats = labelLevel(features, "secondCategoryId", "second", llmClient, firstLabels)
    secondLabels = addTiersAndRanges(secondLabels, secondStats)
    cachePath.write_text(json.dumps({"first": firstLabels, "second": secondLabels}, indent=2))
    return firstLabels, secondLabels
