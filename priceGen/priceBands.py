"""Price logic that does not involve the LLM: tier assignment and turning (archetype, tier) into a CNY range."""
import numpy as np
import pandas as pd

from config import archetypeBands, tierBounds

epsilon = 1e-9


def assignTiers(stapleMeans, archetypeByCategory):
    """Tier rule: inside each archetype, rank categories by average staple score.

    Most staple-like third -> 'low', middle third -> 'mid', least staple-like third -> 'high'.
    An archetype with a single category gets 'mid'. Both inputs are Series indexed by category id.
    """
    tiers = pd.Series("mid", index=stapleMeans.index, dtype=object)
    for archetype, categoryIds in archetypeByCategory.groupby(archetypeByCategory).groups.items():
        staples = stapleMeans.loc[categoryIds]
        if len(staples) == 1:
            continue
        position = (staples.rank(method="average") - 1) / (len(staples) - 1)  # 0 = least staple, 1 = most staple
        tiers.loc[categoryIds] = np.where(position >= 2 / 3 - epsilon, "low",
                                          np.where(position >= 1 / 3 - epsilon, "mid", "high"))
    return tiers


def deriveRange(archetype, tier):
    """Cut the tier's slice out of the archetype band on a log scale. Returns (low, high) in CNY."""
    bandLow, bandHigh = archetypeBands[archetype]
    logLow, span = np.log(bandLow), np.log(bandHigh) - np.log(bandLow)
    lowPos, highPos = tierBounds[tier]
    return round(float(np.exp(logLow + lowPos * span)), 1), round(float(np.exp(logLow + highPos * span)), 1)
