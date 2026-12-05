"""Central settings for the price generation pipeline."""

hfDatasetName = "Dingdong-Inc/FreshRetailNet-50K"
currency = "CNY"
randomSeed = 42
openAiModel = "gpt-4o-mini"
llmMaxRetries = 3

# Dataset column names (kept in snake_case because that is how the dataset ships them)
rawToCamelColumns = {
    "city_id": "cityId",
    "store_id": "storeId",
    "management_group_id": "managementGroupId",
    "first_category_id": "firstCategoryId",
    "second_category_id": "secondCategoryId",
    "third_category_id": "thirdCategoryId",
    "product_id": "productId",
    "sale_amount": "saleAmount",
    "hours_sale": "hoursSale",
    "stock_hour6_22_cnt": "stockoutHours",
    "discount": "discount",
    "avg_temperature": "avgTemperature",
}

# Tier definitions (top to bottom)
tierColumns = ["managementGroupId", "firstCategoryId", "secondCategoryId", "thirdCategoryId", "productId"]

# Hour windows used to describe when a SKU sells (0-23)
morningHours = list(range(6, 10))
eveningHours = list(range(16, 20))
openHoursCount = 16  # stock_hour6_22_cnt covers 6:00-22:00

# Staple score: which SKU-level signals say "sold constantly, everywhere"
stapleSignals = ["meanDailySales", "activeDayShare", "storeCoverage", "activeHoursPerDay"]

# Price assignment weights: how much the third-category rank vs the SKU rank drives the price quantile
thirdCategoryWeight = 0.6
skuWeight = 0.4
quantileNoiseStd = 0.04  # small seeded jitter so SKUs with equal ranks do not tie

# Hard sanity bounds for any price (CNY per selling unit)
globalMinPrice = 1.0
globalMaxPrice = 300.0

# What the LLM may label a category as (coarse on purpose: it only sees sales behavior, not names)
archetypes = [
    "fruitsAndVegetables", "dairy", "eggs", "meat", "poultry", "seafood",
    "tofuAndPlantProtein", "bakeryAndBreakfast", "readyToCook", "beverages", "other",
]

# ASSUMPTION: rough CNY price band per selling unit (500 g, or one pack) for each archetype.
# These are estimates, not sourced data. 
archetypeBands = {
    "fruitsAndVegetables": (3, 40), "dairy": (4, 35), "eggs": (8, 25), "meat": (12, 80),
    "poultry": (8, 35), "seafood": (10, 150), "tofuAndPlantProtein": (2, 12),
    "bakeryAndBreakfast": (5, 30), "readyToCook": (10, 45), "beverages": (3, 25), "other": (5, 40),
}

# The LLM also picks a price tier for each category. The tiers split the archetype band into three equal,
# non-overlapping slices on a log scale (0 = band low, 1 = band high); neighbouring tiers share only the boundary.
priceTiers = ["low", "mid", "high"]
tierBounds = {"low": (0.0, 1 / 3), "mid": (1 / 3, 2 / 3), "high": (2 / 3, 1.0)}

# Warn when one archetype covers more than this share of SKUs (all-the-same labels = failed labeling)
maxArchetypeShare = 0.75

outputDirDefault = "outputs"
