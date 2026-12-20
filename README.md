# Stockout-Prediction-and-Reallocation

## Poisson Model
dddm_Poiss2.ipynb: Shows experimentation with variations of the Poisson models. Specifically investigating whether using products as dummy variables would be effective

dddm_Poiss3_real.ipynb: Contains the Poisson model used in the paper, both training and testing. It also includes the Poission variants that were trained on the data with 0's and 16's removed

## Zero Inflated Poisson Model
load_data.py	: Downloads FreshRetailNet-50K from Hugging Face, keeps city 5, and builds the target y (stockout hours from 6:00 to 22:00) and lam_day (average sales per in-stock hour, used later for lost units). Saves data/city_5.parquet, one row per store, product and day. This is the training city.

load_data_city_14.py	: The same as load_data.py, but for city 14. Saves data/city_14.parquet. It's used only as a second test set and is never used for fitting. It also checks that y matches the dataset's own stock_hour6_22_cnt column.

zero_inflated_poisson.py	: Fits and compares three models on city 5, then tests them on the held-out days and on city 14 (details below).

## Price Gen

The dataset has no price column and the categories are anonymized, so this pipeline creates a synthetic price for every SKU. An LLM labels each category with an archetype (dairy, meat, and so on) from its sales behavior, and then our code assigns the prices. These prices are synthetic and are meant to give a reasonable idea of revenue.

File	What it does
runPipeline.py :	The entry point. Runs every step in order and writes all the outputs (listed below). Flags: --input, --download, --outDir, --model, --mock, --skipWrite.

config.py	All settings in one place: the 11 archetypes and their CNY price bands, the tier boundaries, the 60/40 weights, the noise level, the random seed, the OpenAI model name, retry count and global price limits.

loadData.py	: Reads FreshRetailNet-50K from Hugging Face or from local parquet files, in batches so memory stays low.

buildSkuFeatures.py	: Builds one row per SKU describing how it sells: average daily sales, share of days sold, stores carrying it, selling hours per day, morning and evening share, and its correlation with temperature. Also computes the staple score.

labelCategories.py: Asks the LLM to label the first- and second-level categories. Each level is one table of percentile ranks, and the LLM returns only an archetype per category. Retries bad answers and caches the labels in categoryLabels.json.

llmClients.py: The LLM connection. OpenAiClient is the real one (gpt-4o-mini). MockLlmClient is for offline testing only.

priceBands.py	: The pricing rules that don't use the LLM. Assigns each second-level category a low, mid or high tier by ranking categories on staple score within an archetype, and turns an (archetype, tier) pair into a CNY price range.

assignPrices.py:	Sets the price of each SKU inside its range from its category score and product score (60/40, plus a little noise), then applies the daily discount to give the final price.

validatePrices.py :	Six sanity checks on the prices (for example: staple items are cheaper, prices stay in range, no archetype dominates). Results go to validation.json.

makeSampleTable.py :	Prints and saves a small random sample of SKUs with their archetype, tier, price range and price, for the report.

utils/loadEnv.py	: Loads the OpenAI key from utils/.env. The key is never in the code.

utils/.env.example :	A template for utils/.env. Copy it, rename it to .env and add your own key. .env is in .gitignore and is never committed.

environment.yml	The conda environment (freshRetailPricing) used to run the pipeline.

## Revenue Saving
recovered_revenue.py ranks (store,product) pairs by revenue saved

