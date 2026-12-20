# Stockout-Prediction-and-Reallocation

## How to run (branch NBD)

The data files are NOT in GitHub (the `data/` folder is in `.gitignore` because the files are large).
Everyone builds them on their own computer in step 1.

1. `python load_data.py`
   Downloads FreshRetailNet-50K from HuggingFace, keeps city 5 and city 14, and saves
   `data/city_5.parquet` and `data/city_14.parquet`.
   It also adds two columns that are not in the original data:
   - `y` = number of hours out of stock between 6:00 and 22:00 (hours 6..21 of `hours_stock_status`), so 0..16.
     It prints how often `y` equals the dataset's own `stock_hour6_22_cnt` (checked row by row).
   - `lam_day` = average units sold per in-stock hour that day (used for lost units).
2. Models (all read the files from step 1):
   - `python zero_inflated_poisson.py` : Poisson, ZIP, zero+16 Poisson (Aastha)
   - `python run_models.py all` : Poisson, NBD, ZIP, ZINB, ZMIP, ZMINB on the official, 70-30 and city14 splits
     (uses `setup_data.py` and `zmi_count.py`). Results go to `results/<split>/`.

`load_data_city_14.py` does the same as step 1 for city 14 only; `load_data.py` already covers it.
