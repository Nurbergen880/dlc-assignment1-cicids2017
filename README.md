# DLC Assignment 1: MLP vs classical models on CIC-IDS2017

1. Put the eight parquet files (Kaggle `dhoogla/cicids2017`, "no-metadata") in `data/cic/`. File names must start with
   `Benign-Monday`, `Bruteforce-Tuesday`, `DoS-Wednesday`, `WebAttacks-Thursday`, `Infiltration-Thursday`, `Botnet-Friday`, `Portscan-Friday`, `DDoS-Friday`
   (remove a trailing `_4` etc. if your downloads have one).
2. `pip install -r requirements.txt`
3. `jupyter notebook Assignment1_CICIDS2017.ipynb` and Run All. Needs about 8 GB RAM; the first run trains everything
   (roughly 20-30 minutes on one core) and caches models in `cache/`.

