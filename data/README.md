# Getting the data

Put the C-MAPSS text files in `data/raw/`:

```
data/raw/train_FD001.txt  test_FD001.txt  RUL_FD001.txt   (and FD002-FD004)
```

Where to download them (either works):

1. **NASA Ames Prognostics Data Repository**: search "Turbofan Engine Degradation Simulation Data Set" (dataset #6, the "CMAPSS" zip).
2. **Kaggle mirror**: search Kaggle for "NASA Turbofan Jet Engine Data Set" and download the zip. With the Kaggle CLI:
   `kaggle datasets download -d <owner>/<dataset> -p data/raw --unzip` (copy the slug from the dataset page)

Then flatten the folder so the `.txt` files sit directly in `data/raw/`.

Citation: A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.

| Subset | Train engines | Test engines | Operating conditions | Fault modes |
| --- | --- | --- | --- | --- |
| FD001 | 100 | 100 | 1 | 1 (HPC) |
| FD002 | 260 | 259 | 6 | 1 (HPC) |
| FD003 | 100 | 100 | 1 | 2 (HPC, fan) |
| FD004 | 248 | 249 | 6 | 2 (HPC, fan) |

Start with FD001. FD002 and FD004 need per-operating-condition normalization (a week 4 stretch goal).
