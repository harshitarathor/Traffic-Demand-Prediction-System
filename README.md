# Traffic Demand Prediction System

Solution for **Gridlock Hackathon 2.0 (HackerEarth), Round 1**: predicting urban
traffic demand per location and 15-minute time slot using LightGBM and
spatio-temporal feature engineering.

## Result
| Metric | Value |
|---|---|
| Public leaderboard R² | 0.914 |
| Public leaderboard rank | 2,200 / 10,631 teams (top 21%) |

## Dataset
- `train.csv`: ~77K rows with `geohash`, `day`, `timestamp`, `RoadType`,
  `NumberofLanes`, `LargeVehicles`, `Landmarks`, `Temperature`, `Weather`, and the target `demand`
- `test.csv`: ~42K rows, same columns without `demand`
- `sample_submission.csv`: expected submission format

## Approach

**1. Preprocessing**
- Parsed `timestamp` into hour, minute, and a 15-minute `time_slot` (0-95)
- Filled missing `Temperature`, `Weather`, and `RoadType` using per-geohash
  median/mode, with global fallbacks

**2. Feature engineering**
- Cyclical (sin/cos) encoding of hour, time slot, and day
- Rush-hour flag (7-9 and 17-19)
- Interaction features (temperature x time, lanes x rush hour, day x slot, and others)
- Geohash frequency and a combined weather-road category

**3. Out-of-fold target encoding**
- Mean demand per geohash, time slot, day, weather, and road type
- Computed out-of-fold so a row's own target never leaks into its feature
- Encodings clipped to 0.5-1.5x the global mean for stability

**4. Model**
- LightGBM regressor on `log1p(demand)`
- 5-fold KFold with early stopping (200 rounds)
- Test predictions averaged across folds, inverse-transformed with `expm1`, clipped to [0, 1]

## How to run
```bash
pip install -r requirements.txt
python main.py
```
This prints per-fold R² and the top 15 feature importances, and writes
`submission_u.csv`.

## Project structure
```
main.py                # full pipeline
train.csv / test.csv   # competition data
sample_submission.csv  # submission format
submission_u.csv       # generated predictions
```

## Tech stack
Python, pandas, NumPy, scikit-learn, LightGBM

## License
MIT
