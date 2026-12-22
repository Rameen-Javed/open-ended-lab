# Lab 12: Hourly Bike Demand Planner

## User and decision
A rental shift supervisor decides whether to arrange extra bicycles for a given hour.
**Cutoff: 100 rentals/hour**, a scenario assumption for available capacity.
A missed shortage (lost customers) is assumed to cost more than an unneeded delivery.

## Data
UCI Bike Sharing Dataset, `hour.csv` (Fanaee-T, 2013, CC BY 4.0), Washington D.C., 2011-2012.
https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
Download it and place it at `data/hour.csv`.

Units: `cnt` = bicycles per hour, temperature = `temp` x 41 (°C), humidity = `hum` x 100 (%).

## Pandas findings
- `df.info()`: 17,379 rows, 17 columns, numeric except the date.
- `df.isna().sum()`: no missing values. `df.duplicated().sum()`: 0.
- Rows before and after cleaning: 17,379 and 17,379.
- **Cleaning decision:** 22 rows on 2011-03-10 have 0% humidity, which looks like a sensor fault. The rows are kept (rentals are valid), humidity is set to missing, and the pipeline fills it with the training median.
- Training classes: 5,543 alerts, 4,884 non-alerts.
- Mean rentals by hour (training): about 5 at 04:00, 276 at 08:00, 352 at 17:00. This commute pattern is why hour, weekday, holiday and working day are features.

**Features:** hour, month, weekday, holiday, working day (derived), temperature, humidity. Weather values are forecasts known in advance.
**Excluded:** `cnt` and the label (targets), `casual` and `registered` (they add up to `cnt`), `instant` and date (identifiers), year.

## Split
Time order, 60/20/20, same rows for all models. Random seed 42 for tree models.

| Part | Rows | Dates | Alert / no alert |
|---|---|---|---|
| Train | 10,427 | 2011-01-01 to 2012-03-15 | 5,543 / 4,884 |
| Validation | 3,476 | 2012-03-15 to 2012-08-07 | 2,461 / 1,015 |
| Test | 3,476 | 2012-08-07 to 2012-12-31 | 2,365 / 1,111 |

## Regression (MAE, bicycles/hour)
| Model | Validation | Test |
|---|---|---|
| Linear Regression | 141.3 | 141.0 |
| Training median baseline | 199.6 | 188.7 |

It beats the baseline, but the error is large compared with the cutoff, because a straight line cannot follow the two daily peaks. Treat the estimate as rough.

## Classifiers (validation)
Primary metric: **F2**, which weights recall (catching shortages) above precision.

| Classifier | Key settings | F2 | Recall / Precision | Trade-off |
|---|---|---|---|---|
| Logistic Regression | scaled, C=1, balanced | 0.857 | 0.845 / 0.906 | Simple, misses the most |
| Decision Tree | depth 8, min leaf 20, balanced | **0.936** | 0.927 / 0.973 | Fewest misses, can be unstable |
| Random Forest | 200 trees, min leaf 5, balanced | 0.924 | 0.911 / 0.977 | Slightly better precision, larger |
| SVM | RBF, scaled, C=1, balanced | 0.916 | 0.902 / 0.977 | Slower to predict |

**Choice: Decision Tree**, with the highest F2 and recall.

## Test result (run once)
F2 0.881, recall 0.863, precision 0.964.

| | Predicted no alert | Predicted alert |
|---|---|---|
| Actual below 100 | 1034 | 77 |
| Actual 100 or more | 325 | 2040 |

**Limitation:** the tree missed 325 of 2,365 busy hours (about 14%) on test data. Before trusting "no alert", staff should check bookings and local events. The data is also old and from another city.

## Run
    python -m pip install -r requirements.txt
    python train_model.py
    python -m streamlit run app.py
Stop with Ctrl+C.

## Checks
Inputs are hour, month, weekday, holiday, temperature, humidity.

| Case | Inputs | Expected | Actual | Direct Python |
|---|---|---|---|---|
| Below | 3, 1, 2, 0, 5, 60 | No alert | 11, no alert | 10.88, class 0 |
| Above | 17, 9, 3, 0, 27, 55 | Alert | 245, alert | 244.98, class 1 |
| Invalid | 25, 9, 3, 0, 27, 55 | Error on hour, no prediction | As expected | Not run |

![Below cutoff](screenshots/below.png)
![Above cutoff](screenshots/above.png)
![Invalid input](screenshots/invalid.png)
