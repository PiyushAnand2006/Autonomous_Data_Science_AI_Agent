# Large-data verification on Windows

## Workload

The source was the [New York City Taxi and Limousine Commission yellow trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) for January through April 2023. Four Parquet files contained 12,672,737 rows. Filtering to pickup timestamps in each file's stated month removed 387 records. All 19 columns were preserved in the 1,376,332,536-byte CSV (1.376 GB or 1.282 GiB). No padding, duplication or upsampling was used.

## Precision and timeout retest

Six accounts uploaded the two real CSVs described below in 116.83 seconds. Two HTTPS servers each dispatched local training to a separate process. The 14 jobs covered classification, event forecasting, regression, clustering, anomaly detection, descriptive analysis and streaming regression on both fleets. All finished, including notebook validation, report checks, model downloads and account isolation checks. Both clustering and anomaly exports covered every source row. Both regression ZIPs contained 45 members and reproduced the original CSV hashes.

The run recorded 5,072 active seconds, 10,401.83 wall seconds after upload and 3,272.8 MiB peak sampled child RSS. Of 66,575 authenticated account probes, p95 latency was 187 ms and the maximum was 3,757.33 seconds including host suspension. Ten probes exceeded 20 seconds. The harness logged eight first-attempt GET timeouts and all recovered on one retry. No job submissions were replayed. Windows recorded Modern Standby during the run. These are local HTTPS measurements across an interrupted workload. They do not establish an uninterrupted service latency guarantee.

| Held-out metric | Earlier yellow | Retest yellow | Earlier green | Retest green |
| --- | ---: | ---: | ---: | ---: |
| Minority precision | 11.86% | 11.47% | 5.48% | 5.71% |
| Minority recall | 13.60% | 14.66% | 20.43% | 21.53% |
| Fixed-origin hourly demand R² | 0.9716 | 0.9716 | 0.9254 | 0.9279 |
| Rolling 336-hour RMSE | 408.82 | 408.82 | 180.01 | 182.01 |

The dual run used validation recall floors of 0.142 and 0.212 respectively. Validation selected 128 and 96 rounds. The thresholds were frozen for the test split. Classification then refit on all 12,345,481 labeled yellow trips and 11,598,224 green trips. The scores describe the held-out evaluation models, not the all-row refits.

**Final yellow operating point.** After seeing the yellow precision loss, we removed the extra recall margin and ran the complete yellow classification workflow again with a 0.136 validation minimum, matching the earlier recall to two decimal places in percent. On the same 2,469,479 test rows, precision reached **13.02%**, recall **13.94%** and F1 **0.1347**. The single job ran under three accounts polling for 884 active seconds. All 6,326 probes succeeded without retries, with p95 of 31 ms and maximum of 620 ms. The benchmark now uses 0.136 for yellow and 0.212 for green. These are explicit benchmark inputs. The application keeps the existing F2 rule when no recall floor is supplied. Both classifiers still miss most minority cases and generate many false alarms.

The harness removed temporary uploads and project copies on exit. Both source CSVs and all 12 downloaded Parquet files were deleted after the final run.

The green demand model normalized each of the last four weeks by its mean and scaled the average hourly profile to the latest week. The yellow model retained the seasonal median. Green single-origin error improved while rolling error rose slightly. On the separate 78-month IBM test, in-memory R² moved from −0.4933 to −0.4430 and the large-file score from 0.0006 to 0.0036. These IBM results still show little predictive value.

An earlier attempt used categorical hours, which hurt precision on both fleets. It also lost one notebook to a timeout across a host pause. The retest used ordered hours. The same holdouts have informed development across attempts. Random trip splits can share the same hours across partitions. Validate on a new period before deployment.

## Earlier two-fleet benchmark

The second dataset used the same TLC archive's green taxi records for January through August 2016. Filtering by each file's pickup month produced 11,598,224 records in a 1,223,841,136-byte CSV. The 2023 yellow and 2016 green files are distinct trip populations from the same city.

Six accounts uploaded their files in 53.06 seconds. Two HTTPS workers ran classification, event forecasting, regression, clustering, anomaly detection, descriptive analysis and streaming regression on each dataset. All 14 jobs completed. The final run recorded 2,018 active seconds and 2,118.11 wall seconds from submission through archive verification. Of 28,353 authenticated account probes, none failed or required a retry. The p95 was 172 ms and the maximum was 550 ms. Peak sampled worker and child RSS was 4,831 MiB. These are local account-read latencies, not training times.

The harness checked account isolation, notebook executions, summaries, model downloads, report metrics, event counts, forecast lengths, and full-source assignment counts. The two regression archives contained 45 members each. Both archived CSVs matched their respective inputs by SHA-256. Temporary uploads and run directories, both converted CSVs and all 12 Parquet downloads were deleted.

The first attempt stopped after eight jobs when a connection closed. The next completed all jobs but six account checks timed out, preventing the archive check. The final harness records a single retry for interrupted reads and verifies archives independently of probe failures. Job submissions are never retried. The cause of the earlier timeouts was not established.

| Held-out measurement | Yellow | Green |
|---|---:|---:|
| Store and forward recall | 13.60% | 20.43% |
| Precision | 11.86% | 5.48% |
| F1 | 0.1267 | 0.0865 |
| F2 | 0.1321 | 0.1322 |
| Classifier refit rows | 12,345,481 | 11,598,224 |
| Fare regression R² | 0.9623 | 0.8949 |
| Hourly demand, eight-week mean R² | 0.9711 | 0.8939 |
| Selected forecast, fixed-origin R² | 0.9716 | 0.9254 |
| Fixed-origin RMSE | 424.5696 | 221.7041 |
| Rolling RMSE, 336-hour blocks | 408.8234 | 180.0054 |

The forecast reference repeats the mean of the last eight complete weeks before each test boundary. The selected models used an eight-week median for yellow and a recency-weighted four-week profile for green. Single-origin scores cover the last 576 and 1,171 hours respectively. The two 336-hour future exports have no known outcomes. The selected models were chosen using training and validation data.

On the same yellow partition as the earlier soak, recall increased by 4.33 percentage points while precision fell from 42.68% to 11.86% and F1 fell from 0.1523 to 0.1267. These classifiers miss most positives and generate many false alarms. During development an earlier attempt allowed thresholds retaining 70% of peak validation F1. After observing the precision loss, we tightened this to 80%, added a 96-round checkpoint and included elapsed time for paired timestamps. These holdouts have been inspected across iterations. Validate on a new period before deployment and exclude inputs unavailable at prediction time.

On the same 78-month IBM holdout, long-range calendar shrinkage moved R² from −0.0293 to 0.0006 and RMSE from 10.9489 to 10.7882 on the large-file path. The in-memory forecaster moved from −0.8690 to −0.4933. Neither result establishes useful forecasting skill.

## Earlier full-data training and two-hour soak

Six separate accounts uploaded the same CSV concurrently in 103.38 seconds. Two local HTTPS workers processed seven initial jobs, followed by two more every ten active minutes. All 29 jobs completed. The timer recorded 7,200 active seconds. Wall time from job submission through ZIP verification was 7,945.67 seconds, including a host pause. The harness caps the time counted per monitoring loop at five seconds. This was a local test with a pause, not a continuous public-network benchmark.

There were 68,931 successful authenticated account probes, zero reported errors and a 63 ms p95 for account reads. Peak sampled combined worker and child RSS during polling was 4,695.4 MiB. The harness verified account isolation, notebook validation and reports for all jobs, checked model downloads and metrics for supervised jobs and verified the final 45-member, 356,789,664-byte archive against the raw CSV using SHA-256.

| Model | Train | Validation | Independent test | Excluded targets | Deployment refit |
|---|---:|---:|---:|---:|---:|
| Taxi fare LightGBM | 8,238,173 | 1,899,103 | 2,535,074 | 0 | 12,672,350 |
| Store and forward flag LightGBM | 8,025,901 | 1,850,101 | 2,469,479 | 326,869 | 12,345,481 |

The 12,000-row preview was used for profiling. The fare test scored RMSE 3.5079, MAE 0.8164 and R² 0.9623. Fare components can act as proxies, so these results do not establish pre-trip prediction quality. Clustering and anomaly detection used incremental fitting and each exported 12,672,350 assignments. Streaming regression scored RMSE 9.5989. The hourly event forecast retained SeasonalMean, scoring RMSE 409.8126 over two rolling blocks of up to 336 hours.

Rare-class F1 improved from 0.1405 to 0.1523 on the same split after increasing bin resolution and changing the initial score. Precision reached 42.68% and recall 9.27%. Accuracy of 99.38% fell below the majority share of 99.40%. The warning remains justified. The older sample-only F1 of 0.0113 came from a different split.

The first soak stopped after 17 jobs because the test TLS certificate expired after one hour. The rerun used an eight-hour disposable certificate. Both runs' data, the source Parquet files and converted CSV were removed.

## Earlier sample-based multi-user run

Three accounts uploaded separate copies concurrently in 41.86 seconds. Two local HTTPS workers shared the queue. All seven jobs completed. From job submission through archive verification the test lasted 523.58 seconds. It recorded 3,533 successful authenticated account probes across both workers with 156 ms p95 latency and zero probe errors. This measures account reads during training. The workers ran at most two jobs simultaneously. Sequential polling observed three running statuses in one sweep when a job changed over. Peak sampled combined child RSS during job polling was 1,043.9 MiB. Sampling excluded uploads and archive creation.

| Workflow | Seconds from submission including queue | Result |
|---|---:|---|
| Store and forward flag | 63.5 | GaussianNB F1 0.0113, accuracy 17.54% against a 99.4% majority share. Warning triggered. Unsuitable for use. |
| Fare regression | 71.1 | Gradient boosting RMSE 3.4490. Other fare components may encode the outcome. This checks pipeline execution only. |
| Hourly demand | 112.7 | 336 future hours exported. Two rolling blocks scored RMSE 409.8126 versus 2,651.9786 for persistence. Fixed-origin R² 0.9711. |
| Clustering | 360.4 | Verified 12,672,350 KMeans assignments |
| Descriptive | 404.8 | Verified scan metadata and report |
| Streaming fare regression | 449.1 | Quadratic regression RMSE 9.5989 |
| Anomaly detection | 477.2 | Verified 12,672,350 Isolation Forest assignments |

General jobs scanned all 12,672,350 rows and retained 12,000 for analysis before cleaning and splitting. Clustering and anomaly detection made a second pass for full coverage. The two specialized workflows used the full source. The test checked cross-account access denial, all seven notebook validations and summaries, model downloads and metric consistency for the four supervised jobs, and a 68-member regression archive of 361,536,862 bytes. The archived raw CSV matched the source SHA-256. Temporary storage, the CSV and all four downloaded files were removed.

Two earlier attempts were incomplete. One mixed worker code versions during development and failed the assignment jobs. Another exceeded the 30-minute deadline after a long monitoring gap. The successful repeat ran separately from the test suite. This single-host run does not measure capacity behind a public proxy or during a multi-hour soak.

## Earlier two-job benchmark

Two local HTTPS API processes shared one SQLite queue. A disposable account uploaded the file once and started both pipelines concurrently. The client polled both results and alternated authenticated account requests every 200 ms plus response time. Times below exclude server startup and ZIP compression. The memory measure is the maximum sampled sum of resident memory for the server processes and their children. Shared pages can be counted twice. This is a short two-job benchmark on a 16 GB machine.

| Measurement | First run | Final run |
|---|---:|---:|
| Upload | 18.31 s | 25.38 s |
| Regression completion from launch | 50.06 s | 45.80 s |
| Forecast completion from launch | 52.75 s | 50.09 s |
| Peak sampled process RSS | 718.8 MiB | 727.8 MiB |
| Authenticated probes | 221 | 208 |
| Failed probes | 0 | 0 |
| Account request p95 | 32 ms | 47 ms |

The final test checked both notebook validations, matched report and API metrics, downloaded both winning models, checked the residual plot and 24 exported future rows, and retrieved the regression ZIP. It contained 20 files and occupied 355,941,806 bytes. SHA-256 of the only archived raw CSV matched the original. Both runs removed their temporary uploads, snapshots and archives on exit. The four downloaded source files and converted CSV were removed after verification.

## Per-trip regression

The target was `fare_amount` given recorded `trip_distance` and `passenger_count`. This is a retrospective fit. Actual trip distance is generally unavailable before pickup. Source order was preserved without sorting the rows within each month or removing repeated records. All 12,672,350 rows had finite targets. The split was 8,237,028 training, 1,900,852 validation and 2,534,470 test observations.

Arrow reads the requested columns in bounded batches. The first training batch (up to 32,768 rows) determines input medians and clipping thresholds. The algorithm accumulates QR factorizations for linear and quadratic least squares. Every eligible training row contributes. Quadratic features are limited to eight input columns, and the linear fit accepts up to 32. Scoring uses all validation rows for selection and all test rows for the winner. The scatter plot uses an evenly spaced sample only. Repeated observations and nonrepresentative initial batches can bias these estimates.

Quadratic regression won both runs with **RMSE 9.5989, MAE 3.4335 and R² 0.7418**. Each model includes its preprocessing. Pass a numeric matrix in the feature order recorded in `06_Models/model_metadata.json`. The streaming workflow exports calibration and split metadata instead of duplicating full cleaned and encoded tables. The quality score measures completeness of selected numeric cells only.

## Demand forecasting

All trips contributed to 2,880 hourly pickup counts. The original timestamps are local clock labels without offsets. They were binned as written, including a zero for any missing hour. Production feeds should supply offset-aware timestamps and distinguish missing telemetry from genuine zero events. Training used 1,872 hours, validation 432 and testing 576. The validation winner was a seasonal mean over recent weekly cycles. The comparison calendar regressor was selected on validation data and refit on the same pre-test observations.

| Test protocol | RMSE in trips per hour |
|---|---:|
| Single origin, last observed level | 2,522.9535 |
| Single origin, Extra Trees calendar control | 491.7978 |
| Single origin, seasonal history | 428.2846 |
| 24 successive 24-hour forecasts, last observed level | 2,897.9519 |
| 24 successive 24-hour forecasts, seasonal history | 412.2500 |

Single-origin seasonal RMSE was 12.9% below the calendar control. Test R² was 0.9711. The rolling evaluation reveals each block of actual counts only after predicting it. It evaluates a different operating schedule. The subsequent 24 future predictions have no known outcomes in this dataset.

## Earlier long-range verification

On the same 390 monthly IBM observations, 12-step rolling validation selected LocalLevel. Beyond the validated block it now fades toward the calendar regressor selected on validation. On the 78-month single-origin test, RMSE moved from 19.6992 to 14.7537, a 25.1% reduction. R² remained negative at −0.8690. The standalone calendar model scored 13.5637. Across seven rolling blocks RMSE was unchanged at 13.5647 versus 14.0436 for persistence.

A separate test forced the full-data path on shuffled IBM Parquet. It profiled 300 months and refit on all 390. After validation selection the calendar model was retrained through the test boundary. On the 78-month holdout, RMSE was 10.9489 versus 19.8502 for persistence. R² was still slightly negative at −0.0293. The 480 future predictions were finite and dated after the last observation. Their actual outcomes are unknown.

## Reproduce

Use Python 3.11 with project requirements and development extras. Reserve 20 GiB of free disk space. Put the four monthly files named `yellow_tripdata_2023-01.parquet` through `yellow_tripdata_2023-04.parquet` into a fresh disposable directory. The source URL pattern is `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-MM.parquet`.

```sh
python -m aads.scripts.prepare_tlc /path/to/disposable-directory
python -m aads.scripts.load_test /path/to/disposable-directory/trips.csv
python -m aads.scripts.sustained /path/to/disposable-directory/trips.csv
python -m aads.scripts.sustained /path/to/disposable-directory/trips.csv --soak
python -m aads.scripts.sustained /path/to/disposable-directory/trips.csv --classification-only
python -m aads.scripts.prepare_tlc /path/to/disposable-directory --green
python -m aads.scripts.sustained /path/to/disposable-directory/trips.csv --green
```

For the last two commands, also place `green_tripdata_2016-01.parquet` through `green_tripdata_2016-08.parquet` in the disposable directory using the same TLC URL pattern. Reserve at least 65 GiB free for the optional six-user soak or 40 GiB for the two-fleet test, including temporary files and all raw snapshots. The load test manages temporary certificates, database, uploads and outputs. It leaves caller-supplied source data alone. The separate upload-boundary test uses synthetic files and does not contribute to the measurements above.
