# 3A – MLlib: intent classification

| File | Purpose |
|---|---|
| `jobs/train_intent_classifier.py` | The job (mounted at `/opt/jobs`). Reads Silver, trains, evaluates, writes to MinIO |
| `notebooks/06_mllib_intent_classification.ipynb` | Same pipeline step by step, on the MASSIVE files (run it once and save it with its outputs) |
| `reports/3A_MLlib_resultats.md` | French results section for the group report |

The model is TF-IDF (unigrams + bigrams) + multinomial logistic regression. Text cleaning is **inside**
the saved model, so raw text can be sent to it.

## Run it: three steps

The Hudi, S3A and MinIO settings are already in the Spark image and in `conf/spark-defaults.conf`:
no `--packages` and no extra `--conf` are needed. The MASSIVE files are in `/opt/spark-data/processed`.

```powershell
# 1) CHECK: reads Silver, prints the overlap with MASSIVE, tests write + read on MinIO. No training.
docker exec vocal_spark_master spark-submit --conf spark.log.level=WARN /opt/jobs/train_intent_classifier.py --check --extra-train /opt/spark-data/processed/massive_train.parquet,/opt/spark-data/processed/massive_validation.parquet --massive-test /opt/spark-data/processed/massive_test.parquet

# 2) QUICK TRIAL: 2,000 random Silver rows, 10 iterations (about a minute)
docker exec vocal_spark_master spark-submit --conf spark.log.level=WARN /opt/jobs/train_intent_classifier.py --limit 2000 --max-iter 10 --vocab-size 5000 --extra-train /opt/spark-data/processed/massive_train.parquet,/opt/spark-data/processed/massive_validation.parquet --test-fraction 1.0

# 3) FULL RUN (also run every week by the Airflow DAG isse14_ml_hebdo)
docker exec vocal_spark_master spark-submit --conf spark.log.level=WARN /opt/jobs/train_intent_classifier.py --extra-train /opt/spark-data/processed/massive_train.parquet,/opt/spark-data/processed/massive_validation.parquet --test-fraction 1.0 --report-dir /opt/spark-data/reports
```

`--test-fraction 1.0` is needed because the simulator sends the MASSIVE **test** sentences:
the model learns from MASSIVE train + validation, and the whole Silver table is the test set.

What to look for: in step 1, the line `Chevauchement Silver / --massive-test` and the final
`Ecriture + relecture OK`. In every step, the line `S3A : endpoint=... | access key=...` shows which MinIO
settings are really used (the secret is never printed).

## Avoiding data leakage (important)

A score is only meaningful if the model has **never seen** the sentences it is tested on.

| What Silver contains | How to run |
|---|---|
| MASSIVE **test** sentences (the simulator reads `massive_test.parquet`) | `--extra-train <train>,<validation> --test-fraction 1.0`: the model learns only from MASSIVE train + validation, and all of Silver is the test set |
| MASSIVE **train** sentences | Defaults (80/20 split of Silver). `--extra-train` is optional |
| Not sure | Run `--check`: it prints the overlap percentage |

Built-in protections: the split is by sentence (not by row), so Kafka duplicates never straddle train and test;
`--extra-train` sentences that appear in the Silver test set are removed from training; sentences of
`--massive-test` that were seen in training are removed from that evaluation (a warning says how many).

## MinIO credentials

Nothing is forced. Without options, the job uses the S3A settings of the cluster (`spark-defaults.conf`).
To set them explicitly, use environment variables (`MINIO_ENDPOINT`, `MINIO_ROOT_USER` / `MINIO_ACCESS_KEY`,
`MINIO_ROOT_PASSWORD` / `MINIO_SECRET_KEY`) or the `--minio-endpoint`, `--minio-access-key`,
`--minio-secret-key` options. Both keys must be given together.

## Assumptions about the Silver table

Columns `text`, `true_intent`, `language` (the job also accepts `command`, `intent`, `locale`).
Optional columns kept in the predictions: `device_id`, `device_type`, `room`, `timestamp`, `event_time`,
`gateway_received_at`. Different names: `--text-col`, `--label-col`, `--lang-col`. Default path
`s3a://datalake-vocal/silver/commandes`, format `hudi` (`--silver-path`, `--silver-format`).

## Outputs (under `s3a://datalake-vocal/ml/` by default)

`intent_model` (the model), `predictions` (all Silver rows, with `predicted_intent`, `confidence`,
`correct`, `split`), `metrics/summary` and `metrics/per_class` (per language and per intent).

## For the streaming job

```python
model = PipelineModel.load("s3a://datalake-vocal/ml/intent_model")
scored = (model.transform(stream.withColumnRenamed("command", "text"))   # needs a column named `text`
          .withColumn("confidence", F.array_max(vector_to_array("probability"))))
```

Output column: `predicted_intent`. Select only the columns you need (the model adds intermediate ones).
A running stream does not reload the model: restart it after retraining.

## What was tested, and what was not

Tested (Spark 3.5.3, local mode, plain Parquet instead of Hudi): the full job; the leakage guards (a Silver
made of MASSIVE test sentences gave a fake 93% when evaluated the old way, and an honest 78.5% with the
protocol above); credential handling in four scenarios; `--check`, `--limit`, `--tune`; a Structured
Streaming query using the saved model; the notebook in a simulated container layout (`/opt/jobs`,
`/opt/spark-data`).

**Not tested:** reading a real Hudi 0.15.0 table, writing to the real MinIO, and `spark-submit` inside
your Spark image. Step 1 (`--check`) is designed to reveal such problems quickly.
