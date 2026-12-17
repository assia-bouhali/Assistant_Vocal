"""Job Bronze : Kafka -> MinIO (Parquet brut + métadonnées Kafka).

Lit les deux topics avec Structured Streaming (trigger availableNow) :
seuls les nouveaux messages sont lus grâce au checkpoint (pas de doublon).

Lancement : spark-submit /opt/jobs/bronze.py
"""
import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

LAKE = "s3a://datalake-vocal"
KAFKA = os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092")
TOPICS = ["commandes_vocales", "commandes_rejetees"]


def kafka_vers_bronze(spark, topic):
    flux = (spark.readStream.format("kafka")
            .option("kafka.bootstrap.servers", KAFKA)
            .option("subscribe", topic)
            .option("startingOffsets", "earliest")
            .option("failOnDataLoss", "false")
            .load())

    bronze = (flux.select(
                  F.col("key").cast("string").alias("kafka_key"),
                  F.col("value").cast("string").alias("raw_json"),
                  F.col("topic"),
                  F.col("partition").alias("kafka_partition"),
                  F.col("offset").alias("kafka_offset"),
                  F.col("timestamp").alias("kafka_ts"))
              .withColumn("ingestion_ts", F.current_timestamp())
              .withColumn("ingest_date", F.to_date("ingestion_ts")))

    requete = (bronze.writeStream
               .format("parquet")
               .option("path", f"{LAKE}/bronze/{topic}")
               .option("checkpointLocation", f"{LAKE}/_checkpoints/bronze_{topic}")
               .partitionBy("ingest_date")
               .trigger(availableNow=True)
               .start())
    requete.awaitTermination()

    # Nombre de messages lus pendant cette exécution
    lignes = sum(p.get("numInputRows", 0) for p in requete.recentProgress)
    print(f"[bronze] {topic} : {lignes} nouveaux messages", flush=True)


def main():
    spark = SparkSession.builder.appName("job_bronze").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    for topic in TOPICS:
        kafka_vers_bronze(spark, topic)
    spark.stop()


if __name__ == "__main__":
    main()