"""Job Silver : Bronze -> tables Hudi (commandes + rejets).

- commandes_silver : upsert sur command_id, precombine event_ts, partition locale
- rejets_silver    : upsert sur rejet_id (partition-offset Kafka), partition type_erreur

Lancement : spark-submit /opt/jobs/silver.py
"""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType

# ---------------------------------------------------------------- chemins
LAKE = "s3a://datalake-vocal"
BRONZE = f"{LAKE}/bronze/commandes_vocales"
BRONZE_REJETS = f"{LAKE}/bronze/commandes_rejetees"
SILVER = f"{LAKE}/silver/commandes"
REJETS = f"{LAKE}/silver/rejets"

# ---------------------------------------------------------------- schémas
CHAMPS = ["command_id", "utt_id", "device_id", "device_type", "room", "user_id",
          "locale", "text", "event_ts", "true_intent", "source",
          "mqtt_topic", "gateway_received_at"]
SCHEMA = StructType([StructField(c, StringType()) for c in CHAMPS])

SCHEMA_REJET = StructType([
    StructField("original_message", SCHEMA),
    StructField("rejection_reason", StringType()),
    StructField("mqtt_topic", StringType()),
    StructField("rejected_at", StringType()),
])

# ---------------------------------------------------------------- options Hudi
HUDI = {
    "hoodie.table.name": "commandes_silver",
    "hoodie.datasource.write.table.type": "COPY_ON_WRITE",
    "hoodie.datasource.write.operation": "upsert",
    "hoodie.datasource.write.recordkey.field": "command_id",
    "hoodie.datasource.write.precombine.field": "event_ts",
    "hoodie.datasource.write.partitionpath.field": "locale",
    "hoodie.datasource.write.hive_style_partitioning": "true",
}

HUDI_REJETS = {
    "hoodie.table.name": "rejets_silver",
    "hoodie.datasource.write.table.type": "COPY_ON_WRITE",
    "hoodie.datasource.write.operation": "upsert",
    "hoodie.datasource.write.recordkey.field": "rejet_id",
    "hoodie.datasource.write.precombine.field": "rejected_at",
    "hoodie.datasource.write.partitionpath.field": "type_erreur",
    "hoodie.datasource.write.hive_style_partitioning": "true",
}


# ---------------------------------------------------------------- commandes
def commandes(spark):
    """Bronze commandes_vocales -> Silver commandes (parse, typage, nettoyage, upsert)."""
    silver_df = (spark.read.parquet(BRONZE)
        .select(F.from_json("raw_json", SCHEMA).alias("m"),
                "kafka_partition", "kafka_offset", "ingestion_ts")
        .select("m.*", "kafka_partition", "kafka_offset", "ingestion_ts")
        # Seulement les messages produits après la correction du simulateur
        .filter(F.col("utt_id").isNotNull())
        .withColumn("event_ts", F.to_timestamp("event_ts"))
        .withColumn("gateway_received_at", F.to_timestamp("gateway_received_at"))
        .withColumn("text", F.trim("text"))
        .withColumn("event_date", F.to_date("event_ts"))
        .withColumn("event_hour", F.hour("event_ts"))
        .withColumn("text_length", F.length("text")))

    silver_df.write.format("hudi").options(**HUDI).mode("append").save(SILVER)

    total = spark.read.format("hudi").load(SILVER).count()
    print(f"[silver] commandes : {total} lignes dans la table", flush=True)


# ---------------------------------------------------------------- rejets
def rejets(spark):
    """Bronze commandes_rejetees -> Silver rejets (motif découpé, infos appareil, upsert)."""
    rejets_df = (spark.read.parquet(BRONZE_REJETS)
        .select(F.from_json("raw_json", SCHEMA_REJET).alias("r"),
                "kafka_partition", "kafka_offset", "ingestion_ts")
        .select(
            # Clé unique : la position du message dans Kafka
            F.concat_ws("-", "kafka_partition", "kafka_offset").alias("rejet_id"),
            F.col("r.rejection_reason").alias("motif"),
            F.trim(F.split("r.rejection_reason", ":")[0]).alias("type_erreur"),
            F.trim(F.split("r.rejection_reason", ":")[1]).alias("champ"),
            F.to_timestamp("r.rejected_at").alias("rejected_at"),
            F.col("r.original_message.utt_id").alias("utt_id"),
            F.col("r.original_message.device_id").alias("device_id"),
            F.col("r.original_message.device_type").alias("device_type"),
            F.col("r.original_message.room").alias("room"),
            F.col("r.original_message.locale").alias("locale"),
            F.col("r.original_message.text").alias("text"),
            F.col("r.mqtt_topic").alias("mqtt_topic"),
            "kafka_partition", "kafka_offset", "ingestion_ts")
        # Même période que Silver commandes
        .filter(F.col("utt_id").isNotNull())
        .withColumn("rejected_date", F.to_date("rejected_at")))

    rejets_df.write.format("hudi").options(**HUDI_REJETS).mode("append").save(REJETS)

    total = spark.read.format("hudi").load(REJETS).count()
    print(f"[silver] rejets : {total} lignes dans la table", flush=True)


# ---------------------------------------------------------------- main
def main():
    spark = SparkSession.builder.appName("job_silver").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    commandes(spark)
    rejets(spark)
    spark.stop()


if __name__ == "__main__":
    main()