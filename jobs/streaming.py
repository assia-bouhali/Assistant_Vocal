"""Job Streaming (etudiante 3B) : Kafka -> indicateurs temps reel -> MinIO.

Quatre requetes en continu (chacune avec son checkpoint) :
  1. predictions      : chaque commande + intention predite par le modele MLlib
  2. activite_minute  : commandes par minute, langue, type d'appareil, piece + latence moyenne
  3. intentions_5min  : top des intentions sur une fenetre glissante (5 min, pas de 1 min)
  4. rejets_minute    : taux de rejet par minute + alerte si > 5 %

Prerequis : le modele existe (train_intent_classifier.py).
Lancement : spark-submit /opt/jobs/streaming.py        (arret : Ctrl+C)
"""
import os

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType

LAKE = "s3a://datalake-vocal"
KAFKA = os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092")
TOPIC_COMMANDES = "commandes_vocales"
TOPIC_REJETS = "commandes_rejetees"
MODELE = os.environ.get("MODEL_PATH", f"{LAKE}/ml/intent_model")
SORTIE = f"{LAKE}/streaming"
CHECKPOINTS = f"{LAKE}/_checkpoints"
SEUIL_ALERTE = 0.05          # alerte si plus de 5 % de rejets dans la minute
WATERMARK = "2 minutes"      # retard maximal tolere pour un message
TRIGGER = os.environ.get("TRIGGER", "15 seconds")   # frequence des micro-lots

# Meme schema que jobs/silver.py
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
COLONNES_SORTIE = ["command_id", "device_id", "device_type", "room", "user_id", "locale",
                   "text", "event_ts", "gateway_received_at", "true_intent"]


def parser(flux):
    """Messages Kafka (value = JSON) -> commandes valides, une colonne par champ."""
    return (flux.select(F.from_json(F.col("value").cast("string"), SCHEMA).alias("m"))
            .select("m.*")
            .withColumn("event_ts", F.to_timestamp("event_ts"))
            .withColumn("gateway_received_at", F.to_timestamp("gateway_received_at"))
            .withColumn("text", F.trim("text"))
            .filter(F.col("text").isNotNull() & F.col("event_ts").isNotNull()))


def parser_rejets(flux):
    """Messages du topic des rejets -> motif et date du rejet."""
    return (flux.select(F.from_json(F.col("value").cast("string"), SCHEMA_REJET).alias("r"))
            .select(F.col("r.rejection_reason").alias("motif"),
                    F.to_timestamp("r.rejected_at").alias("rejected_at"))
            .filter(F.col("rejected_at").isNotNull()))


def classer(commandes, modele):
    """Applique le pipeline MLlib : ajoute predicted_intent et confidence."""
    return (modele.transform(commandes)
            .withColumn("confidence", F.array_max(vector_to_array("probability")))
            .withColumn("event_date", F.to_date("event_ts"))
            .select(*COLONNES_SORTIE, "predicted_intent", "confidence", "event_date"))


def activite_minute(commandes):
    """Par minute, langue, type d'appareil et piece : volume + latence moyenne (secondes)."""
    latence = F.col("gateway_received_at").cast("double") - F.col("event_ts").cast("double")
    return (commandes
            .withWatermark("event_ts", WATERMARK)
            .groupBy(F.window("event_ts", "1 minute"), "locale", "device_type", "room")
            .agg(F.count("*").alias("nb_commandes"),
                 F.round(F.avg(latence), 3).alias("latence_moyenne_s"))
            .select(F.col("window.start").alias("debut"), F.col("window.end").alias("fin"),
                    "locale", "device_type", "room", "nb_commandes", "latence_moyenne_s"))


def intentions_5min(predictions):
    """Top des intentions : fenetre de 5 minutes qui avance toutes les minutes."""
    return (predictions
            .withWatermark("event_ts", WATERMARK)
            .groupBy(F.window("event_ts", "5 minutes", "1 minute"), "predicted_intent")
            .agg(F.count("*").alias("nb_commandes"),
                 F.round(F.avg("confidence"), 3).alias("confiance_moyenne"))
            .select(F.col("window.start").alias("debut"), F.col("window.end").alias("fin"),
                    "predicted_intent", "nb_commandes", "confiance_moyenne"))


def rejets_minute(commandes, rejets):
    """Taux de rejet par minute = rejets / (valides + rejets) ; alerte au-dessus du seuil."""
    valides = commandes.select(F.col("gateway_received_at").alias("ts"),
                               F.lit(0).alias("rejete"))
    refuses = rejets.select(F.col("rejected_at").alias("ts"), F.lit(1).alias("rejete"))
    return (valides.unionByName(refuses)
            .filter(F.col("ts").isNotNull())
            .withWatermark("ts", WATERMARK)
            .groupBy(F.window("ts", "1 minute"))
            .agg(F.sum(1 - F.col("rejete")).alias("nb_valides"),
                 F.sum("rejete").alias("nb_rejets"))
            .withColumn("taux_rejet", F.round(F.col("nb_rejets") /
                                              (F.col("nb_valides") + F.col("nb_rejets")), 4))
            .withColumn("alerte", F.col("taux_rejet") > SEUIL_ALERTE)
            .select(F.col("window.start").alias("debut"), F.col("window.end").alias("fin"),
                    "nb_valides", "nb_rejets", "taux_rejet", "alerte"))


def ecrire(df, nom):
    """Ecrit le flux en Parquet (mode append) avec son propre checkpoint."""
    return (df.writeStream
            .queryName(nom)
            .format("parquet")
            .outputMode("append")
            .option("path", f"{SORTIE}/{nom}")
            .option("checkpointLocation", f"{CHECKPOINTS}/streaming_{nom}")
            .trigger(processingTime=TRIGGER)
            .start())


def lire_kafka(spark, topic):
    return (spark.readStream.format("kafka")
            .option("kafka.bootstrap.servers", KAFKA)
            .option("subscribe", topic)
            .option("startingOffsets", "latest")
            .option("failOnDataLoss", "false")
            .load())


def main():
    spark = (SparkSession.builder.appName("job_streaming")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", "2")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    modele = PipelineModel.load(MODELE)
    commandes = parser(lire_kafka(spark, TOPIC_COMMANDES))
    rejets = parser_rejets(lire_kafka(spark, TOPIC_REJETS))
    predictions = classer(commandes, modele)

    ecrire(predictions, "predictions")
    ecrire(activite_minute(commandes), "activite_minute")
    ecrire(intentions_5min(predictions), "intentions_5min")
    ecrire(rejets_minute(commandes, rejets), "rejets_minute")
    print("[streaming] 4 requetes en cours...", flush=True)
    spark.streams.awaitAnyTermination()


if __name__ == "__main__":
    main()
