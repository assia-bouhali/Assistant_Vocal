"""Job Gold : Silver -> indicateurs (Parquet) pour le dashboard.

Tables produites dans s3a://datalake-vocal/gold/ (recalculées à chaque exécution) :
  kpis, intents_par_langue, activite_horaire, par_appareil, qualite_rejets

Lancement : spark-submit /opt/jobs/gold.py
"""
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

# ---------------------------------------------------------------- chemins
LAKE = "s3a://datalake-vocal"
SILVER = f"{LAKE}/silver/commandes"
REJETS = f"{LAKE}/silver/rejets"
GOLD = f"{LAKE}/gold"


# ---------------------------------------------------------------- lecture
def sans_colonnes_hudi(df):
    """Supprime les colonnes techniques _hoodie_*."""
    return df.drop(*[c for c in df.columns if c.startswith("_hoodie")])


def lire_silver(spark):
    commandes = (sans_colonnes_hudi(spark.read.format("hudi").load(SILVER))
                 # Domaine de l'intention : "iot_hue_lightoff" -> "iot"
                 .withColumn("scenario", F.split("true_intent", "_")[0])
                 # Latence passerelle en millisecondes
                 .withColumn("latence_ms",
                             (F.col("gateway_received_at").cast("double")
                              - F.col("event_ts").cast("double")) * 1000)
                 .cache())
    rejets = sans_colonnes_hudi(spark.read.format("hudi").load(REJETS)).cache()
    return commandes, rejets


# ---------------------------------------------------------------- indicateurs
def calculer_kpis(commandes, nb_rejets):
    return (commandes.agg(
                F.count("*").alias("nb_commandes"),
                F.countDistinct("device_id").alias("nb_appareils"),
                F.countDistinct("user_id").alias("nb_utilisateurs"),
                F.countDistinct("true_intent").alias("nb_intentions"),
                F.round(F.avg("text_length"), 1).alias("longueur_moyenne_texte"),
                F.round(F.avg("latence_ms"), 1).alias("latence_moyenne_ms"),
                F.min("event_ts").alias("premiere_commande"),
                F.max("event_ts").alias("derniere_commande"))
            .withColumn("nb_rejets", F.lit(nb_rejets))
            .withColumn("taux_rejet_pct",
                        F.round(100 * F.col("nb_rejets")
                                / (F.col("nb_rejets") + F.col("nb_commandes")), 2))
            .withColumn("calcule_le", F.current_timestamp()))


def calculer_intents_par_langue(commandes, top=10):
    par_langue = Window.partitionBy("locale")
    classement = par_langue.orderBy(F.desc("nb_commandes"))
    return (commandes
            .groupBy("locale", "scenario", "true_intent")
            .agg(F.count("*").alias("nb_commandes"))
            .withColumn("pct", F.round(100 * F.col("nb_commandes")
                                       / F.sum("nb_commandes").over(par_langue), 2))
            .withColumn("rang", F.row_number().over(classement))
            .filter(F.col("rang") <= top))


def calculer_activite_horaire(commandes):
    return (commandes
            .groupBy("event_date", "event_hour", "locale")
            .agg(F.count("*").alias("nb_commandes"),
                 F.countDistinct("device_id").alias("nb_appareils_actifs")))


def calculer_par_appareil(commandes, rejets):
    rejets_appareil = (rejets.groupBy("device_type", "room")
                       .agg(F.count("*").alias("nb_rejets")))
    return (commandes
            .groupBy("device_type", "room")
            .agg(F.count("*").alias("nb_commandes"),
                 F.countDistinct("device_id").alias("nb_appareils"),
                 F.countDistinct("user_id").alias("nb_utilisateurs"),
                 F.round(F.avg("text_length"), 1).alias("longueur_moyenne_texte"))
            .join(rejets_appareil, ["device_type", "room"], "left")
            .fillna({"nb_rejets": 0})
            .withColumn("taux_rejet_pct",
                        F.round(100 * F.col("nb_rejets")
                                / (F.col("nb_rejets") + F.col("nb_commandes")), 2)))


def calculer_qualite_rejets(rejets, nb_rejets):
    return (rejets
            .groupBy("type_erreur", "champ", "device_type")
            .agg(F.count("*").alias("nb_rejets"))
            .withColumn("pct", F.round(100 * F.col("nb_rejets") / F.lit(nb_rejets), 2)))


# ---------------------------------------------------------------- publication
def publier(tables):
    for nom, df in tables.items():
        df.coalesce(1).write.mode("overwrite").parquet(f"{GOLD}/{nom}")
        print(f"[gold] {nom} : {df.count()} lignes", flush=True)


# ---------------------------------------------------------------- main
def main():
    spark = SparkSession.builder.appName("job_gold").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    commandes, rejets = lire_silver(spark)
    nb_rejets = rejets.count()

    publier({
        "kpis": calculer_kpis(commandes, nb_rejets),
        "intents_par_langue": calculer_intents_par_langue(commandes),
        "activite_horaire": calculer_activite_horaire(commandes),
        "par_appareil": calculer_par_appareil(commandes, rejets),
        "qualite_rejets": calculer_qualite_rejets(rejets, nb_rejets),
    })
    spark.stop()


if __name__ == "__main__":
    main()