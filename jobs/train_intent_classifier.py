#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
3A - MLlib : classification de l'intention (text -> true_intent)

Lit la table Silver des commandes (batch), entraine un pipeline
    nettoyage -> Tokenizer -> (uni+bi)grammes -> TF-IDF -> regression logistique multiclasse
evalue le modele (global + par langue) puis ecrit sur MinIO :
    - le modele complet (PipelineModel, pret pour Structured Streaming)
    - les predictions (avec colonne `split` train/test)
    - les metriques (resume par langue + rapport par intention)

Exemple (dans le conteneur Spark, voir README_MLLIB.md) :
    spark-submit /opt/jobs/train_intent_classifier.py --check          # 1) verifications
    spark-submit /opt/jobs/train_intent_classifier.py --limit 2000 --max-iter 10   # 2) essai rapide
    spark-submit /opt/jobs/train_intent_classifier.py --extra-train <massive_train>,<massive_validation>

Identifiants MinIO : on NE force RIEN par defaut. Si --minio-* / variables d'environnement
(MINIO_ENDPOINT, MINIO_ACCESS_KEY|MINIO_ROOT_USER, MINIO_SECRET_KEY|MINIO_ROOT_PASSWORD) sont
absents, la config S3A du cluster (spark-defaults.conf) s'applique telle quelle.
Autres variables : SILVER_PATH, SILVER_FORMAT, MODEL_PATH, PREDICTIONS_PATH, METRICS_PATH
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import (
    CountVectorizer,
    IDF,
    IndexToString,
    NGram,
    RegexTokenizer,
    SQLTransformer,
    StringIndexer,
)
from pyspark.ml.functions import vector_to_array
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
from pyspark.sql import SparkSession, functions as F

# --------------------------------------------------------------------------
# Noms de colonnes : on accepte plusieurs variantes dans la table Silver
# --------------------------------------------------------------------------
TEXT_CANDIDATES = ["text", "command", "utt"]
# NB : les fichiers MASSIVE ont une colonne numerique `intent` ET le texte `intent_name` :
# on prefere donc intent_name. Les messages Kafka, eux, mettent le texte dans `intent`.
LABEL_CANDIDATES = ["true_intent", "intent_name", "intent"]
LANG_CANDIDATES = ["language", "locale", "lang"]

# Colonnes "metier" gardees telles quelles dans le fichier de predictions
PASSTHROUGH_CANDIDATES = [
    "device_id", "device_type", "room",
    "timestamp", "event_time", "event_ts", "gateway_received_at",
]


# --------------------------------------------------------------------------
# Nettoyage du texte (execute DANS le pipeline => meme traitement en streaming)
# --------------------------------------------------------------------------
# Diacritiques arabes (harakat) + tatweel : on les supprime sans couper le mot
AR_DIACRITICS = "[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]"
# Normalisation des variantes de alef / ya (arabe)
AR_SRC = "\u0622\u0623\u0625\u0649"   # آ أ إ ى
AR_DST = "\u0627\u0627\u0627\u064A"   # ا ا ا ي

# NB : en Java, \w est ASCII par defaut -> il casserait l'arabe et les accents.
# On utilise donc les classes Unicode \p{L} (lettres) et \p{N} (chiffres).
# Les antislashs sont doubles car la requete passe par le parseur SQL de Spark.
CLEAN_SQL = (
    "SELECT *, trim(regexp_replace("
    "regexp_replace("
    "translate("
    "regexp_replace(lower(text), '" + AR_DIACRITICS + "', ''), "
    "'" + AR_SRC + "', '" + AR_DST + "'), "
    "'[^\\\\p{L}\\\\p{N}]+', ' '), "
    "'\\\\s+', ' ')) AS text_clean FROM __THIS__"
)


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="MLlib - classification d'intention")
    env = os.environ.get

    p.add_argument("--silver-path", default=env("SILVER_PATH", "s3a://datalake-vocal/silver/commandes"))
    p.add_argument("--silver-format", default=env("SILVER_FORMAT", "hudi"),
                   help="hudi (defaut) | parquet | delta ...")
    p.add_argument("--model-path", default=env("MODEL_PATH", "s3a://datalake-vocal/ml/intent_model"))
    p.add_argument("--predictions-path", default=env("PREDICTIONS_PATH", "s3a://datalake-vocal/ml/predictions"))
    p.add_argument("--metrics-path", default=env("METRICS_PATH", "s3a://datalake-vocal/ml/metrics"))
    p.add_argument("--report-dir", default=None,
                   help="Dossier LOCAL optionnel pour ecrire metrics.json (pour le rapport)")

    # Pas de valeur par defaut : sans option ni variable, la config S3A du cluster est utilisee.
    p.add_argument("--minio-endpoint", default=env("MINIO_ENDPOINT"),
                   help="ex. http://minio:9000 (optionnel)")
    p.add_argument("--minio-access-key",
                   default=env("MINIO_ACCESS_KEY") or env("MINIO_ROOT_USER") or env("AWS_ACCESS_KEY_ID"))
    p.add_argument("--minio-secret-key",
                   default=env("MINIO_SECRET_KEY") or env("MINIO_ROOT_PASSWORD") or env("AWS_SECRET_ACCESS_KEY"))

    p.add_argument("--text-col", default="text")
    p.add_argument("--label-col", default="true_intent")
    p.add_argument("--lang-col", default="language")

    p.add_argument("--massive-test", default=None,
                   help="Parquet MASSIVE officiel (colonnes utt, locale, intent_name) pour une "
                        "evaluation supplementaire. Les phrases deja vues a l'entrainement en sont "
                        "retirees automatiquement (pas de fuite de donnees)")
    p.add_argument("--extra-train", default=None,
                   help="Parquet(s) MASSIVE, separes par des virgules, ajoutes a l'ENTRAINEMENT "
                        "uniquement (ex. massive_train.parquet,massive_validation.parquet). "
                        "Les phrases presentes dans le test Silver en sont retirees")
    p.add_argument("--check", action="store_true",
                   help="Verifie Silver, le chevauchement avec MASSIVE et l'ecriture MinIO, puis s'arrete")
    p.add_argument("--limit", type=int, default=None,
                   help="Ne lit que N lignes de Silver (essai rapide)")

    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--vocab-size", type=int, default=30000)
    p.add_argument("--no-bigrams", action="store_true", help="unigrammes seulement")
    p.add_argument("--no-class-weights", action="store_true", help="desactive la ponderation des classes")
    p.add_argument("--reg-param", type=float, default=3e-3)
    p.add_argument("--max-iter", type=int, default=100)
    p.add_argument("--tune", action="store_true",
                   help="cherche le meilleur regParam (TrainValidationSplit)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# --------------------------------------------------------------------------
# Spark
# --------------------------------------------------------------------------
def build_spark(args):
    b = (SparkSession.builder.appName("vocal-mllib-intent")
         .config("spark.sql.session.timeZone", "UTC"))

    # S3A / MinIO : on ne configure que ce qui est fourni explicitement.
    if args.minio_endpoint:
        b = (b.config("spark.hadoop.fs.s3a.endpoint", args.minio_endpoint)
             .config("spark.hadoop.fs.s3a.path.style.access", "true")
             .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
             .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem"))
    if args.minio_access_key and args.minio_secret_key:
        b = (b.config("spark.hadoop.fs.s3a.access.key", args.minio_access_key)
             .config("spark.hadoop.fs.s3a.secret.key", args.minio_secret_key))
    elif args.minio_access_key or args.minio_secret_key:
        log("ATTENTION : une seule des deux cles MinIO est fournie, elles sont ignorees.")

    if args.silver_format.lower() == "hudi":
        # NB : avec spark-submit ces deux reglages "statiques" doivent etre passes en --conf
        # (comme pour le job Bronze -> Silver) ; ici ils ne servent que si on lance avec python.
        b = (
            b.config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
            .config("spark.sql.extensions", "org.apache.spark.sql.hudi.HoodieSparkSessionExtension")
        )
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    conf = spark.sparkContext.getConf()
    ep = conf.get("spark.hadoop.fs.s3a.endpoint", None)
    ak = conf.get("spark.hadoop.fs.s3a.access.key", None)
    explicit = bool(args.minio_endpoint or (args.minio_access_key and args.minio_secret_key))
    src = "options/variables d'environnement" if explicit else "config du cluster (spark-defaults)"
    log(f"S3A : endpoint={ep or 'non defini'} | access key={ak or 'non definie'} | source : {src}")
    return spark


# --------------------------------------------------------------------------
# Lecture + preparation
# --------------------------------------------------------------------------
def pick(df, wanted, candidates, what):
    for c in [wanted] + [x for x in candidates if x != wanted]:
        if c in df.columns:
            return c
    raise ValueError(
        f"Colonne {what} introuvable dans Silver. Colonnes dispo : {df.columns}. "
        f"Utilise --text-col / --label-col / --lang-col."
    )


def standardize(df, args):
    """Renomme les colonnes en text / true_intent / language et garde le reste utile."""
    t = pick(df, args.text_col, TEXT_CANDIDATES, "texte")
    y = pick(df, args.label_col, LABEL_CANDIDATES, "intention")
    l = pick(df, args.lang_col, LANG_CANDIDATES, "langue")
    log(f"Colonnes utilisees : texte='{t}', intention='{y}', langue='{l}'")

    keep = [c for c in PASSTHROUGH_CANDIDATES if c in df.columns and c not in (t, y, l)]
    out = df.select(
        F.col(t).cast("string").alias("text"),
        F.col(y).cast("string").alias("true_intent"),
        F.col(l).cast("string").alias("language"),
        *[F.col(c) for c in keep],
    )
    return out, keep


def build_stages(args):
    """Etapes de preparation des features (communes entrainement / streaming)."""
    clean = SQLTransformer(statement=CLEAN_SQL)
    tokenizer = RegexTokenizer(inputCol="text_clean", outputCol="tokens",
                               pattern="\\s+", gaps=True, minTokenLength=1)
    stages = [clean, tokenizer]
    terms_col = "tokens"
    if not args.no_bigrams:
        stages.append(NGram(n=2, inputCol="tokens", outputCol="bigrams"))
        stages.append(SQLTransformer(
            statement="SELECT *, concat(tokens, bigrams) AS terms FROM __THIS__"))
        terms_col = "terms"
    cv = CountVectorizer(inputCol=terms_col, outputCol="tf",
                         vocabSize=args.vocab_size, minDF=1.0)
    idf = IDF(inputCol="tf", outputCol="features")
    stages += [cv, idf]
    return stages


def clean_and_filter(df):
    """Applique le nettoyage du pipeline et retire les lignes inutilisables."""
    df = SQLTransformer(statement=CLEAN_SQL).transform(df)
    return df.where(F.col("text_clean").isNotNull() & (F.length("text_clean") > 0)
                    & F.col("true_intent").isNotNull() & F.col("language").isNotNull())


def load_labelled(spark, paths_csv, args):
    """Lit un ou plusieurs parquet MASSIVE (utt/intent_name/locale ou text/true_intent/language)."""
    parts = []
    for path in [x.strip() for x in paths_csv.split(",") if x.strip()]:
        d, _ = standardize(spark.read.parquet(path), args)
        parts.append(d.select("text", "true_intent", "language"))
    out = parts[0]
    for d in parts[1:]:
        out = out.unionByName(d)
    return clean_and_filter(out)


def run_check(spark, args, df, total):
    """Mode --check : verifie Silver, le risque de fuite et l'ecriture MinIO, sans entrainer."""
    print("\n================ CHECK ================", flush=True)
    dedup_cols = ["text_clean", "language", "true_intent"]
    distinct = df.dropDuplicates(dedup_cols).count()
    log(f"Lignes Silver valides : {total} | phrases distinctes (apres nettoyage) : {distinct}")
    log(f"Intentions distinctes : {df.select('true_intent').distinct().count()}")
    df.groupBy("language").count().show()

    sil = df.select("text_clean").distinct()
    for flag, paths in [("--extra-train", args.extra_train), ("--massive-test", args.massive_test)]:
        if not paths:
            continue
        other = load_labelled(spark, paths, args).select("text_clean").distinct()
        ov = sil.join(other, "text_clean").count()
        pct = ov / distinct if distinct else 0.0
        log(f"Chevauchement Silver / {flag} : {ov} phrases sur {distinct} ({pct:.0%})")
        if flag == "--massive-test" and pct > 0.5:
            log("  -> Silver contient surtout des phrases du test MASSIVE : ne PAS entrainer dessus puis "
                "evaluer sur --massive-test. Utiliser --extra-train avec massive_train / validation.")
        if flag == "--extra-train" and pct > 0.5:
            log("  -> Silver contient surtout des phrases de l'entrainement MASSIVE : le test Silver sera "
                "peu informatif.")

    probe = f"{args.metrics_path.rstrip('/')}/_check"
    log(f"Test d'ecriture/relecture : {probe}")
    spark.createDataFrame([("ok", datetime.now(timezone.utc).isoformat())], ["status", "ts"]) \
        .coalesce(1).write.mode("overwrite").parquet(probe)
    n_back = spark.read.parquet(probe).count()
    log(f"Ecriture + relecture OK ({n_back} ligne). Aucun entrainement lance (mode --check).")
    print("=======================================\n", flush=True)


# --------------------------------------------------------------------------
# Metriques (precision / rappel / F1 par classe, macro + weighted)
# --------------------------------------------------------------------------
def classification_metrics(pred_df, label="true_intent", pred="predicted_intent"):
    n = pred_df.count()
    if n == 0:
        return None
    tp = {r[0]: r[1] for r in pred_df.where(F.col(label) == F.col(pred))
          .groupBy(label).count().collect()}
    support = {r[0]: r[1] for r in pred_df.groupBy(label).count().collect()}
    predicted = {r[0]: r[1] for r in pred_df.groupBy(pred).count().collect()}

    classes = sorted(set(support) | set(predicted))
    rows, f1s, weighted = [], [], 0.0
    for c in classes:
        t = tp.get(c, 0)
        prec = t / predicted[c] if predicted.get(c) else 0.0
        rec = t / support[c] if support.get(c) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        s = support.get(c, 0)
        rows.append({"intent": c, "precision": prec, "recall": rec, "f1": f1, "support": s})
        f1s.append(f1)
        weighted += f1 * s
    return {
        "n": n,
        "accuracy": sum(tp.values()) / n,
        "macro_f1": sum(f1s) / len(f1s),
        "weighted_f1": weighted / n,
        "per_class": rows,
    }


def evaluate_dataset(name, pred_df, collected_summary, collected_per_class):
    """Evalue globalement puis par langue ; remplit les listes de resultats."""
    langs = [r[0] for r in pred_df.select("language").distinct().collect()]
    for lang in ["ALL"] + sorted(l for l in langs if l is not None):
        sub = pred_df if lang == "ALL" else pred_df.where(F.col("language") == lang)
        m = classification_metrics(sub)
        if m is None:
            continue
        collected_summary.append({
            "dataset": name, "language": lang, "n": m["n"],
            "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
        })
        for r in m["per_class"]:
            collected_per_class.append({"dataset": name, "language": lang, **r})


def add_prediction_columns(df):
    """Ajoute confidence + correct a un DataFrame transforme par le pipeline."""
    return (
        df.withColumn("confidence", F.array_max(vector_to_array("probability")))
        .withColumn("correct", F.col("predicted_intent") == F.col("true_intent"))
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    args = parse_args()
    t0 = time.time()
    spark = build_spark(args)

    # 1. Lecture Silver ------------------------------------------------------
    log(f"Lecture Silver : {args.silver_path} (format={args.silver_format})")
    raw = spark.read.format(args.silver_format).load(args.silver_path)
    if args.limit:
        raw = raw.orderBy(F.rand(args.seed)).limit(args.limit)     # echantillon aleatoire (pas les N premieres)
        log(f"--limit : echantillon aleatoire de {args.limit} lignes de Silver")
    df, passthrough = standardize(raw, args)

    # Nettoyage via la meme etape que dans le pipeline
    df = clean_and_filter(df).cache()
    total = df.count()
    if total == 0:
        log("ERREUR : la table Silver est vide (ou toutes les lignes sont invalides).")
        sys.exit(1)
    log(f"{total} commandes valides dans Silver")

    if args.check:
        run_check(spark, args, df, total)
        spark.stop()
        return

    # 2. Split train / test deterministe sur le TEXTE -----------------------
    # La simulation rejoue les memes phrases (echantillonnage avec remise) et Kafka
    # peut dupliquer des messages : on decoupe donc par hash du texte nettoye, pour
    # qu'une meme phrase ne soit jamais a la fois dans train et test (pas de fuite).
    cut = int(round(args.test_fraction * 100))
    df = df.withColumn(
        "split",
        F.when(F.pmod(F.xxhash64("text_clean"), F.lit(100)) < cut, "test").otherwise("train"),
    )

    # Entrainement / evaluation sur phrases DISTINCTES
    # (dedoublonnage sur le texte NETTOYE ; text_clean est recalcule par le pipeline)
    dedup_cols = ["text_clean", "language", "true_intent"]
    train_c = (df.where("split = 'train'").dropDuplicates(dedup_cols)
               .select("text", "text_clean", "language", "true_intent"))
    test = (df.where("split = 'test'").dropDuplicates(dedup_cols)
            .select("text", "language", "true_intent"))
    n_silver_train, n_test = train_c.count(), test.count()

    # Donnees d'entrainement supplementaires (ex. MASSIVE train + validation).
    # On en retire toute phrase presente dans le test Silver : jamais de fuite vers le test.
    n_extra = 0
    if args.extra_train:
        test_keys = df.where("split = 'test'").select("text_clean").distinct()
        extra_all = load_labelled(spark, args.extra_train, args).dropDuplicates(dedup_cols)
        extra = extra_all.join(test_keys, "text_clean", "left_anti")
        n_extra = extra.count()
        removed = extra_all.count() - n_extra
        log(f"--extra-train : {n_extra} phrases ajoutees a l'entrainement "
            f"({removed} retirees car presentes dans le test Silver)")
        train_c = (train_c.unionByName(extra.select("text", "text_clean", "language", "true_intent"))
                   .dropDuplicates(dedup_cols))

    train = train_c.select("text", "language", "true_intent")
    train_keys = train_c.select("text_clean").distinct()
    n_train = train.count()
    log(f"Phrases distinctes -> train={n_train} (dont Silver={n_silver_train}, supplementaires={n_extra})  test={n_test}")
    if n_train == 0 or n_test == 0:
        log("ERREUR : train ou test vide, pas assez de donnees distinctes "
            "(ajouter --extra-train ou baisser --test-fraction).")
        sys.exit(1)

    # 3. Index des labels (vocabulaire des intentions) ----------------------
    # Vocabulaire = intentions de l'entrainement (Silver + supplementaire) ET du test.
    # (Si on l'apprenait sur Silver seul, une intention absente de Silver mais presente dans
    # --extra-train recevrait un numero inconnu de IndexToString -> "Unseen index".)
    all_labels = train.select("true_intent").union(test.select("true_intent"))
    indexer_model = StringIndexer(inputCol="true_intent", outputCol="label",
                                  handleInvalid="error").fit(all_labels)
    labels = indexer_model.labels
    log(f"{len(labels)} intentions detectees")

    # 4. Ponderation des classes (compense le desequilibre) -----------------
    if args.no_class_weights:
        train_w = train.withColumn("weight", F.lit(1.0))
    else:
        k = train.select("true_intent").distinct().count()
        counts = train.groupBy("true_intent").agg(F.count("*").alias("cls_n"))
        train_w = (train.join(counts, "true_intent")
                   .withColumn("weight", F.lit(float(n_train)) / (F.lit(float(k)) * F.col("cls_n")))
                   .drop("cls_n"))

    # 5. Features (nettoyage -> tokens -> n-grammes -> TF-IDF) ----------------
    log("Construction des features TF-IDF ...")
    feat_model = Pipeline(stages=build_stages(args)).fit(train_w)
    train_feat = indexer_model.transform(feat_model.transform(train_w)).cache()
    vocab_size = len(feat_model.stages[-2].vocabulary)
    log(f"Vocabulaire : {vocab_size} termes")

    # 6. Regression logistique multiclasse ----------------------------------
    lr_kwargs = dict(
        featuresCol="features", labelCol="label", family="multinomial",
        maxIter=args.max_iter, regParam=args.reg_param, elasticNetParam=0.0,
        # TF-IDF est deja une echelle pertinente : standardiser amplifie les n-grammes
        # rares et degrade nettement la precision (mesure : ~69% -> ~77%).
        standardization=False,
    )
    if not args.no_class_weights:
        lr_kwargs["weightCol"] = "weight"
    lr = LogisticRegression(**lr_kwargs)

    best_reg = args.reg_param
    if args.tune:
        log("Recherche du meilleur regParam (TrainValidationSplit) ...")
        grid = (ParamGridBuilder().addGrid(lr.regParam, [3e-4, 1e-3, 3e-3, 1e-2]).build())
        tvs = TrainValidationSplit(
            estimator=lr, estimatorParamMaps=grid, trainRatio=0.8, seed=args.seed,
            evaluator=MulticlassClassificationEvaluator(metricName="f1"),
        )
        tvs_model = tvs.fit(train_feat)
        for params, score in zip(grid, tvs_model.validationMetrics):
            log(f"   regParam={params[lr.regParam]:g}  f1={score:.4f}")
        best_reg = tvs_model.bestModel.getRegParam()
        log(f"Meilleur regParam = {best_reg:g}")

    log(f"Entrainement LogisticRegression (regParam={best_reg:g}, maxIter={args.max_iter}) ...")
    lr_model = lr.copy({lr.regParam: best_reg}).fit(train_feat)
    log(f"Entrainement termine ({lr_model.summary.totalIterations} iterations)")

    # 7. Modele d'inference : features + LR + retour au nom de l'intention ---
    # (pas de StringIndexer sur la cible => utilisable sur un flux sans label)
    to_label = IndexToString(inputCol="prediction", outputCol="predicted_intent", labels=labels)
    model = PipelineModel(stages=list(feat_model.stages) + [lr_model, to_label])

    # 8. Evaluation ------------------------------------------------------------
    log("Evaluation ...")
    summary, per_class = [], []

    test_pred = add_prediction_columns(model.transform(test))
    evaluate_dataset("silver_test", test_pred, summary, per_class)

    if args.massive_test:
        ext_all = load_labelled(spark, args.massive_test, args).dropDuplicates(dedup_cols)
        ext = ext_all.join(train_keys, "text_clean", "left_anti")      # phrases jamais vues seulement
        n_ext_all, n_ext = ext_all.count(), ext.count()
        if n_ext_all - n_ext > 0:
            log(f"ATTENTION : {n_ext_all - n_ext} phrases sur {n_ext_all} de --massive-test sont deja dans "
                f"l'entrainement : retirees de cette evaluation (sinon le score serait faux).")
        if n_ext == 0:
            log("Aucune phrase inedite dans --massive-test : evaluation massive_test ignoree.")
        else:
            ext_pred = add_prediction_columns(model.transform(ext.select("text", "language", "true_intent")))
            evaluate_dataset("massive_test", ext_pred, summary, per_class)

    run_ts = datetime.now(timezone.utc).isoformat()
    for r in summary:
        r["run_ts"] = run_ts
        r["model_path"] = args.model_path

    print("\n================ RESULTATS ================", flush=True)
    print(f"{'dataset':<14}{'langue':<8}{'n':>7}{'accuracy':>10}{'macro_f1':>10}{'weighted_f1':>13}", flush=True)
    for r in summary:
        print(f"{r['dataset']:<14}{r['language']:<8}{r['n']:>7}"
              f"{r['accuracy']:>10.4f}{r['macro_f1']:>10.4f}{r['weighted_f1']:>13.4f}", flush=True)
    print("===========================================\n", flush=True)

    # 9. Ecriture sur MinIO ----------------------------------------------------
    log(f"Sauvegarde du modele -> {args.model_path}")
    model.write().overwrite().save(args.model_path)

    log(f"Predictions sur tout Silver -> {args.predictions_path}")
    all_pred = add_prediction_columns(model.transform(df.drop("text_clean")))
    out_cols = (passthrough + ["text", "language", "true_intent", "predicted_intent",
                               "confidence", "correct", "split"])
    (all_pred.select(*out_cols).write.mode("overwrite")
     .partitionBy("split").parquet(args.predictions_path))

    log(f"Metriques -> {args.metrics_path}")
    spark.createDataFrame(summary).coalesce(1).write.mode("overwrite") \
        .parquet(f"{args.metrics_path.rstrip('/')}/summary")
    spark.createDataFrame(per_class).coalesce(1).write.mode("overwrite") \
        .parquet(f"{args.metrics_path.rstrip('/')}/per_class")

    if args.report_dir:
        os.makedirs(args.report_dir, exist_ok=True)
        path = os.path.join(args.report_dir, "mllib_metrics.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "per_class": per_class,
                       "params": {"regParam": best_reg, "maxIter": args.max_iter,
                                  "vocab_size": vocab_size, "bigrams": not args.no_bigrams,
                                  "class_weights": not args.no_class_weights,
                                  "n_train": n_train, "n_test": n_test,
                                  "n_extra_train": n_extra}},
                      f, ensure_ascii=False, indent=2)
        log(f"Rapport JSON local : {path}")

    log(f"Termine en {time.time() - t0:.0f}s")
    spark.stop()


if __name__ == "__main__":
    main()
