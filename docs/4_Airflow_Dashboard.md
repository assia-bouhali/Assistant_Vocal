## Partie 4 : orchestration (Airflow) et tableau de bord (Streamlit)

### Fichiers
| Fichier | Rôle |
|---|---|
| `Dockerfile.airflow` | image Airflow + client Docker Python |
| `dags/spark_utils.py` | lance un job de `/opt/jobs` dans `vocal_spark_master` (`docker exec … spark-submit`) |
| `dags/dag_pipeline.py` | DAG `isse14_pipeline` : bronze → silver → gold, toutes les 15 minutes |
| `dags/dag_ml_hebdo.py` | DAG `isse14_ml_hebdo` : ré-entraînement du modèle (3A), chaque semaine |
| `dags/dag_streaming_start.py` | DAG `isse14_streaming_start` : démarre le streaming (3B) en arrière-plan, lancement manuel |
| `streamlit_app/` | tableau de bord (`app.py`, lecture MinIO dans `utils/minio_reader.py`, `Dockerfile`) |

### Airflow
- Interface : <http://localhost:8081>, utilisateur `admin`. Le mot de passe est généré au démarrage :

  ```
  docker exec vocal_airflow cat /opt/airflow/standalone_admin_password.txt
  ```

- Les DAGs sont **en pause** au départ. Une fois le bucket créé et le simulateur lancé, activer
  `isse14_pipeline`, puis lancer `isse14_ml_hebdo` (un premier entraînement) et `isse14_streaming_start`.
- Le pipeline n'exécute qu'un seul run à la fois (`max_active_runs=1`) : deux runs simultanés écriraient
  dans les mêmes tables Hudi. Les tâches sont séquentielles, car le worker Spark n'a que 2 cœurs, dont un
  est utilisé par le streaming.
- Une tâche échoue si le job Spark renvoie une erreur ; le log de la tâche contient la sortie du job
  (`[bronze] …`, `[silver] …`, `[gold] …`). Une nouvelle tentative a lieu après 2 minutes.

### Tableau de bord
Adresse : <http://localhost:8501>. Les données sont relues dans MinIO toutes les 25 secondes.

| Onglet | Source | Contenu |
|---|---|---|
| Vue d'ensemble | `gold/kpis`, `gold/activite_horaire` | commandes, appareils, utilisateurs, intentions, latence, taux de rejet, date de mise à jour ; activité par heure et par langue |
| Intentions | `gold/intents_par_langue` | top des intentions, filtre par langue |
| Appareils | `gold/par_appareil` | commandes par type d'appareil et pièce |
| Rejets | `gold/qualite_rejets` | rejets par type d'erreur, champ et appareil |
| Streaming (3B) | `streaming/*` | activité par minute, taux de rejet et alertes, top intentions sur 5 min, prédictions ; rafraîchi toutes les 30 secondes |
| ML (3A) | `ml/metrics/summary`, `ml/predictions/split=test` | accuracy par langue, prédictions de test, matrice de confusion |

Si une table n'existe pas encore, l'onglet affiche « vide » au lieu d'une erreur.
