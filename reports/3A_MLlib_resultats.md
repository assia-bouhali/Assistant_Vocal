# 3A – MLlib : classification de l'intention

> **État des résultats.** Les chiffres ci-dessous viennent d'un protocole sans fuite de données appliqué aux fichiers
> MASSIVE (la vraie table Silver n'était pas disponible). Ils sont à **régénérer sur la vraie table Silver** : voir §8.

## 1. Objectif et données

Prédire l'intention d'une commande vocale (`text` → `true_intent`) parmi **60 intentions**
(MASSIVE, français `fr-FR` et arabe `ar-SA`), à partir de la table Silver
`s3a://datalake-vocal/silver/commandes` (lecture batch).

## 2. Pipeline MLlib

| Étape | Choix |
|---|---|
| Nettoyage (dans le pipeline) | minuscules, suppression de la ponctuation, suppression des diacritiques arabes, normalisation des alef/ya |
| Tokenisation | `RegexTokenizer` sur les espaces |
| Représentation | unigrammes + bigrammes → `CountVectorizer` (30 000 termes) → `IDF` |
| Modèle | `LogisticRegression` multinomiale, `regParam = 0,003`, 100 itérations, classes pondérées, `standardization = False` |
| Sortie | `IndexToString` → colonne `predicted_intent` |

Points d'attention :
- **Nettoyage Unicode** : en Java `\w` est ASCII ; une regex naïve découperait les mots arabes et français accentués.
  On utilise `\p{L}` / `\p{N}`.
- Le nettoyage étant **dans** le modèle, le job Structured Streaming peut lui envoyer du texte brut.
- Le modèle n'a pas d'étape « label » : il fonctionne sur un flux sans colonne cible.

## 3. Protocole d'évaluation (sans fuite de données)

Une note n'a de sens que si le modèle n'a **jamais vu** les phrases sur lesquelles on le teste.

- **Entraînement** : MASSIVE train + validation, soit 25 607 phrases distinctes.
- **Test** : 5 854 phrases distinctes du test MASSIVE, jamais vues pendant l'entraînement.
- MASSIVE répète lui-même quelques phrases courtes entre ses jeux (≈ 7 % des phrases du test figurent aussi dans
  train/validation) : ces phrases sont **retirées de l'entraînement** (428 phrases).
- Le découpage de Silver se fait par **hash de la phrase** (et non par ligne) : les doublons produits par le
  simulateur et par Kafka ne peuvent pas se retrouver à la fois dans train et test.

**Piège rencontré.** Le simulateur envoie les phrases du test MASSIVE : Silver = jeu de test. Entraîner sur Silver
puis évaluer sur `massive_test` donnait **93,3 %**, un score faux (80 % des phrases évaluées étaient dans
l'entraînement), alors que le vrai score sur les phrases inédites était de 68,4 % (modèle entraîné sur seulement
4 706 phrases). Le job entraîne donc sur MASSIVE train + validation (`--extra-train`) et utilise Silver comme jeu
de test ; il retire aussi automatiquement de l'évaluation toute phrase déjà vue.

## 4. Résultats

| Jeu | Langue | n | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|
| Test (phrases inédites) | toutes | 5 854 | 0,785 | 0,733 | 0,790 |
| Test (phrases inédites) | fr-FR | 2 941 | 0,816 | 0,773 | 0,821 |
| Test (phrases inédites) | ar-SA | 2 913 | 0,753 | 0,695 | 0,759 |

Références indicatives (notebook d'exploration, scikit-learn, protocole différent) : régression logistique
76,1 % (validation) ; Linear SVM 78,8 % / 0,729 de macro-F1 (test). Le modèle MLlib est au même niveau, avec un
traitement distribué. Le notebook `06_mllib_intent_classification.ipynb` reproduit cette démarche pas à pas sur les
découpages officiels de MASSIVE.

## 5. Choix d'hyperparamètres

Comparaisons **relatives** faites pendant le développement (60 itérations, vocabulaire de 20 000 termes, test
MASSIVE brut, avant le retrait des phrases communes aux jeux ; seules les différences entre lignes comptent) :

| Variante | Accuracy |
|---|---:|
| Valeurs par défaut MLlib (`standardization=True`, `regParam=1e-4`) | 0,688 |
| `standardization=False`, `regParam=1e-4` | 0,752 |
| `standardization=False`, `regParam=1e-3` | 0,770 |
| **`standardization=False`, `regParam=3e-3`** | **0,773** |
| `standardization=False`, `regParam=1e-2` | 0,758 |
| `regParam=3e-3` sans pondération des classes | 0,766 |

La standardisation par défaut de MLlib amplifie les n-grammes rares d'un TF-IDF creux : la désactiver apporte
≈ +6 points. La pondération des classes aide légèrement (de 8 à 1 620 exemples par intention).

## 6. Analyse des erreurs

- **Arabe moins bien classé que le français** (≈ 75 % contre ≈ 82 %) : commandes plus courtes (≈ 5 mots contre ≈ 8),
  dialecte et orthographe variables.
- **Intentions les plus faibles** (F1) : `general_quirky` (0,48), `email_addcontact` (0,58), `transport_query` (0,61),
  `transport_traffic` (0,63). **Les mieux reconnues** : `transport_taxi` (0,94), `qa_currency` (0,93),
  `email_query` (0,93), `iot_coffee` (0,92).
- **Intentions IoT (cœur du projet) : résultats inégaux**, en moyenne proches du reste (F1 moyen des 9 intentions
  `iot_*` = 0,73, comme l'ensemble des intentions). `iot_coffee` (0,92) et `iot_cleaning` (0,91) sont très bien
  reconnues, mais les intentions de lumière (`iot_hue_lightdim`, `lightup`, `lightchange`, `lightoff` : F1 de 0,71 à
  0,79) se confondent souvent entre elles ; `iot_hue_lighton` n'a que 6 exemples de test, son F1 (0,21) est peu
  fiable. C'est la principale piste d'amélioration pour un projet centré sur les objets connectés.

## 7. Sorties sur MinIO

- Modèle : `s3a://datalake-vocal/ml/intent_model` (réutilisé par Structured Streaming)
- Prédictions : `s3a://datalake-vocal/ml/predictions` (`predicted_intent`, `confidence`, `correct`, `split`)
- Métriques : `s3a://datalake-vocal/ml/metrics/{summary,per_class}`

## 8. À refaire sur la vraie table Silver

1. Lancer `--check` (voir `jobs/README_MLLIB.md`) : il affiche le chevauchement entre Silver et MASSIVE.
2. Lancer le job complet avec `--extra-train massive_train.parquet,massive_validation.parquet` (et
   `--test-fraction 1.0` si Silver ne contient que des phrases du test MASSIVE), avec `--report-dir`.
3. Reporter les chiffres de `mllib_metrics.json` dans le tableau du §4 et mettre à jour §6 si besoin.

## 9. Pistes d'amélioration

n-grammes de caractères (utile pour l'arabe dialectal et pour distinguer les intentions de lumière), davantage
d'exemples pour les intentions IoT rares, recherche d'hyperparamètres plus large (`--tune`), entraînement final
sur toutes les données une fois le modèle validé.
