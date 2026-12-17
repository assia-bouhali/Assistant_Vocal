import pandas as pd
import streamlit as st

from utils.minio_reader import read_parquet

st.set_page_config(
    page_title="ISSE-14 · Commandes vocales",
    page_icon="🎙️",
    layout="wide",
)
st.title("ISSE-14 — Analyse des commandes vocales")
st.caption("Dashboard Streamlit — Gold, Streaming (3B) et ML (3A) lus depuis MinIO")

TIME_CANDIDATES = [
    "debut", "window_start", "window_start_time", "start", "event_ts",
    "timestamp", "minute", "ts", "time", "date", "event_date",
]


def numeric_cols(df, exclude=()):
    return [c for c in df.select_dtypes(include="number").columns if c not in exclude]


def get_time_col(df):
    if df.empty:
        return None
    for c in list(df.columns):
        if c in ("window", "fenetre", "window_struct") and df[c].dtype == object:
            sample = df[c].dropna().iloc[0] if len(df[c].dropna()) else None
            if isinstance(sample, dict) and "start" in sample:
                df["_time"] = pd.to_datetime(
                    df[c].apply(lambda x: x.get("start") if isinstance(x, dict) else None),
                    errors="coerce",
                )
                return "_time"
    for c in TIME_CANDIDATES:
        if c in df.columns:
            s = pd.to_datetime(df[c], errors="coerce")
            if s.notna().any():
                df["_time"] = s
                return "_time"
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return c
    return None


def aggregate_by_time(df, tcol, cols):
    g = df.dropna(subset=[tcol]).groupby(tcol)
    out = pd.DataFrame(index=g.size().index)
    for c in cols:
        low = c.lower()
        if any(k in low for k in ("latence", "moyenne", "avg", "mean", "confiance", "confidence")):
            out[c] = g[c].mean()
        else:
            out[c] = g[c].sum()
    return out.sort_index().tail(240)


def show_time_chart(df, title, y_cols=None, max_rows=30):
    st.markdown(f"**{title}**")
    if df.empty:
        st.info("Pas encore de données.")
        return
    d = df.copy()
    tcol = get_time_col(d)
    if tcol is None:
        st.dataframe(d.tail(max_rows), use_container_width=True)
        return
    y = y_cols or numeric_cols(d, exclude=(tcol,))
    y = [c for c in y if c in d.columns]
    if not y:
        st.dataframe(d.tail(max_rows), use_container_width=True)
        return
    agg = aggregate_by_time(d, tcol, y)
    if not agg.empty:
        st.line_chart(agg)
    st.dataframe(d.tail(max_rows), use_container_width=True)


@st.fragment(run_every="30s")
def streaming_live():
    st.caption("Rafraîchissement automatique toutes les 30 s depuis MinIO")

    act = read_parquet("streaming/activite_minute")
    if act.empty:
        st.info("`streaming/activite_minute` vide (en attente du job 3B).")
    else:
        if "locale" in act.columns:
            locales = ["Toutes"] + sorted(act["locale"].dropna().astype(str).unique().tolist())
            choix = st.selectbox("Filtrer la langue (streaming)", locales, key="stream_locale")
            if choix != "Toutes":
                act = act[act["locale"].astype(str) == choix]
        show_time_chart(act, "Activité par minute")

    rej = read_parquet("streaming/rejets_minute")
    st.markdown("**Rejets par minute**")
    if rej.empty:
        st.info("`streaming/rejets_minute` vide.")
    else:
        alert_col = next((c for c in rej.columns if "alerte" in c.lower()), None)
        if alert_col:
            mask = rej[alert_col].astype(str).str.lower().isin(["true", "1", "yes"])
            if mask.any():
                st.error(f"⚠️ Alerte : {int(mask.sum())} minute(s) avec taux de rejet > 5 %")
            else:
                st.success("Aucune alerte (> 5 %) sur les données chargées.")
        show_time_chart(rej, "Taux de rejet par minute")

    intent = read_parquet("streaming/intentions_5min")
    st.markdown("**Top intentions — fenêtre glissante 5 min**")
    if intent.empty:
        st.info("`streaming/intentions_5min` vide.")
    else:
        ic = next((c for c in ["predicted_intent", "intent", "intention", "true_intent"] if c in intent.columns), None)
        nc = next((c for c in ["nb_commandes", "count", "nb", "total"] if c in intent.columns), None)
        if ic and nc:
            top = intent.groupby(ic)[nc].sum().sort_values(ascending=False).head(15)
            st.bar_chart(top)
        st.dataframe(intent.tail(30), use_container_width=True)

    pred = read_parquet("streaming/predictions")
    st.markdown("**Prédictions temps réel**")
    if pred.empty:
        st.info("`streaming/predictions` vide.")
    else:
        st.dataframe(pred.tail(30), use_container_width=True)


def ml_section():
    st.subheader("Métriques du modèle (3A)")
    # Le job ML écrit ml/metrics/summary (par langue) et ml/metrics/per_class (par intention)
    mlm = read_parquet("ml/metrics/summary")
    if mlm.empty:
        st.info("`ml/metrics/summary` est vide (lancer le DAG `isse14_ml_hebdo`).")
    else:
        test = mlm[mlm["dataset"] == "silver_test"] if "dataset" in mlm.columns else mlm
        if test.empty:
            test = mlm
        cols = st.columns(max(len(test), 1))
        for col, (_, r) in zip(cols, test.sort_values("language").iterrows()):
            label = "Toutes langues" if r["language"] == "ALL" else r["language"]
            col.metric(f"Accuracy {label}", f"{float(r['accuracy']):.2%}",
                       help=f"macro-F1 = {float(r['macro_f1']):.3f}")
        st.dataframe(mlm, use_container_width=True)

    st.subheader("Prédictions sur le jeu de test (3A)")
    # Seulement les commandes de test : les lignes d'entraînement fausseraient l'accuracy
    mlp = read_parquet("ml/predictions/split=test")
    if mlp.empty:
        st.info("`ml/predictions` est vide.")
    else:
        st.dataframe(mlp.tail(50), use_container_width=True)
        if {"true_intent", "predicted_intent"}.issubset(mlp.columns):
            top = mlp["true_intent"].value_counts().head(10).index
            sub = mlp[mlp["true_intent"].isin(top) & mlp["predicted_intent"].isin(top)]
            if not sub.empty:
                st.markdown("**Matrice de confusion (Top 10 intentions)**")
                st.dataframe(pd.crosstab(sub["true_intent"], sub["predicted_intent"]), use_container_width=True)


tabs = st.tabs(["Vue d'ensemble", "Intentions", "Appareils", "Rejets", "Streaming (3B)", "ML (3A)"])

with tabs[0]:
    kpis = read_parquet("gold/kpis")
    if kpis.empty:
        st.warning("`gold/kpis` est vide. Lance le DAG `isse14_pipeline`.")
    else:
        r = kpis.iloc[-1]
        c1, c2, c3 = st.columns(3)
        c1.metric("Commandes", int(r.get("nb_commandes", 0)))
        c2.metric("Appareils", int(r.get("nb_appareils", 0)))
        c3.metric("Utilisateurs", int(r.get("nb_utilisateurs", 0)))
        c4, c5, c6 = st.columns(3)
        c4.metric("Intentions", int(r.get("nb_intentions", 0)))
        c5.metric("Latence moy. (ms)", round(float(r.get("latence_moyenne_ms", 0)), 1))
        c6.metric("Taux de rejet", f"{float(r.get('taux_rejet_pct', 0)):.2f} %")
        if "calcule_le" in kpis.columns:
            st.caption(f"Dernière mise à jour de Gold : {r['calcule_le']}")

        st.subheader("Activité horaire")
        act = read_parquet("gold/activite_horaire")
        if not act.empty:
            act["_time"] = (
                pd.to_datetime(act["event_date"].astype(str))
                + pd.to_timedelta(act["event_hour"].astype(int), unit="h")
            )
            pivot = (
                act.groupby(["_time", "locale"])["nb_commandes"]
                .sum()
                .unstack(fill_value=0)
                .sort_index()
            )
            st.line_chart(pivot)
            st.dataframe(act.tail(30), use_container_width=True)
        else:
            st.info("`gold/activite_horaire` est vide.")

with tabs[1]:
    intents = read_parquet("gold/intents_par_langue")
    if intents.empty:
        st.info("`gold/intents_par_langue` est vide.")
    else:
        choix = st.selectbox("Langue", ["Toutes"] + sorted(intents["locale"].dropna().astype(str).unique().tolist()))
        df = intents if choix == "Toutes" else intents[intents["locale"].astype(str) == choix]
        chart = (
            df.sort_values("nb_commandes", ascending=False)
            .head(15)
            .set_index("true_intent")["nb_commandes"]
        )
        st.bar_chart(chart)
        st.dataframe(df.sort_values("nb_commandes", ascending=False), use_container_width=True)

with tabs[2]:
    par = read_parquet("gold/par_appareil")
    if par.empty:
        st.info("`gold/par_appareil` est vide.")
    else:
        par["label"] = par["device_type"].astype(str) + " · " + par["room"].astype(str)
        chart = (
            par.sort_values("nb_commandes", ascending=False)
            .head(20)
            .set_index("label")["nb_commandes"]
        )
        st.bar_chart(chart)
        st.dataframe(par.sort_values("nb_commandes", ascending=False), use_container_width=True)

with tabs[3]:
    q = read_parquet("gold/qualite_rejets")
    if q.empty:
        st.info("`gold/qualite_rejets` est vide.")
    else:
        q["label"] = q["type_erreur"].astype(str) + " / " + q["champ"].astype(str) + " / " + q["device_type"].astype(str)
        chart = (
            q.sort_values("nb_rejets", ascending=False)
            .head(20)
            .set_index("label")["nb_rejets"]
        )
        st.bar_chart(chart)
        st.dataframe(q.sort_values("nb_rejets", ascending=False), use_container_width=True)

with tabs[4]:
    streaming_live()

with tabs[5]:
    ml_section()