import os
import pandas as pd
import s3fs
import streamlit as st

BUCKET = os.getenv("MINIO_BUCKET", "datalake-vocal")
ENDPOINT = os.getenv("MINIO_ENDPOINT", "http://localhost:9000")
ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "admin")
SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "password")


def _fs():
    return s3fs.S3FileSystem(
        key=ACCESS_KEY,
        secret=SECRET_KEY,
        client_kwargs={"endpoint_url": ENDPOINT, "region_name": "us-east-1"},
        config_kwargs={"s3": {"addressing_style": "path"}},
    )


@st.cache_data(ttl=25, show_spinner=False)
def read_parquet(rel_path: str) -> pd.DataFrame:
    fs = _fs()
    base = f"{BUCKET}/{rel_path.strip('/')}"
    try:
        files = [f for f in fs.find(base) if f.endswith(".parquet")]
    except Exception:
        return pd.DataFrame()
    if not files:
        return pd.DataFrame()
    frames = []
    for f in files:
        try:
            frames.append(pd.read_parquet(f, filesystem=fs))
        except Exception:
            pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()