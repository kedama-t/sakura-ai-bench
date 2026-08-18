from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st

from app.database import Database


def _parse_json(value: str | None):
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


st.set_page_config(page_title="LLM Call Monitor", layout="wide")
st.title("LLM Call Monitor")

database_path = os.getenv("DATABASE_PATH", "./data/llm_calls.sqlite3")
database = Database(database_path)

with st.sidebar:
    st.header("Filter")
    all_base_urls = ["すべて"] + database.base_urls()
    selected_base_url = st.selectbox("Base URL", all_base_urls)
    selected_status = st.selectbox("Status", ["すべて", "成功", "エラー"])
    limit = st.slider("表示件数", min_value=10, max_value=500, value=100, step=10)
    if st.button("再読み込み"):
        st.rerun()

base_url_filter = None if selected_base_url == "すべて" else selected_base_url
status_filter = {"すべて": None, "成功": "success", "エラー": "error"}[selected_status]
records = database.list_calls(
    limit=limit,
    base_url=base_url_filter,
    status=status_filter,
)
stats = database.stats()

metric_columns = st.columns(6)
metric_columns[0].metric("Calls", f"{stats['calls']:,}")
metric_columns[1].metric("Errors", f"{stats['errors']:,}")
metric_columns[2].metric("Avg latency", f"{stats['average_latency_ms']:.1f} ms")
metric_columns[3].metric("Input tokens", f"{stats['input_tokens']:,}")
metric_columns[4].metric("Output tokens", f"{stats['output_tokens']:,}")
metric_columns[5].metric("Total tokens", f"{stats['total_tokens']:,}")

if records:
    frame = pd.DataFrame(records)
    frame["result"] = frame["success"].map({1: "OK", 0: "ERROR"})
    chart_data = frame[["created_at", "latency_ms"]].copy()
    chart_data["created_at"] = pd.to_datetime(chart_data["created_at"], utc=True)
    chart_data = chart_data.set_index("created_at").sort_index()
    st.subheader("Response time")
    st.line_chart(chart_data.rename(columns={"latency_ms": "Latency (ms)"}))

    st.subheader("Requests")
    table_columns = [
        "created_at",
        "result",
        "model",
        "base_url",
        "latency_ms",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "status_code",
    ]
    st.dataframe(
        frame[table_columns].rename(
            columns={
                "created_at": "日時",
                "result": "結果",
                "model": "モデル",
                "base_url": "Base URL",
                "latency_ms": "応答時間(ms)",
                "input_tokens": "入力Token",
                "output_tokens": "出力Token",
                "reasoning_tokens": "Reasoning Token",
                "status_code": "HTTP",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Details")
    for record in records:
        status_icon = "OK" if record["success"] else "ERROR"
        label = f"{status_icon} | {record['created_at']} | {record['model'] or '-'} | {record['latency_ms']:.1f} ms"
        with st.expander(label):
            columns = st.columns(3)
            columns[0].write(f"**Request ID**  \n`{record['request_id']}`")
            columns[1].write(f"**Base URL**  \n`{record['base_url']}`")
            columns[2].write(f"**HTTP status**  \n`{record['status_code']}`")
            if record["error"]:
                st.error(record["error"])
            st.write("**Reasoning**")
            st.code(record["reasoning"] or "(none)", language="text")
            detail_columns = st.columns(2)
            with detail_columns[0]:
                st.write("**Input**")
                st.json(_parse_json(record["input_json"]))
            with detail_columns[1]:
                st.write("**Output**")
                st.json(_parse_json(record["output_json"]))
else:
    st.info("まだ呼び出し記録がありません。FastAPIへリクエストを送るとここに表示されます。")
