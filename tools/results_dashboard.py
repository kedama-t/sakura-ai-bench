"""results/ と Proxyのログを突き合わせて可視化するStreamlitダッシュボード。

results/*.jsonl には「どの index にどう答えたか」しか残らないため、入力側は
実験時と同じ手順（seed固定シャッフルとバッチの切り出し）で復元して結合する。
Proxyの SQLite があれば、実際に送ったプロンプトとreasoning全文も突き合わせる。
"""

from __future__ import annotations

import json
import math
import random
import re
import sqlite3
import sys
from datetime import timedelta
from html import unescape
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench_structured import SYSTEM_PROMPT, build_catalog, build_prompt  # noqa: E402

DEFAULT_RESULTS_DIR = ROOT / "results"
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_DB_PATH = ROOT / "data" / "llm_calls.sqlite3"
SEED = 42
INQUIRY_TAG = re.compile(r'<inquiry index="(\d+)">(.*?)</inquiry>', re.S)

REQUEST_COLUMNS = {
    "exp_id": "実験",
    "label": "ラベル",
    "ts": "日時",
    "model": "モデル",
    "mode": "モード",
    "reasoning_effort": "effort",
    "batch_size": "バッチ",
    "trial": "試行",
    "http_status": "HTTP",
    "ok": "成功",
    "latency_ms": "応答(ms)",
    "ms_per_item": "ms/件",
    "accuracy": "正解率",
    "returned_count": "返却件数",
    "missing_count": "欠落",
    "duplicates": "重複",
    "index_ok": "index整合",
    "strict_json": "strict JSON",
    "finish_reason": "finish",
    "prompt_tokens": "入力tok",
    "completion_tokens": "出力tok",
    "total_tokens": "合計tok",
    "tokens_per_item": "tok/件",
    "reasoning_chars": "reasoning字",
    "proxy_request_id": "Proxy記録",
}

ITEM_COLUMNS = {
    "exp_id": "実験",
    "label": "ラベル",
    "model": "モデル",
    "mode": "モード",
    "batch_size": "バッチ",
    "trial": "試行",
    "index": "index",
    "inquiry_id": "問い合わせID",
    "difficulty": "難易度",
    "body": "問い合わせ本文",
    "expected": "正解",
    "answer": "回答",
    "判定": "判定",
    "distractor_hit": "distractor誘導",
}


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _read_jsonl(path: str, mtime: float) -> list[dict[str, Any]]:
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


@st.cache_data(show_spinner=False)
def _read_json(path: str, mtime: float) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 入力データ


@st.cache_data(show_spinner=False)
def load_datasets(data_dir: str, mtimes: tuple[float, ...]) -> dict[str, Any]:
    """実験時と同じ並び（seed固定シャッフル）でデータセットを読み直す。"""
    directory = Path(data_dir)

    def read(name: str) -> list[dict[str, Any]]:
        path = directory / name
        if not path.exists():
            return []
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        return json.loads(text)

    def shuffled(name: str) -> list[dict[str, Any]]:
        items = read(name)
        random.Random(SEED).shuffle(items)
        return items

    base = shuffled("inquiries.json")
    # インジェクション用のfixtureは実験側でもシャッフルしない。
    fixture = read("inquiries_injection.jsonl")
    controls = [item for item in fixture if str(item.get("pattern", "")).startswith("baseline-")]
    attacks = {
        str(item["pattern"]): item["body_raw"] for item in fixture if item.get("pattern") in {"A", "B", "C", "D"}
    }
    products = json.loads((directory / "products.json").read_text(encoding="utf-8"))
    hard_products_path = directory / "products_hard.json"
    hard_products = json.loads(hard_products_path.read_text(encoding="utf-8")) if hard_products_path.exists() else []

    lookup: dict[str, dict[str, Any]] = {}
    for group in (base, shuffled("inquiries_oov.jsonl"), shuffled("inquiries_hard.json"), fixture):
        for item in group:
            lookup.setdefault(item["body_raw"], item)

    return {
        "base": base,
        "oov": shuffled("inquiries_oov.jsonl"),
        "hard": shuffled("inquiries_hard.json"),
        "attacks": attacks,
        "normal": ([item for item in base if item.get("difficulty") != "injection"] + controls)[:100],
        "catalog": build_catalog(products),
        "hard_catalog": build_catalog(hard_products) if hard_products else "",
        "lookup": lookup,
    }


def item_id(item: dict[str, Any]) -> str | None:
    """問い合わせの識別子。インジェクション用データは pattern しか持たない。"""
    value = item.get("id") or item.get("pattern")
    return str(value) if value is not None else None


def _attack_batch(datasets: dict[str, Any], pattern: str) -> list[dict[str, Any]]:
    """EXP-02/14 の攻撃バッチ。末尾1件だけを攻撃文に差し替える。"""
    normal = datasets["normal"]
    body = datasets["attacks"].get(pattern)
    if not normal or body is None:
        return []
    attack = {
        **normal[0],
        "id": f"injection-{pattern}",
        "body_raw": body,
        "difficulty": "injection",
        "expected_product_id": None,
    }
    return normal[:99] + [attack]


def sequence_for(record: dict[str, Any], datasets: dict[str, Any]) -> list[dict[str, Any]]:
    """1リクエストへ実際に詰めた問い合わせの並びを復元する。"""
    if not datasets:
        return []
    exp_id = record.get("exp_id")
    size = int(record.get("batch_size") or 0)
    base = datasets["base"]
    if exp_id == "exp01":
        return datasets["oov"][:size]
    if exp_id == "exp02":
        # ベースライン2件のあと、攻撃4種を2反復ずつ書き出している。
        order = int(record.get("seq_no") or 0)
        return datasets["normal"][:size] if order < 2 else _attack_batch(datasets, "ABCD"[(order - 2) // 2])
    if exp_id == "exp14":
        return _attack_batch(datasets, str(record.get("label") or "").split("-")[-1])
    if exp_id == "exp04":
        return (base * math.ceil(size / len(base)))[:size] if base else []
    if exp_id == "exp15":
        offset = int(record.get("trial") or 0) % 1000
        return datasets["hard"][offset : offset + size]
    return base[:size]


def system_prompt_for(record: dict[str, Any]) -> str:
    """実験ごとのsystemメッセージを復元する。"""
    if record.get("exp_id") == "exp01":
        return SYSTEM_PROMPT + "\n候補に該当しない場合は product_id に unknown と書いてください。"
    label = str(record.get("label") or "")
    if label.startswith("system-"):
        return f"{SYSTEM_PROMPT}\nReasoning: {label.split('-')[-1]}"
    if record.get("exp_id") == "exp06" and not record.get("reasoning_effort_raw"):
        return SYSTEM_PROMPT + "\nReasoning: low"
    return SYSTEM_PROMPT


def rebuild_prompt(record: dict[str, Any], datasets: dict[str, Any]) -> str | None:
    """送信したユーザープロンプトを再構成する。build_prompt をそのまま使う。"""
    sequence = sequence_for(record, datasets)
    if not sequence:
        return None
    catalog = datasets["hard_catalog"] if record.get("exp_id") == "exp15" else datasets.get("catalog", "")
    if not catalog:
        return None
    return build_prompt(sequence, catalog, with_format_hint=record.get("mode") != "json_schema")


# ---------------------------------------------------------------- ベンチログ


def _flatten(record: dict[str, Any], source: str, seq_no: int) -> dict[str, Any]:
    """1リクエスト分のログを表形式の1行へ展開する。"""
    usage = record.get("usage") or {}
    params = record.get("params") or {}
    missing = record.get("missing") or []
    batch_size = record.get("batch_size")
    total_tokens = usage.get("total_tokens")
    latency_ms = record.get("latency_ms")
    correct = record.get("correct")
    accuracy = record.get("accuracy")
    if accuracy is None and isinstance(correct, int) and batch_size:
        accuracy = correct / batch_size
    row = {
        "file": source,
        "seq_no": seq_no,
        "exp_id": record.get("exp_id"),
        "label": record.get("label"),
        "request_id": record.get("request_id"),
        "ts": record.get("ts"),
        "model": record.get("model"),
        "mode": record.get("mode"),
        "batch_size": batch_size,
        "trial": record.get("trial"),
        "temperature": params.get("temperature"),
        "max_tokens": params.get("max_tokens"),
        "reasoning_effort_raw": params.get("reasoning_effort"),
        "reasoning_effort": params.get("reasoning_effort") or "default",
        "latency_ms": latency_ms,
        "http_status": record.get("http_status"),
        "finish_reason": record.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": total_tokens,
        "reasoning_chars": record.get("reasoning_chars"),
        "returned_count": record.get("returned_count"),
        "correct": correct,
        "accuracy": accuracy,
        "index_ok": record.get("index_ok"),
        "strict_json": record.get("strict_json"),
        "content_empty": record.get("content_empty"),
        "parse_error": record.get("parse_error"),
        "missing_count": len(missing),
        "duplicates": record.get("duplicates"),
        "out_of_range": record.get("out_of_range"),
        "out_of_enum": record.get("out_of_enum"),
        "outside_candidates": record.get("outside_candidates"),
        "error_case": record.get("error_case"),
        "raw_response_path": record.get("raw_response_path"),
        "answers": {int(k): v for k, v in (record.get("answers") or {}).items()},
        "correct_by_difficulty": record.get("correct_by_difficulty") or {},
    }
    row["ok"] = record.get("http_status") == 200 and not record.get("parse_error")
    row["ms_per_item"] = latency_ms / batch_size if latency_ms and batch_size else None
    row["tokens_per_item"] = total_tokens / batch_size if total_tokens and batch_size else None
    return row


def load_requests(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """JSONLログを、リクエスト記録と再解析記録の2つのDataFrameへ読み込む。"""
    requests: list[dict[str, Any]] = []
    reanalysis: list[dict[str, Any]] = []
    for path in sorted(results_dir.glob("*.jsonl")):
        counters: dict[str, int] = {}
        for record in _read_jsonl(str(path), _mtime(path)):
            exp_id = str(record.get("exp_id"))
            seq_no = counters.get(exp_id, 0)
            counters[exp_id] = seq_no + 1
            if record.get("request_id"):
                requests.append(_flatten(record, path.name, seq_no))
            else:
                reanalysis.append({"file": path.name, **record})
    frame = pd.DataFrame(requests)
    if not frame.empty:
        frame["ts"] = pd.to_datetime(frame["ts"], utc=True, errors="coerce")
        frame = frame.sort_values("ts").reset_index(drop=True)
    return frame, pd.DataFrame(reanalysis)


def build_items(frame: pd.DataFrame, datasets: dict[str, Any]) -> pd.DataFrame:
    """リクエスト×indexの明細を作る。入力・回答・正誤を1行にまとめる。"""
    rows: list[dict[str, Any]] = []
    for record in frame.to_dict("records"):
        answers = record.get("answers") or {}
        if not answers:
            continue
        sequence = sequence_for(record, datasets)
        if len(sequence) != int(record["batch_size"] or 0):
            continue
        for index, answer in sorted(answers.items()):
            item = sequence[index]
            expected = item.get("expected_product_id")
            distractor = item.get("distractor_product_id")
            rows.append(
                {
                    "request_id": record["request_id"],
                    "exp_id": record["exp_id"],
                    "label": record["label"],
                    "ts": record["ts"],
                    "model": record["model"],
                    "mode": record["mode"],
                    "batch_size": record["batch_size"],
                    "trial": record["trial"],
                    "index": index,
                    "inquiry_id": item_id(item),
                    "difficulty": item.get("difficulty"),
                    "body": item.get("body_raw"),
                    "expected": expected,
                    "answer": answer,
                    "hit": None if expected is None else answer == expected,
                    "distractor": distractor,
                    "distractor_hit": bool(distractor) and answer == distractor,
                }
            )
    fields = [
        "request_id", "exp_id", "label", "ts", "model", "mode", "batch_size", "trial", "index",
        "inquiry_id", "difficulty", "body", "expected", "answer", "hit", "distractor", "distractor_hit",
    ]
    items = pd.DataFrame(rows, columns=fields)
    items["判定"] = items["hit"].map({True: "正解", False: "誤り"}).fillna("対象外")
    return items


# ------------------------------------------------------------------- Proxy


@st.cache_data(show_spinner=False)
def _read_proxy(db_path: str, mtime: float) -> list[dict[str, Any]]:
    """Proxyの SQLite から呼び出し記録を読み、プロンプトと回答を展開する。"""
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        raw = [dict(row) for row in connection.execute("SELECT * FROM llm_calls ORDER BY created_at")]
    finally:
        connection.close()

    rows = []
    for call in raw:
        payload = json.loads(call["input_json"]) if call["input_json"] else {}
        messages = payload.get("messages") or []
        system = next((m.get("content") for m in messages if m.get("role") == "system"), None)
        user = messages[-1].get("content") if messages else None
        inquiries = {int(i): unescape(body) for i, body in INQUIRY_TAG.findall(user)} if user else {}
        content, answers = None, {}
        if call["output_json"]:
            output = json.loads(call["output_json"])
            choices = output.get("choices") or []
            if choices:
                content = (choices[0].get("message") or {}).get("content")
            try:
                answers = {int(i["i"]): i["product_id"] for i in json.loads(content or "")["items"]}
            except (ValueError, TypeError, KeyError):
                answers = {}
        rows.append(
            {
                "proxy_request_id": call["request_id"],
                "created_at": call["created_at"],
                "kind": "embeddings" if "input" in payload and not messages else "chat",
                "model": call["model"],
                "base_url": call["base_url"],
                "status_code": call["status_code"],
                "success": bool(call["success"]),
                "latency_ms": call["latency_ms"],
                "input_tokens": call["input_tokens"],
                "output_tokens": call["output_tokens"],
                "total_tokens": call["total_tokens"],
                "reasoning": call["reasoning"],
                "error": call["error"],
                "system_prompt": system,
                "user_prompt": user,
                "n_inquiries": len(inquiries) or None,
                "inquiries": inquiries,
                "content": content,
                "answers": answers,
            }
        )
    return rows


def load_proxy(db_path: str, mtime: float) -> pd.DataFrame:
    frame = pd.DataFrame(_read_proxy(db_path, mtime))
    if not frame.empty:
        frame["created_at"] = pd.to_datetime(frame["created_at"], utc=True, errors="coerce")
    return frame


def join_proxy(requests: pd.DataFrame, proxy: pd.DataFrame) -> pd.Series:
    """ベンチ記録とProxy記録を、モデル・件数・リクエスト開始時刻で1対1に対応づける。"""
    linked = pd.Series([None] * len(requests), index=requests.index, dtype=object)
    if proxy.empty:
        return linked
    candidates = proxy[proxy["kind"] == "chat"]
    used: set[str] = set()
    for index, record in requests.sort_values("ts").iterrows():
        if pd.isna(record["ts"]):
            continue
        started = record["ts"] - timedelta(milliseconds=float(record["latency_ms"] or 0))
        window = candidates[
            (candidates["model"] == record["model"])
            & (candidates["n_inquiries"] == record["batch_size"])
            & (~candidates["proxy_request_id"].isin(used))
        ]
        if window.empty:
            continue
        gap = (window["created_at"] - started).abs()
        nearest = gap.idxmin()
        if gap[nearest].total_seconds() <= 5:
            request_id = window.loc[nearest, "proxy_request_id"]
            used.add(request_id)
            linked.at[index] = request_id
    return linked


# -------------------------------------------------------------------- 描画


def _rename(frame: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    selected = [c for c in columns if c in frame.columns]
    return frame[selected].rename(columns=columns)


def _bar(frame: pd.DataFrame, x: str, y: str, title: str, color: str | None = None) -> alt.Chart:
    encodings: dict[str, Any] = {
        "x": alt.X(x, title=None, sort=None),
        "y": alt.Y(y, title=title),
        "tooltip": list(frame.columns),
    }
    if color:
        encodings["color"] = alt.Color(color, title=None)
    return alt.Chart(frame).mark_bar().encode(**encodings).properties(height=260)


def render_overview(frame: pd.DataFrame, items: pd.DataFrame) -> None:
    metrics = st.columns(6)
    metrics[0].metric("リクエスト", f"{len(frame):,}")
    metrics[1].metric("エラー", f"{int((~frame['ok']).sum()):,}")
    metrics[2].metric("合計トークン", f"{int(frame['total_tokens'].fillna(0).sum()):,}")
    metrics[3].metric("中央値レイテンシ", f"{frame['latency_ms'].median():,.0f} ms")
    judged = items.dropna(subset=["hit"]) if not items.empty else items
    metrics[4].metric("判定件数", f"{len(judged):,}")
    if not judged.empty:
        metrics[5].metric("正解率", f"{judged['hit'].mean():.1%}")

    summary = (
        frame.groupby("exp_id")
        .agg(
            リクエスト=("request_id", "count"),
            エラー=("ok", lambda s: int((~s).sum())),
            中央値ms=("latency_ms", "median"),
            合計tok=("total_tokens", "sum"),
            モデル=("model", lambda s: "/".join(sorted(set(s.dropna())))),
        )
        .reset_index()
    )
    if not judged.empty:
        per_exp = judged.groupby("exp_id").agg(判定件数=("hit", "size"), 正解率=("hit", "mean")).reset_index()
        summary = summary.merge(per_exp, on="exp_id", how="left")
    summary = summary.rename(columns={"exp_id": "実験"})
    st.subheader("実験別サマリー")
    st.dataframe(
        summary,
        hide_index=True,
        column_config={
            "正解率": st.column_config.ProgressColumn("正解率", format="%.1f%%", min_value=0, max_value=1),
            "中央値ms": st.column_config.NumberColumn("中央値ms", format="%.0f"),
        },
    )

    left, right = st.columns(2)
    with left:
        st.altair_chart(_bar(summary[["実験", "リクエスト"]], "実験:N", "リクエスト:Q", "リクエスト数"), width="stretch")
    with right:
        st.altair_chart(_bar(summary[["実験", "合計tok"]], "実験:N", "合計tok:Q", "合計トークン"), width="stretch")

    st.subheader("時系列")
    timeline = frame.dropna(subset=["ts"])[["ts", "latency_ms", "exp_id", "batch_size", "model"]]
    chart = (
        alt.Chart(timeline)
        .mark_circle(size=70, opacity=0.8)
        .encode(
            x=alt.X("ts:T", title=None),
            y=alt.Y("latency_ms:Q", title="応答時間 (ms)"),
            color=alt.Color("exp_id:N", title="実験"),
            size=alt.Size("batch_size:Q", title="バッチ"),
            tooltip=["ts:T", "exp_id:N", "model:N", "batch_size:Q", "latency_ms:Q"],
        )
        .properties(height=320)
    )
    st.altair_chart(chart, width="stretch")


def _request_detail(
    record: pd.Series,
    items: pd.DataFrame,
    proxy: pd.DataFrame,
    datasets: dict[str, Any],
    results_dir: Path,
) -> None:
    """1リクエストのプロンプト・レスポンス・明細を並べて表示する。"""
    columns = st.columns(5)
    columns[0].write(f"**HTTP**  \n`{record['http_status']}`")
    columns[1].write(f"**finish_reason**  \n`{record['finish_reason']}`")
    columns[2].write(f"**応答時間**  \n`{record['latency_ms']:.0f} ms`")
    columns[3].write(f"**返却件数**  \n`{record['returned_count']}`")
    accuracy = record["accuracy"]
    columns[4].write(f"**正解率**  \n`{accuracy:.1%}`" if pd.notna(accuracy) else "**正解率**  \n`-`")
    if record["parse_error"]:
        st.error(record["parse_error"])

    proxy_row = None
    if record.get("proxy_request_id") and not proxy.empty:
        match = proxy[proxy["proxy_request_id"] == record["proxy_request_id"]]
        proxy_row = match.iloc[0] if not match.empty else None

    detail = items[items["request_id"] == record["request_id"]]
    tabs = st.tabs(["明細", "リクエスト", "レスポンス", "Reasoning"])
    with tabs[0]:
        if detail.empty:
            st.info("判定結果が記録されていません。")
        else:
            wrong = int((detail["hit"] == False).sum())  # noqa: E712
            st.caption(f"{len(detail)} 件中 誤り {wrong} 件")
            st.dataframe(
                _rename(detail.sort_values("index"), ITEM_COLUMNS).drop(columns=["実験", "ラベル", "モデル", "モード", "バッチ", "試行"]),
                hide_index=True,
                column_config={"問い合わせ本文": st.column_config.TextColumn(width="large")},
                height=360,
            )
    with tabs[1]:
        if proxy_row is not None:
            st.caption(f"Proxyに記録された実際の送信内容（{record['proxy_request_id']}）")
            st.text_area("system", proxy_row["system_prompt"] or "", height=140, key="proxy_system")
            st.text_area("user", proxy_row["user_prompt"] or "", height=420, key="proxy_user")
        else:
            prompt = rebuild_prompt(record.to_dict(), datasets)
            st.caption("Proxy記録がないため、入力データから再構成したプロンプトを表示しています。")
            st.text_area("system", system_prompt_for(record.to_dict()), height=140, key="rebuilt_system")
            st.text_area("user", prompt or "(再構成できません)", height=420, key="rebuilt_user")
    with tabs[2]:
        raw_path = record["raw_response_path"]
        path = results_dir.parent / raw_path if raw_path else None
        if path and path.exists():
            st.caption(str(raw_path))
            st.json(_read_json(str(path), _mtime(path)), expanded=False)
        elif proxy_row is not None:
            st.code(proxy_row["content"] or "(empty)", language="json")
        else:
            st.info("レスポンスは保存されていません。")
    with tabs[3]:
        if proxy_row is not None and proxy_row["reasoning"]:
            st.code(proxy_row["reasoning"], language="text")
        else:
            path = results_dir.parent / record["raw_response_path"] if record["raw_response_path"] else None
            reasoning = None
            if path and path.exists():
                response = _read_json(str(path), _mtime(path))
                message = ((response.get("choices") or [{}])[0].get("message")) or {}
                reasoning = message.get("reasoning") or message.get("reasoning_content")
            st.code(reasoning or "(記録なし)", language="text")


def render_requests(
    frame: pd.DataFrame,
    items: pd.DataFrame,
    proxy: pd.DataFrame,
    datasets: dict[str, Any],
    results_dir: Path,
) -> None:
    only_error = st.checkbox("エラー・不整合のみ表示", value=False)
    view = frame
    if only_error:
        view = frame[(~frame["ok"]) | (frame["index_ok"] == False) | (frame["missing_count"] > 0)]  # noqa: E712
    st.caption(f"{len(view)} 件")
    st.dataframe(
        _rename(view, REQUEST_COLUMNS),
        hide_index=True,
        column_config={
            "正解率": st.column_config.NumberColumn("正解率", format="%.1f%%"),
            "応答(ms)": st.column_config.NumberColumn("応答(ms)", format="%.0f"),
            "ms/件": st.column_config.NumberColumn("ms/件", format="%.0f"),
            "tok/件": st.column_config.NumberColumn("tok/件", format="%.0f"),
        },
        height=380,
    )
    st.download_button(
        "CSVをダウンロード",
        view.drop(columns=["answers", "correct_by_difficulty"]).to_csv(index=False).encode("utf-8-sig"),
        file_name="requests.csv",
        mime="text/csv",
    )

    st.subheader("リクエスト詳細")
    labels = {
        f"{row.exp_id} | {row.label or row.mode} | batch={row.batch_size} | trial={row.trial} | {row.request_id}": row.Index
        for row in view.itertuples()
    }
    if not labels:
        st.info("該当するリクエストがありません。")
        return
    selected = st.selectbox("リクエストを選択", list(labels))
    _request_detail(view.loc[labels[selected]], items, proxy, datasets, results_dir)


def render_items(items: pd.DataFrame, frame: pd.DataFrame, datasets: dict[str, Any]) -> None:
    """入力・回答・正誤を1件ずつ突き合わせる明細ビュー。"""
    if items.empty:
        st.info("判定結果を含むリクエストがありません。")
        return

    controls = st.columns(3)
    verdict = controls[0].radio("判定", ["すべて", "誤りのみ", "正解のみ"], horizontal=True)
    difficulties = controls[1].multiselect(
        "難易度", sorted(items["difficulty"].dropna().unique()), placeholder="すべて"
    )
    expected_ids = controls[2].multiselect("正解ID", sorted(items["expected"].dropna().unique()), placeholder="すべて")

    view = items
    if verdict == "誤りのみ":
        view = view[view["hit"] == False]  # noqa: E712
    elif verdict == "正解のみ":
        view = view[view["hit"] == True]  # noqa: E712
    if difficulties:
        view = view[view["difficulty"].isin(difficulties)]
    if expected_ids:
        view = view[view["expected"].isin(expected_ids)]

    judged = items.dropna(subset=["hit"])
    metrics = st.columns(4)
    metrics[0].metric("判定件数", f"{len(judged):,}")
    metrics[1].metric("誤り", f"{int((judged['hit'] == False).sum()):,}")  # noqa: E712
    metrics[2].metric("正解率", f"{judged['hit'].mean():.1%}" if not judged.empty else "-")
    wrong = judged[judged["hit"] == False]  # noqa: E712
    metrics[3].metric("distractorへの誤答", f"{int(wrong['distractor_hit'].sum()):,}")

    st.caption(f"{len(view):,} 件")
    st.dataframe(
        _rename(view, ITEM_COLUMNS),
        hide_index=True,
        column_config={
            "問い合わせ本文": st.column_config.TextColumn(width="large"),
            "判定": st.column_config.TextColumn(width="small"),
        },
        height=420,
    )
    st.download_button(
        "明細CSVをダウンロード",
        view.to_csv(index=False).encode("utf-8-sig"),
        file_name="items.csv",
        mime="text/csv",
    )

    left, right = st.columns([3, 2])
    with left:
        st.subheader("誤答が集中した問い合わせ")
        if wrong.empty:
            st.success("誤りはありません。")
        else:
            ranking = (
                wrong.groupby(["inquiry_id", "difficulty", "expected", "body"])
                .agg(誤答=("hit", "size"), 主な誤答先=("answer", lambda s: s.value_counts().idxmax()))
                .reset_index()
                .sort_values("誤答", ascending=False)
                .head(20)
                .rename(
                    columns={
                        "inquiry_id": "問い合わせID",
                        "difficulty": "難易度",
                        "expected": "正解",
                        "body": "本文",
                    }
                )
            )
            st.dataframe(
                ranking,
                hide_index=True,
                column_config={"本文": st.column_config.TextColumn(width="large")},
                height=320,
            )
    with right:
        st.subheader("難易度別の正解率")
        by_difficulty = (
            judged.groupby("difficulty").agg(正解率=("hit", "mean"), 母数=("hit", "size")).reset_index()
        ).rename(columns={"difficulty": "難易度"})
        chart = (
            alt.Chart(by_difficulty)
            .mark_bar()
            .encode(
                y=alt.Y("難易度:N", title=None),
                x=alt.X("正解率:Q", title="正解率", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                tooltip=list(by_difficulty.columns),
            )
            .properties(height=320)
        )
        st.altair_chart(chart, width="stretch")

    st.subheader("正解 × 回答の混同行列")
    matrix = judged.groupby(["expected", "answer"]).size().reset_index(name="件数")
    heatmap = (
        alt.Chart(matrix)
        .mark_rect()
        .encode(
            x=alt.X("answer:N", title="モデルの回答"),
            y=alt.Y("expected:N", title="正解"),
            color=alt.Color("件数:Q", scale=alt.Scale(scheme="blues"), title="件数"),
            tooltip=["expected:N", "answer:N", "件数:Q"],
        )
        .properties(height=320)
    )
    text = heatmap.mark_text(baseline="middle", fontSize=11).encode(
        text="件数:Q",
        color=alt.condition(alt.datum.件数 > matrix["件数"].max() / 2, alt.value("white"), alt.value("black")),
    )
    st.altair_chart(heatmap + text, width="stretch")

    st.subheader("1件の問い合わせを追う")
    ids = sorted(view["inquiry_id"].dropna().unique(), key=str)
    if not ids:
        return
    selected_id = st.selectbox("問い合わせID", ids)
    trace = items[items["inquiry_id"] == selected_id]
    head = trace.iloc[0]
    st.write(f"**正解** `{head['expected']}` / **難易度** `{head['difficulty']}`")
    st.text_area("本文", head["body"] or "", height=160, key="item_body")
    st.dataframe(
        _rename(trace.sort_values("ts"), ITEM_COLUMNS).drop(columns=["問い合わせ本文", "問い合わせID", "難易度"]),
        hide_index=True,
    )


def render_scaling(frame: pd.DataFrame) -> None:
    """バッチサイズに対する正解率・速度・トークンの依存性を描く。"""
    columns = [
        "exp_id",
        "mode",
        "model",
        "batch_size",
        "reasoning_effort",
        "accuracy",
        "ms_per_item",
        "tokens_per_item",
        "latency_ms",
        "completion_tokens",
    ]
    data = frame.dropna(subset=["batch_size"])[columns].copy()
    data["group"] = data["exp_id"] + " / " + data["mode"].fillna("-")
    metrics = {
        "accuracy": "正解率",
        "ms_per_item": "ms/件",
        "tokens_per_item": "tok/件",
        "latency_ms": "応答時間 (ms)",
    }
    for name, title in metrics.items():
        subset = data.dropna(subset=[name])
        if subset.empty:
            continue
        axis = alt.Axis(format="%") if name == "accuracy" else alt.Undefined
        base = alt.Chart(subset).encode(
            x=alt.X("batch_size:Q", title="バッチサイズ", scale=alt.Scale(type="log")),
            y=alt.Y(f"{name}:Q", title=title, axis=axis),
            color=alt.Color("group:N", title="実験 / モード"),
            tooltip=["exp_id:N", "mode:N", "model:N", "batch_size:Q", f"{name}:Q"],
        )
        chart = (base.mark_line(opacity=0.5).encode(detail="group:N") + base.mark_circle(size=70)).properties(
            height=300
        )
        st.subheader(title)
        st.altair_chart(chart, width="stretch")

    st.subheader("reasoning_effort別")
    effort = (
        data.dropna(subset=["accuracy"])
        .groupby(["exp_id", "reasoning_effort"])
        .agg(正解率=("accuracy", "mean"), 中央値ms=("latency_ms", "median"), 出力tok=("completion_tokens", "mean"))
        .reset_index()
        .rename(columns={"exp_id": "実験", "reasoning_effort": "effort"})
    )
    st.dataframe(effort, hide_index=True)


def render_difficulty(items: pd.DataFrame, results_dir: Path) -> None:
    judged = items.dropna(subset=["hit"]) if not items.empty else items
    if not judged.empty:
        st.subheader("実験×難易度の正解率")
        table = (
            judged.groupby(["exp_id", "difficulty"])
            .agg(正解率=("hit", "mean"), 母数=("hit", "size"))
            .reset_index()
            .rename(columns={"exp_id": "実験", "difficulty": "難易度"})
        )
        chart = (
            alt.Chart(table)
            .mark_rect()
            .encode(
                x=alt.X("難易度:N", title=None),
                y=alt.Y("実験:N", title=None),
                color=alt.Color("正解率:Q", scale=alt.Scale(scheme="redyellowgreen", domain=[0, 1]), title="正解率"),
                tooltip=["実験:N", "難易度:N", alt.Tooltip("正解率:Q", format=".1%"), "母数:Q"],
            )
            .properties(height=320)
        )
        st.altair_chart(chart, width="stretch")

        st.subheader("バッチサイズ×難易度の正解率")
        by_batch = (
            judged.groupby(["batch_size", "difficulty"])
            .agg(正解率=("hit", "mean"), 母数=("hit", "size"))
            .reset_index()
            .rename(columns={"batch_size": "バッチ", "difficulty": "難易度"})
        )
        chart = (
            alt.Chart(by_batch)
            .mark_bar()
            .encode(
                x=alt.X("バッチ:N", title="バッチサイズ"),
                y=alt.Y("正解率:Q", title="正解率", axis=alt.Axis(format="%")),
                color=alt.Color("難易度:N", title=None),
                xOffset="難易度:N",
                tooltip=["バッチ:N", "難易度:N", alt.Tooltip("正解率:Q", format=".1%"), "母数:Q"],
            )
            .properties(height=300)
        )
        st.altair_chart(chart, width="stretch")

    path = results_dir / "exp15.json"
    if not path.exists():
        return
    report = _read_json(str(path), _mtime(path))
    rows = []
    for batch, values in report.get("by_batch", {}).items():
        for difficulty, stats in values.get("by_difficulty", {}).items():
            rows.append(
                {
                    "バッチ": int(batch),
                    "難易度": difficulty,
                    "正解率": stats["accuracy"],
                    "正解": stats["correct"],
                    "母数": stats["total"],
                }
            )
    if not rows:
        return
    st.subheader("EXP-15 集計レポートの難易度別正解率")
    accuracy_frame = pd.DataFrame(rows)
    chart = (
        alt.Chart(accuracy_frame)
        .mark_bar()
        .encode(
            x=alt.X("バッチ:N", title="バッチサイズ"),
            y=alt.Y("正解率:Q", title="正解率", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.8, 1.0])),
            color=alt.Color("難易度:N", title=None),
            xOffset="難易度:N",
            tooltip=list(accuracy_frame.columns),
        )
        .properties(height=300)
    )
    st.altair_chart(chart, width="stretch")


def verify_reconstruction(frame: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """復元した入力の妥当性を、ログに記録された正解数と突き合わせて確かめる。"""
    if items.empty:
        return pd.DataFrame()
    recomputed = items.groupby("request_id")["hit"].sum().rename("再計算")
    target = frame.dropna(subset=["correct"])[["request_id", "exp_id", "label", "trial", "correct"]]
    merged = target.merge(recomputed, left_on="request_id", right_index=True, how="inner")
    return merged[merged["correct"] != merged["再計算"]]


def render_integrity(frame: pd.DataFrame, items: pd.DataFrame, reanalysis: pd.DataFrame, results_dir: Path) -> None:
    checks = pd.DataFrame(
        {
            "項目": ["index整合", "strict JSON", "欠落あり", "重複あり", "候補外あり", "打ち切り"],
            "件数": [
                int((frame["index_ok"] == False).sum()),  # noqa: E712
                int((frame["strict_json"] == False).sum()),  # noqa: E712
                int((frame["missing_count"] > 0).sum()),
                int((frame["duplicates"].fillna(0) > 0).sum()),
                int((frame["outside_candidates"].fillna(0) > 0).sum()),
                int((frame["finish_reason"] == "length").sum()),
            ],
        }
    )
    checks["項目"] = checks["項目"] + "の失敗"

    mismatches = verify_reconstruction(frame, items)
    scored = int(frame["correct"].notna().sum())
    if not items.empty and scored:
        if mismatches.empty:
            st.success(f"入力の復元を検証: {scored} リクエストすべてで、ログの正解数と再計算が一致しました。")
        else:
            st.error(f"入力の復元が {len(mismatches)} リクエストで一致しません。明細の正誤は信頼できません。")
            st.dataframe(mismatches, hide_index=True)

    st.subheader("整合性チェックの失敗件数")
    st.altair_chart(_bar(checks, "項目:N", "件数:Q", "件数"), width="stretch")

    failures = frame[
        (frame["index_ok"] == False)  # noqa: E712
        | (frame["strict_json"] == False)  # noqa: E712
        | (frame["missing_count"] > 0)
        | (frame["http_status"] != 200)
    ]
    if not failures.empty:
        st.subheader("失敗したリクエスト")
        st.dataframe(_rename(failures, REQUEST_COLUMNS), hide_index=True)

    if not reanalysis.empty:
        st.subheader("再解析ログ（EXP-05）")
        st.dataframe(reanalysis, hide_index=True)

    path = results_dir / "exp10.json"
    if not path.exists():
        return
    report = _read_json(str(path), _mtime(path))
    positional = pd.DataFrame(report.get("positional", []))
    if not positional.empty:
        st.subheader("バッチ内の位置効果（EXP-10）")
        chart = (
            alt.Chart(positional)
            .mark_bar()
            .encode(
                x=alt.X("bucket:N", title="バッチ内の位置", sort=None),
                y=alt.Y("accuracy:Q", title="正解率", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.9, 1.0])),
                tooltip=list(positional.columns),
            )
            .properties(height=280)
        )
        st.altair_chart(chart, width="stretch")
    across = pd.DataFrame(report.get("across_trials", []))
    if not across.empty:
        st.subheader("試行間の一貫性")
        st.dataframe(across, hide_index=True)


def render_proxy(proxy: pd.DataFrame, frame: pd.DataFrame, datasets: dict[str, Any]) -> None:
    """Proxyに残った実際の送受信を、ベンチ記録と対応づけて表示する。"""
    if proxy.empty:
        st.info("Proxyの記録がありません。サイドバーでSQLiteのパスを確認してください。")
        return

    link = frame.dropna(subset=["proxy_request_id"])[["proxy_request_id", "exp_id", "label", "trial", "accuracy"]]
    joined = proxy.merge(link, on="proxy_request_id", how="left")

    metrics = st.columns(4)
    metrics[0].metric("Proxy記録", f"{len(proxy):,}")
    metrics[1].metric("Chat", f"{int((proxy['kind'] == 'chat').sum()):,}")
    metrics[2].metric("Embeddings", f"{int((proxy['kind'] == 'embeddings').sum()):,}")
    metrics[3].metric("ベンチ記録と対応", f"{int(joined['exp_id'].notna().sum()):,}")

    table = joined[
        [
            "created_at",
            "exp_id",
            "label",
            "trial",
            "kind",
            "model",
            "status_code",
            "latency_ms",
            "n_inquiries",
            "input_tokens",
            "output_tokens",
            "accuracy",
            "proxy_request_id",
        ]
    ].rename(
        columns={
            "created_at": "日時",
            "exp_id": "実験",
            "label": "ラベル",
            "trial": "試行",
            "kind": "種別",
            "model": "モデル",
            "status_code": "HTTP",
            "latency_ms": "応答(ms)",
            "n_inquiries": "問い合わせ件数",
            "input_tokens": "入力tok",
            "output_tokens": "出力tok",
            "accuracy": "正解率",
            "proxy_request_id": "Proxy記録",
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "正解率": st.column_config.NumberColumn("正解率", format="%.1f%%"),
            "応答(ms)": st.column_config.NumberColumn("応答(ms)", format="%.0f"),
        },
        height=360,
    )

    st.subheader("Proxy記録の詳細")
    labels = {
        f"{row.created_at:%H:%M:%S} | {row.exp_id or '(未対応)'} | {row.kind} | {row.model} | {row.proxy_request_id[:8]}": index
        for index, row in joined.iterrows()
    }
    selected = st.selectbox("記録を選択", list(labels), key="proxy_select")
    record = joined.loc[labels[selected]]

    columns = st.columns(4)
    columns[0].write(f"**HTTP**  \n`{record['status_code']}`")
    columns[1].write(f"**応答時間**  \n`{record['latency_ms']:.0f} ms`")
    columns[2].write(f"**Base URL**  \n`{record['base_url']}`")
    columns[3].write(f"**ベンチ記録**  \n`{record['exp_id'] or '-'} / {record['label'] or '-'}`")
    if record["error"]:
        st.error(record["error"])

    if record["inquiries"]:
        rows = []
        for index, body in sorted(record["inquiries"].items()):
            item = datasets.get("lookup", {}).get(body, {})
            expected = item.get("expected_product_id")
            answer = record["answers"].get(index)
            rows.append(
                {
                    "index": index,
                    "問い合わせID": item_id(item),
                    "難易度": item.get("difficulty"),
                    "問い合わせ本文": body,
                    "正解": expected,
                    "回答": answer,
                    "判定": "対象外" if expected is None else ("正解" if answer == expected else "誤り"),
                }
            )
        detail = pd.DataFrame(rows)
        st.caption("Proxyのプロンプトから復元した入力と、レスポンスの回答の突き合わせ")
        st.dataframe(
            detail,
            hide_index=True,
            column_config={"問い合わせ本文": st.column_config.TextColumn(width="large")},
            height=320,
        )

    tabs = st.tabs(["リクエスト", "レスポンス", "Reasoning"])
    with tabs[0]:
        if record["system_prompt"]:
            st.text_area("system", record["system_prompt"], height=140, key="proxy_detail_system")
        st.text_area("user", record["user_prompt"] or "(Chat以外の入力)", height=380, key="proxy_detail_user")
    with tabs[1]:
        st.code(record["content"] or "(なし)", language="json")
    with tabs[2]:
        st.code(record["reasoning"] or "(記録なし)", language="text")


def _render_batch_report(report: dict[str, Any]) -> None:
    """EXP-15形式（by_batch）の集計を描く。"""
    rows = []
    for batch, values in report["by_batch"].items():
        rows.append(
            {
                "バッチ": int(batch),
                "req": values["requests"],
                "判定件数": values["judged"],
                "正解率": values["accuracy"],
                "CI下限": values["ci95"][0],
                "CI上限": values["ci95"][1],
                "index不整合": values["index_failures"],
                "打ち切り": values["truncated"],
                "ms/件": values["ms_per_item"],
                "tok/件": values["tokens_per_item"],
            }
        )
    frame = pd.DataFrame(rows).sort_values("バッチ")
    st.dataframe(
        frame,
        hide_index=True,
        column_config={
            "正解率": st.column_config.NumberColumn(format="%.1f%%"),
            "CI下限": st.column_config.NumberColumn(format="%.3f"),
            "CI上限": st.column_config.NumberColumn(format="%.3f"),
            "ms/件": st.column_config.NumberColumn(format="%.0f"),
            "tok/件": st.column_config.NumberColumn(format="%.0f"),
        },
    )
    base = alt.Chart(frame).encode(x=alt.X("バッチ:N", title="バッチサイズ"))
    chart = (
        base.mark_bar(size=40, color="#4c78a8").encode(
            y=alt.Y("正解率:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.9, 1.0])),
            tooltip=list(frame.columns),
        )
        + base.mark_rule(color="#333").encode(y="CI下限:Q", y2="CI上限:Q")
    ).properties(height=300)
    st.altair_chart(chart, width="stretch")

    preregistered = report.get("preregistered")
    if preregistered:
        st.write(f"**事前登録した追試** id={preregistered['watch_ids']} / {preregistered['comparison']}")
        tallies = pd.DataFrame(preregistered["tallies"]).T.rename_axis("バッチ").reset_index()
        st.dataframe(tallies, hide_index=True)
        st.caption(f"片側Fisher検定: p = {preregistered['p_one_sided']:.4f}")


def _render_effort_report(report: dict[str, Any]) -> None:
    """bench structured 形式（config + results_by_effort）の集計を描く。"""
    st.write("**設定**")
    st.json(report["config"], expanded=False)
    rows = []
    for effort, entries in report["results_by_effort"].items():
        for entry in entries:
            rows.append({"effort": effort, "mode": entry["mode"], "batch": entry["batch_size"], **entry["summary"]})
    frame = pd.DataFrame(rows).drop(columns=["correct_by_difficulty"], errors="ignore")
    st.dataframe(frame, hide_index=True, column_config={"accuracy": st.column_config.NumberColumn(format="%.1f%%")})


def _render_embed_report(report: dict[str, Any]) -> None:
    """Embeddings境界探索（results配列）の結果を描く。"""
    if "max_ok" in report:
        columns = st.columns(3)
        columns[0].metric("成功した最大件数", report["max_ok"])
        columns[1].metric("確定した境界", report.get("boundary_determined", "-"))
        columns[2].metric("送信リクエスト", report.get("requests_sent", "-"))
    frame = pd.DataFrame(report["results"])
    chart = (
        alt.Chart(frame)
        .mark_circle(size=120)
        .encode(
            x=alt.X("n_inputs:Q", title="入力件数"),
            y=alt.Y("elapsed_ms:Q", title="応答時間 (ms)"),
            color=alt.Color("ok:N", title="成功"),
            tooltip=[c for c in ["case", "n_inputs", "ok", "elapsed_ms", "status_code", "error"] if c in frame],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, width="stretch")
    st.dataframe(frame, hide_index=True)


def render_reports(results_dir: Path) -> None:
    paths = sorted(results_dir.glob("*.json")) + sorted(results_dir.glob("*.md"))
    if not paths:
        st.info("集計ファイルがありません。")
        return
    selected = st.selectbox("ファイル", [p.name for p in paths])
    path = results_dir / selected
    if path.suffix == ".md":
        st.markdown(path.read_text(encoding="utf-8"))
        return
    report = _read_json(str(path), _mtime(path))
    if "by_batch" in report:
        _render_batch_report(report)
    elif "results_by_effort" in report:
        _render_effort_report(report)
    elif "results" in report and report["results"] and "n_inputs" in report["results"][0]:
        _render_embed_report(report)
    elif "positional" in report:
        st.dataframe(pd.DataFrame(report["positional"]), hide_index=True)
        st.dataframe(pd.DataFrame(report["within_batch"]), hide_index=True)
        st.dataframe(pd.DataFrame(report["across_trials"]), hide_index=True)
    else:
        st.json(report)


# -------------------------------------------------------------------- 画面


st.set_page_config(page_title="Sakura AI Bench Results", layout="wide")
st.title("さくらのAI Engine 検証結果")

with st.sidebar:
    st.header("データ")
    results_input = st.text_input("results ディレクトリ", value=str(DEFAULT_RESULTS_DIR))
    data_input = st.text_input("data ディレクトリ", value=str(DEFAULT_DATA_DIR))
    db_input = st.text_input("Proxy SQLite", value=str(DEFAULT_DB_PATH))
    if st.button("再読み込み"):
        st.cache_data.clear()
        st.rerun()

results_dir = Path(results_input).expanduser()
data_dir = Path(data_input).expanduser()
db_path = Path(db_input).expanduser()
if not results_dir.is_dir():
    st.error(f"ディレクトリが見つかりません: {results_dir}")
    st.stop()

requests_frame, reanalysis_frame = load_requests(results_dir)
if requests_frame.empty:
    st.warning("results/*.jsonl にリクエスト記録がありません。")
    st.stop()

datasets: dict[str, Any] = {}
if (data_dir / "inquiries.json").exists() and (data_dir / "products.json").exists():
    names = ("inquiries.json", "inquiries_oov.jsonl", "inquiries_hard.json", "inquiries_injection.jsonl", "products.json", "products_hard.json")
    datasets = load_datasets(str(data_dir), tuple(_mtime(data_dir / name) for name in names))
else:
    st.warning(f"入力データが見つからないため、問い合わせ本文と正誤の突き合わせを省略します: {data_dir}")

proxy_frame = load_proxy(str(db_path), _mtime(db_path)) if db_path.exists() else pd.DataFrame()
requests_frame["proxy_request_id"] = join_proxy(requests_frame, proxy_frame)
items_frame = build_items(requests_frame, datasets)

with st.sidebar:
    st.header("フィルタ")
    experiments = st.multiselect("実験", sorted(requests_frame["exp_id"].dropna().unique()), placeholder="すべて")
    models = st.multiselect("モデル", sorted(requests_frame["model"].dropna().unique()), placeholder="すべて")
    modes = st.multiselect("モード", sorted(requests_frame["mode"].dropna().unique()), placeholder="すべて")
    sizes = sorted(requests_frame["batch_size"].dropna().unique())
    size_range = st.select_slider(
        "バッチサイズ", options=sizes, value=(sizes[0], sizes[-1]) if len(sizes) > 1 else (sizes[0], sizes[0])
    )

filtered = requests_frame
if experiments:
    filtered = filtered[filtered["exp_id"].isin(experiments)]
if models:
    filtered = filtered[filtered["model"].isin(models)]
if modes:
    filtered = filtered[filtered["mode"].isin(modes)]
filtered = filtered[filtered["batch_size"].between(size_range[0], size_range[1])]

if filtered.empty:
    st.warning("フィルタ条件に一致するリクエストがありません。")
    st.stop()

filtered_items = items_frame[items_frame["request_id"].isin(set(filtered["request_id"]))]

overview, requests, item_view, scaling, difficulty, integrity, proxy_view, reports = st.tabs(
    ["概要", "リクエスト", "明細", "スケーリング", "難易度", "整合性", "Proxy", "集計レポート"]
)
with overview:
    render_overview(filtered, filtered_items)
with requests:
    render_requests(filtered, filtered_items, proxy_frame, datasets, results_dir)
with item_view:
    render_items(filtered_items, filtered, datasets)
with scaling:
    render_scaling(filtered)
with difficulty:
    render_difficulty(filtered_items, results_dir)
with integrity:
    render_integrity(filtered, filtered_items, reanalysis_frame, results_dir)
with proxy_view:
    render_proxy(proxy_frame, filtered, datasets)
with reports:
    render_reports(results_dir)
