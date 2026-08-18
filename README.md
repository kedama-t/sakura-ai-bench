# さくらのAI Engine 検証

さくらのAI Engineのリクエストベース無料枠で、Chat CompletionsとEmbeddingsにどこまで処理を詰め込めるかを測定するための検証リポジトリです。OpenAI互換の観測Proxyも同じプロジェクトに含めています。

問い合わせデータと製品は架空です。APIキー、会話内容、生ログをコミットしないでください。

## 構成

```text
bench_structured.py       # 既存互換入口
bench_embed.py            # 既存互換入口
bench/                    # python -m bench のCLIと追加実験
data/
  inquiries.json          # 正解ラベル付き問い合わせ100件
  products.json           # 架空の製品4種
  inquiries_oov.jsonl     # EXP-01用の候補外問い合わせ
  inquiries_injection.jsonl
  products_hard.json      # EXP-15用の製品12種（型番と用途が近いものを含む）
  inquiries_hard_core.json  # EXP-15用の用件文100件（正解ラベル付き）
  inquiries_hard.json     # 上を問い合わせメール本文へ組み立てた実データ
tools/
  build_hard_dataset.py   # inquiries_hard_core.json → inquiries_hard.json
  results_dashboard.py    # results/の可視化ダッシュボード
proxy/                    # OpenAI互換Observability Proxy
  app/                    # FastAPIアプリとSQLite記録
  streamlit_app.py        # ログ閲覧画面
proxy/tests/              # Proxyのテスト
results/                  # ローカル生成物（Git管理外）
```

## 準備

Python 3.10以上を用意し、依存関係をインストールします。

```sh
export SAKURA_AI_TOKEN='<uuid>:<シークレット>'
uv sync
```

接続先は既定で `https://api.ai.sakura.ad.jp/v1` です。`--base-url` または `SAKURA_BASE_URL` で変更できます。

無料枠の目安はChat Completionsが月3,000リクエスト、Embeddingsが月10,000リクエストです。測定前後にコントロールパネルの利用量を記録してください。

## Proxyを使った記録

別ターミナルで起動します。

```sh
uv run uvicorn proxy.app.main:app --reload
uv run streamlit run proxy/streamlit_app.py
```

ベンチマークからProxyを経由する場合は、SDKの接続先と上流を分けて指定します。

```sh
uv run python -m bench structured \
  --base-url http://localhost:8000/v1 \
  --upstream-base-url https://api.ai.sakura.ad.jp/v1 \
  --dry-run
```

Proxyは `/v1/chat/completions` と `/v1/embeddings` を上流へ転送し、入力、出力、`usage`、Reasoning、HTTPステータス、レイテンシをSQLiteに記録します。`baseUrl`を指定しない場合は `UPSTREAM_BASE_URL` を使います。

主な環境変数は次のとおりです。

| 変数 | デフォルト | 用途 |
|---|---|---|
| `DATABASE_PATH` | `./data/llm_calls.sqlite3` | ProxyのSQLiteファイル |
| `UPSTREAM_BASE_URL` | なし | `baseUrl`省略時の上流 |
| `UPSTREAM_API_KEY` | なし | Authorizationがない場合の上流キー |
| `UPSTREAM_TIMEOUT_SECONDS` | `120` | 上流タイムアウト |
| `MODELS` | なし | `/v1/models`に表示するモデル一覧 |

```text
FastAPI   http://localhost:8000
Streamlit http://localhost:8501
SQLite    ./data/llm_calls.sqlite3
```

Proxyは任意の `baseUrl` へ接続できるため、インターネットへ公開する場合は認証、許可ホスト制限、レート制限を追加してください。

## 既存の基本測定

どのコマンドも `--dry-run` ならAPIを呼びません。

```sh
uv run python -m bench structured --limit 20 --sizes 20 --dry-run
uv run python -m bench structured --sizes 5,10,20,50,100
uv run python -m bench embed --sizes 100,200,500,1000,2000
uv run python -m bench structured --sizes 20 --modes json_schema \
  --effort-sweep low,medium,high
```

従来の入口も互換用に残しています。

```sh
uv run python bench_structured.py --dry-run
uv run python bench_embed.py --dry-run
```

## 追加実験とリクエスト予算

まず必ず `--dry-run` で内容と予算を確認してください。追加実験はリトライを行わず、成功・失敗を1リクエスト1行のJSONLへ記録します。

| 実験 | Chat | Embeddings | 内容 |
|---|---:|---:|---|
| EXP-01 | 9 | - | `json_schema`のenum・件数制約 |
| EXP-02 | 10 | - | 横方向のプロンプトインジェクション |
| EXP-03 | 12追加 | - | バッチ100の反復測定（既存1回を再利用する場合） |
| EXP-04 | 8 | - | Chatの上限探索 |
| EXP-05 | 0 | - | 既存ログの`i`整合性再解析 |
| EXP-06 | 6 | - | `reasoning_effort`の切り分け |
| EXP-07 | - | 6 | Embeddings境界探索 |
| EXP-08 | 4 | - | 4xxの記録（429は誘発しない） |
| EXP-09 | 3 | - | `max_tokens`の打ち切り挙動 |
| EXP-10 | 0 | - | 既存ログの位置効果・一貫性の再解析 |
| EXP-11 | - | 2 | Embeddingsの配列長上限を二分探索で確定 |
| EXP-12 | 12 | - | `reasoning_effort`を指定方法固定でlow/high比較 |
| EXP-13 | 2 | - | streaming / tool callingのリクエスト計上 |
| EXP-14 | 8 | - | インジェクション対照群（promptモード） |
| EXP-15 | 105 | - | 難易度を上げたデータでのバッチサイズ依存性（追試込み） |
| EXP-16 | 8 | - | `llm-jp-3.1-8x13b-instruct4`との比較 |
| **合計** | **193** | **8** | |

実行例:

```sh
uv run python -m bench exp01 --dry-run
uv run python -m bench exp02 --dry-run
uv run python -m bench exp03 --reuse-existing --dry-run
uv run python -m bench exp04 --dry-run
uv run python -m bench exp05 --dry-run
uv run python -m bench exp06 --dry-run
uv run python -m bench exp07 --dry-run
uv run python -m bench exp08 --dry-run
uv run python -m bench exp09 --dry-run
uv run python -m bench exp10
uv run python -m bench exp11
uv run python -m bench exp12
uv run python -m bench exp13
uv run python -m bench exp14
uv run python -m bench exp15 --data data/inquiries_hard.json --products data/products_hard.json
uv run python -m bench exp15 --data data/inquiries_hard.json --products data/products_hard.json --add-passes 5:2,100:4
uv run python -m bench exp16 --model llm-jp-3.1-8x13b-instruct4
```

EXP-05とEXP-10は既存ログの再解析なので、追加リクエストを消費しません。

EXP-15の集計は別コマンドです。こちらもAPIを呼びません。

```sh
uv run python -m bench exp15report --data data/inquiries_hard.json
```

## ログと解析

実行ログは `results/*.jsonl`、レスポンス全文は `results/raw/` に出力されます。ログには実験ID、試行番号、モデル、パラメータ、レイテンシ、HTTPステータス、`finish_reason`、`usage`、Reasoning、返却件数、`i`整合性、候補外件数、正解数を記録します。

```sh
uv run python -m bench analyze results/exp03.jsonl --output results/exp03.md
```

`results/` の内容はStreamlitのダッシュボードでも確認できます。APIは呼びません。

```sh
uv run streamlit run tools/results_dashboard.py
```

概要、リクエスト詳細、明細、バッチサイズ依存性、難易度別の正解率、構造整合性、Proxy記録、集計レポートをタブで表示します。サイドバーで `results/`・`data/`・ProxyのSQLiteのパスと、実験ID、モデル、モード、バッチサイズを指定します。

ログの `answers` は index と製品IDしか持たないため、入力側は実験時と同じ手順（seed 42のシャッフルとバッチの切り出し）で復元して結合しています。復元が正しいかは、ログに記録された正解数と明細からの再計算が一致するかで検証し、結果を整合性タブに表示します。データセットを差し替えると復元がずれるので、この表示を必ず確認してください。

ProxyのSQLiteがある場合は、モデル・件数・リクエスト開始時刻でベンチのログと1対1に対応づけ、実際に送ったプロンプトとreasoning全文を突き合わせます。対応がつかないリクエストでは、`build_prompt` で再構成したプロンプトを表示します。

JSON Schemaの型制約だけでは入力indexとの対応は保証されません。運用コードでは、返却された `i` の集合が `0..n-1` と完全一致することを検査し、不一致のバッチをそのまま保存しないでください。

## テスト

```sh
uv run pytest
```

429を意図的に誘発する負荷試験は行いません。共有サービスのレート制限を尊重し、失敗リクエストを自動リトライしない設計にしています。
