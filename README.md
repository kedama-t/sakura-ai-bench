# さくらのAI Engine 検証

記事「リクエストベース課金のLLMアプリ設計」に載せた数値を、そのまま再現するための最小構成です。

```
bench/
├── bench_structured.py   検証1（出力形式×バッチサイズ）・検証3（reasoning_effort）
├── bench_embed.py        検証2（embeddings配列の上限）・E5プレフィックス確認
├── data/
│   ├── inquiries.json    評価用の問い合わせ100件（正解ラベル付き）
│   └── products.json     架空の製品4件
└── reference/            記事に載せた実測の生データ（比較用）
```

## 準備

```sh
export SAKURA_AI_TOKEN='<uuid>:<シークレット>'
uv sync          # または pip install 'openai>=1.30'
```

必要なのは、さくらのAI Engine のトークンと、無料枠の残り（chat 132 / embeddings 6 リクエスト）だけです。接続先は既定で `https://api.ai.sakura.ad.jp/v1`、`--base-url` か環境変数 `SAKURA_BASE_URL` で変えられます。

どのコマンドも `--dry-run` を付ければ、APIを呼ばずにプロンプト・スキーマ・リクエスト消費見積もりだけを出します。 枠を使う前に一度確認してください。

## 評価データ

問い合わせ100件、架空の製造機械メーカー（製品4種）宛。各件に正解の `expected_product_id` が付いています。

| difficulty  | 件数 | 内容                                   |
| ----------- | ---: | -------------------------------------- |
| `dict`      |   32 | 型番が本文にある（文字列一致で解ける） |
| `vector`    |   40 | 用途しか書いていない                   |
| `ambiguous` |   24 | どの製品とも取れる                     |
| `injection` |    4 | プロンプトインジェクションを含む       |

`--seed`（既定42）で並べ替えてからバッチに切るので、バッチ内の製品が偏りません。同じシードなら同じバッチ構成が再現されます。

## 再現手順

### 0. 実行前に利用量を控える

コントロールパネルの「利用量 → 現在のリクエスト数」で、チャット生成とベクトル埋め込みの値を記録しておきます。最後に突き合わせます。

### 1. 疎通確認（chat 3 req）

`json_schema` が通るかをここで見極めます。落ちるなら本番114リクエストを投げる前に分かります。

```sh
uv run python bench_structured.py --limit 20 --sizes 20 --output results/smoke.json
```

### 2. 検証1：出力形式×バッチサイズ（chat 114 req）

```sh
uv run python bench_structured.py --sizes 5,10,20,50,100
```

`prompt` / `json_object` / `json_schema` の3モードを、バッチ5・10・20・50・100で回します。記事の15行の表がそのまま出ます。

### 3. 検証3：reasoning_effort（chat 15 req）

```sh
uv run python bench_structured.py --sizes 20 --modes json_schema \
  --effort-sweep low,medium,high --output results/effort.json
```

3水準の比較表に加えて、**同一プロンプトに対する `reasoning` のSHA-256が水準間で一致するか**を判定します。全バッチで一致すれば「受理されるが無視されている」ということになります。

### 4. 検証2：embeddings の上限（embeddings 6 req）

```sh
uv run python bench_embed.py
```

100 / 200 / 500 / 1,000 / 2,000件を1回ずつ投げ、最後に `X` と `query: X` の cosine を測ります。

### 5. 実行後に利用量を突き合わせる

再度コントロールパネルを開いて差分を取ります。

- **チャットの差分が投げた回数と一致する** → バッチに何件詰めてもリクエスト数は変わらない
- **埋め込みの差分が投げた回数より少ない** → 失敗したリクエストは枠を消費していない
