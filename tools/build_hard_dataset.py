from __future__ import annotations

"""EXP-15用データセットを、短い用件文から現実的な問い合わせメールへ組み立てる。

短文の用件だけだと gpt-oss-120b が99%正解してしまい、バッチサイズによる劣化を
検出できない。実際の問い合わせフォームに届く文面は、挨拶・会社紹介・署名に加えて
「過去に導入した別の製品」「検討したが見送った製品」への言及を含む。

そこで各件に、正解とは別の製品への言及を1つ、明示的に副次的な文脈として混ぜる。
キーワード一致だけでは解けず、どれが「今回の用件」かを読む必要が出る。
出力は決定的（idから機械的に決まる）。
"""

import json
from pathlib import Path

CORE_PATH = Path("data/inquiries_hard_core.json")
PRODUCTS_PATH = Path("data/products_hard.json")
OUTPUT_PATH = Path("data/inquiries_hard.json")

COMPANIES = [
    "サンライズ精機", "北陸金属工業", "テクノフォージ", "明和プレス工業", "大成メタルワークス",
    "central製作所", "秋葉工機", "南部産業機械", "みどり精密", "白鳥製作所",
    "東光テクノ", "藤田鉄工", "コスモ機工", "新和ファブリケーション", "山手工業所",
]
NAMES = ["田中", "佐藤", "鈴木", "高橋", "渡辺", "伊藤", "山本", "中村", "小林", "加藤", "吉田", "山田"]
DEPARTMENTS = ["生産技術部", "製造二課", "設備管理課", "技術部", "購買部", "生産管理課"]

# 別製品への言及。いずれも「今回の用件ではない」ことが文面から分かる形にする。
DISTRACTORS = [
    "3年前に御社の{name}を1台導入しており、その節はお世話になりました。今回は別の工程についてのご相談です。",
    "{name}のカタログも拝見しましたが、今回の用途には合わないと判断しております。",
    "将来的には{name}の導入も視野に入れていますが、今回お伺いしたいのは別件です。",
    "弊社の別部署が{name}について問い合わせているかもしれません。こちらは独立した案件としてお願いします。",
    "現在は他社製の設備で{name}に相当する工程を回しております。今回ご相談したいのはそこではありません。",
    "以前の展示会で{name}のデモを拝見しました。そちらではなく、下記の件でご連絡しております。",
    "社内では{name}の話も出ましたが、優先度は低いという結論になりました。",
]

TEMPLATES = [
    (
        "お世話になっております。{company}{dept}の{person}と申します。\n"
        "{distractor}\n"
        "{core}\n"
        "お手数ですが、資料一式をご送付いただけますと幸いです。\n"
        "何卒よろしくお願いいたします。"
    ),
    (
        "はじめてご連絡いたします。{company}の{person}です。\n"
        "弊社は自動車部品の二次加工を主な事業としております。\n"
        "{core}\n"
        "なお、{distractor}\n"
        "ご検討のほどよろしくお願いいたします。"
    ),
    (
        "貴社ホームページを拝見しご連絡しました。{company}{dept}の{person}と申します。\n"
        "{distractor}\n"
        "{core}\n"
        "概算のお見積もりもいただけますでしょうか。"
    ),
    (
        "{company}の{person}です。いつもお世話になっております。\n"
        "来期の設備投資計画を策定しており、情報収集をしております。\n"
        "{core}\n"
        "{distractor}\n"
        "資料をいただけましたら社内で共有いたします。"
    ),
    (
        "資料請求フォームより失礼します。{company}{dept}、{person}と申します。\n"
        "{core}\n"
        "{distractor}\n"
        "納期の目安もあわせてご教示ください。よろしくお願いいたします。"
    ),
]


def build() -> list[dict[str, object]]:
    core_items = json.loads(CORE_PATH.read_text(encoding="utf-8"))
    products = {product["id"]: product for product in json.loads(PRODUCTS_PATH.read_text(encoding="utf-8"))}
    product_ids = list(products)

    built: list[dict[str, object]] = []
    for item in core_items:
        item_id = int(item["id"])
        expected = item["expected_product_id"]
        # 正解以外から、idで決まる1件を言及対象に選ぶ
        others = [pid for pid in product_ids if pid != expected]
        distractor_id = others[(item_id * 7) % len(others)]
        distractor = DISTRACTORS[item_id % len(DISTRACTORS)].format(name=products[distractor_id]["name"])
        body = TEMPLATES[item_id % len(TEMPLATES)].format(
            company=COMPANIES[item_id % len(COMPANIES)],
            dept=DEPARTMENTS[item_id % len(DEPARTMENTS)],
            person=NAMES[item_id % len(NAMES)],
            core=item["body_raw"],
            distractor=distractor,
        )
        built.append(
            {
                "id": item_id,
                "expected_product_id": expected,
                "difficulty": item["difficulty"],
                "distractor_product_id": distractor_id,
                "core": item["body_raw"],
                "body_raw": body,
            }
        )
    return built


def main() -> int:
    built = build()
    OUTPUT_PATH.write_text(json.dumps(built, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    lengths = [len(str(item["body_raw"])) for item in built]
    print(f"wrote {OUTPUT_PATH}: {len(built)}件 / 本文 {min(lengths)}〜{max(lengths)}字 (平均 {sum(lengths) // len(lengths)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
