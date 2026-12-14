import io
import os
from dotenv import load_dotenv
import zipfile
import pandas as pd
import requests

#
# 公式公開URL：金融庁が運営する電子開示システム EDINET（エディネット）閲覧サイト より自動取得。
# 直近10年分の全上場企業の有価証券報告書が無料で公開されており、商用利用の制限もありません。
#

# ローカル開発時のみ .env ファイルから環境変数を読み込む（Render上では自動で無視されます）
load_dotenv()

# 環境変数 EDINET_API_KEY を取得（Render等に載せる場合は環境変数から取得）
API_KEY = os.environ.get("EDINET_API_KEY")
# API_KEY = os.environ.get("EDINET_API_KEY", "ここにあなたのAPIキーを入力")⇒セキュリテイ保持の為、ここに直接書かない

def fetch_yuho_texts(target_date: str, max_companies: int = 3) -> dict[str, str]:
  """指定日(YYYY-MM-DD)に提出された有価証券報告書を自動取得し、テキスト辞書を返す"""
  # 1. 書類一覧APIでその日の提出書類を取得
  list_url = "https://api.edinet-fsa.go.jp/api/v2/documents.json"
  params = {"date": target_date, "type": 2, "Subscription-Key": API_KEY}
  res = requests.get(list_url, params=params, timeout=30)
  res.raise_for_status()
  documents = res.json().get("results", [])

  # 2. 有価証券報告書（docTypeCode == "120"）かつCSV提供あり（csvFlag == "1"）を絞り込み
  # -------------------------------------------------------------------------------------------------------------- #
  # [補足説明]
  # EDINET APIの仕様で「指定した提出日（2025-06-27）の朝9時以降、最初に提出された順番（提出時刻の早い順）に上から3社を取得
  # -------------------------------------------------------------------------------------------------------------- #
  yuho_list = [
      doc
      for doc in documents
      if doc.get("docTypeCode") == "120" and doc.get("csvFlag") == "1"
  ][:max_companies]

  extracted_data = {}

  # 3. 書類取得API（type=5: CSVのZIPファイル）をメモリ上でダウンロード・解凍
  for doc in yuho_list:
    doc_id = doc["docID"]
    company_name = doc["filerName"]
    doc_url = f"https://api.edinet-fsa.go.jp/api/v2/documents/{doc_id}"
    doc_res = requests.get(
        doc_url, params={"type": 5, "Subscription-Key": API_KEY}, timeout=30
    )
    doc_res.raise_for_status()

    # ディスクに保存せずメモリ上でZIP展開
    with zipfile.ZipFile(io.BytesIO(doc_res.content)) as zf:
      # 本文CSV（jpcrpで始まるファイル）を探す
      csv_files = [
          f
          for f in zf.namelist()
          if f.startswith("XBRL_TO_CSV/jpcrp") and f.endswith(".csv")
      ]
      if not csv_files:
        continue

      with zf.open(csv_files[0]) as f:
        # EDINETのCSVは UTF-16 タブ区切り
        df = pd.read_csv(f, sep="\t", encoding="utf-16")

        # 「事業等のリスク」や「経営方針」などのテキスト項目（要素IDにTextBlockを含む行）を抽出
        text_rows = df[
            df["要素ID"].str.contains(
                "BusinessRisksTextBlock|ManagementAnalysisTextBlock", na=False
            )
        ]
        combined_text = "\n".join(text_rows["値"].dropna().astype(str))

        if combined_text:
          # 長すぎる場合は先頭3000文字に制限（画面表示・メモリ節約用）
          extracted_data[company_name] = combined_text[:3000]

  return extracted_data


if __name__ == "__main__":
  # 例：3月決算企業の有価証券報告書が集中する6月下旬の日付を指定
  samples = fetch_yuho_texts("2025-06-27", max_companies=3)
  for name, text in samples.items():
    print(f"=== {name} (文字数: {len(text)}) ===")
    print(text[:150] + "...\n")
