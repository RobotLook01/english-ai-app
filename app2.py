import json
################################################
import time
import asyncio
import os
import edge_tts
import psycopg2
from psycopg2.extras import RealDictCursor
import streamlit as st
from dotenv import load_dotenv
from google import genai
from fetch_yuho_samples import fetch_yuho_texts

import re
from janome.tokenizer import Tokenizer
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import io
import numpy as np
import requests
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

# ======================================================================================= #
# 「財務省CSVに書かれている和暦の日付（例：R6.4.1 や H31.4.26）を、
#   Pythonやグラフで扱える西暦の日付データ（2024-04-01 など）に変換する」関数
# ======================================================================================= #
def parse_japanese_era_date(date_str: str):
  """財務省CSVの和暦（R6.4.1、H31.4.26など）を西暦のTimestampに変換"""
  s = str(date_str).strip()
  m = re.match(r"^([RHS])(\d+)\.(\d+)\.(\d+)$", s)
  if not m:
    return pd.NaT
  era, y, month, day = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
  base_year = {"R": 2018, "H": 1988, "S": 1925}.get(era, 2018)
  try:
    return pd.Timestamp(year=base_year + y, month=month, day=day)
  except ValueError:
    return pd.NaT

# ======================================================================================= #
# 「財務省の公式サイトから国債金利のCSVデータをネット経由で直接メモリ上に取得し、
#  毎日のデータを『月ごとの月末データ』に整理して分析用の表（DataFrame）に整える」関数
# ======================================================================================= #
# 1. EXT（国債金利・市場チャートデータ）：財務省公式サイトから自動取得
#	• 財務省は毎日・毎月の国債金利データ（2年・5年・10年・20年・30年・40年債利回り）を、
#     APIキー不要の直リンクCSV（https://mof.go.jp および当年分 jgbcme.csv）で公開しています。
#	• Pythonの pd.read_csv(URL) を使うと、ファイルをローカルやサーバーに一切保存せず、
#     URLから直接メモリ上のDataFrameへ最新の実データを読み込めます。
# 2. BOJ（マクロ経済指標データ）：e-Stat API または 画面エディタで補完
#	• 日銀の「無担保コール翌日物金利」や総務省の「コアCPI（消費者物価指数）」は、
#    e-Stat（政府統計の総合窓口）の無料APIから自動取得するか、あるいはすでに作った
#    画面上の表（st.data_editor）で直近の公表中値を直接入力・貼り付けできるようにします。
# ======================================================================================= #
def fetch_mof_jgb_real_data(months: int = 36) -> pd.DataFrame:
  """財務省公式の国債金利CSV（過去分＋当年分）をAPIキー不要でメモリ取得し、月末値に集計"""
  urls = [
      "https://www.mof.go.jp/jgbs/reference/interest_rate/data/jgbcm_all.csv",
      "https://www.mof.go.jp/jgbs/reference/interest_rate/jgbcm.csv",
  ]
  # 財務省サーバーに弾かれないようブラウザのUser-Agentを指定
  headers = {
      "User-Agent": (
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
          "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
      )
  }

  dfs = []
  for url in urls:
    try:
      res = requests.get(url, headers=headers, timeout=20)
      if res.status_code == 200:
        text = res.content.decode("cp932", errors="ignore")
        df_temp = pd.read_csv(io.StringIO(text), skiprows=1)
        dfs.append(df_temp)
    except Exception:
      continue

  if not dfs:
    raise RuntimeError("財務省サイトから国債金利CSVを取得できませんでした。")

  df_all = pd.concat(dfs, ignore_index=True)
  date_col = df_all.columns[0]
  df_all["西暦日付"] = df_all[date_col].apply(parse_japanese_era_date)
  df_all = (
      df_all.dropna(subset=["西暦日付"])
      .sort_values("西暦日付")
      .drop_duplicates("西暦日付")
  )
  df_all = df_all.set_index("西暦日付")

  target_cols = [
      c for c in ["1年", "2年", "5年", "10年", "20年", "30年"] if c in df_all.columns
  ]
  for col in target_cols:
    df_all[col] = pd.to_numeric(df_all[col], errors="coerce")

  df_monthly = df_all[target_cols].resample("ME").last().dropna()
  df_monthly = df_monthly.tail(months).copy()
  df_monthly.index = df_monthly.index.strftime("%Y-%m")
  df_monthly.index.name = "年月"
  return df_monthly.reset_index()

# =======================================================================================#
#「重たい日本語辞書（Janome）をアプリ全体で最初の一度だけメモリに読み込み、
# 2回目以降は使い回すことで、表示スピードUPとRenderのサーバーがメモリ不足で落ちるのを防ぐ」役割
# ----------------------------------------------------------------------------------------
#  メモリ節約のため、Jan omeはアプリ全体で1回だけ初期化してキャッシュする
# =======================================================================================#
@st.cache_resource
def get_janome_tokenizer():
    return Tokenizer()

# =======================================================================================#
# 「有価証券報告書に頻繁に出てくるけれど、企業ごとの個性や特徴を表すのには
#   役立たない一般的な単語（ノイズ）を除外するための『除外リスト（ストップワード）』」の役割
# =======================================================================================#
YUHO_STOP_WORDS = {
    "こと", "もの", "ため", "これ", "それ", "当社", "グループ", "連結", "事業",
    "年度", "当期", "前期", "提出", "会社", "株式", "記載", "状況", "結果",
    "および", "等", "的", "化", "性", "内", "外", "上", "下",
    "リスク", "影響", "可能性", "経営", "業績", "財政", "状態", "認識", "事項",
}

# =======================================================================================#
# 「有価証券報告書の長い文章から、分析のノイズになる記号や一般語を取り除き、
#   企業の特色を表す『意味のある名詞』だけを抜き出してスペース区切りの文字列に
#   整える（前処理する）」関数
# =======================================================================================#
def extract_nouns(text: str) -> str:
    tokenizer = get_janome_tokenizer()
    text = re.sub(r"[0-9０-９a-zA-Zａ-ｚＡ-Ｚ!-/:-@\[-`{-~、。・（）「」]", " ", text)
    words = []
    for token in tokenizer.tokenize(text):
        pos = token.part_of_speech.split(",")
        if pos[0] == "名詞" and pos[1] not in ("非自立", "代名詞", "数"):
            base = token.base_form if token.base_form != "*" else token.surface
            if len(base) > 1 and base not in YUHO_STOP_WORDS:
                words.append(base)
    return " ".join(words)

# =======================================================================================#
# 「複数社のテキストを受け取り、各社に特徴的なキーワード（名詞）の重要度（TF-IDFスコア）を計算し、
# 　画面に表示するためのランキング表（DataFrame）にまとめる」関数
# =======================================================================================#
def calculate_tfidf_df(documents: dict[str, str], top_n: int = 10) -> dict[str, pd.DataFrame]:
    company_names = list(documents.keys())
    tokenized_docs = [extract_nouns(text) for text in documents.values()]
    if not any(tokenized_docs):
        return {}

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(tokenized_docs)
    feature_names = vectorizer.get_feature_names_out()
    df_tfidf = pd.DataFrame(
        tfidf_matrix.toarray(), index=company_names, columns=feature_names
    )

    results = {}
    for company in company_names:
        top_words = df_tfidf.loc[company].sort_values(ascending=False).head(top_n)
        rows = []
        for rank, (word, score) in enumerate(top_words.items(), start=1):
            if score > 0:
                rows.append({
                    "順位": f"{rank}位",
                    "特徴語（名詞）": word,
                    "TF-IDFスコア": round(float(score), 4),
                })
        results[company] = pd.DataFrame(rows)
    return results

# ==========================================
# AI個人情報判定関数
# ==========================================
def check_pii_with_ai(input_text):
    """Gemini AIを使い、入力テキストに個人情報（PII）が含まれているかをJSON形式で厳密に判定する"""
    prompt = f"""
    あなたは厳格な個人情報保護（PII検知）の専門審査AIです。
    以下の【入力テキスト】を検査し、個人情報やプライバシーに関わる情報が含まれているか判定してください。

    【個人情報（PII）とみなす基準（1つでも該当すれば has_pii = true）】
    1. 個人名・人名（日本の苗字のみ、下の名前のみ、フルネーム、英語のファーストネーム・ラストネーム、ニックネーム、実在・架空の人物名すべて）
    2. 電話番号、メールアドレス、SNSアカウントID、マイナンバー、クレジットカード番号などの識別番号
    3. 具体的な住所（都道府県・市区町村と番地・建物名・部屋番号の組み合わせ、郵便番号など個人の居住地や特定の建物を特定できる表記。※「駅で道を聞く」「空港で案内する」などの一般的な公共施設名のみは false とする）
    4. 生年月日、年齢と所属の組み合わせなど、特定の個人を識別できる情報

    【出力ルール】
    必ず以下のJSON形式のみで出力してください。
    {{
        "has_pii": true または false,
        "detected_type": "検知した種類（例：人名、電話番号、住所、なし）",
        "reason": "ユーザーに表示する丁寧なブロック理由（has_piiがfalseの場合は空文字）"
    }}

    【入力テキスト】
    {input_text}
    """
    # モデル名（gemini-3.5-flash-lite）は2026年7月にリリースされた実在する公式モデル
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.0,  # 判定のブレをなくすため温度を0に設定
        ),
    )

    # AIが返したJSON文字列をPythonの辞書に変換
    result = json.loads(response.text)
    return result

# ==========================================
# 初期設定（.env から APIキーと DB接続URL を読み込む）
# ==========================================
#本番環境（Render）の環境変数を優先するため override=True を外す
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    st.error(".env ファイルまたは環境変数に GEMINI_API_KEY が設定されていません。")
    st.stop()

client = genai.Client(api_key=GEMINI_API_KEY)

DATABASE_URL = os.getenv("DATABASE_URL", "")
if not DATABASE_URL:
    st.error(".env ファイルまたは環境変数に DATABASE_URL が設定されていません。")
    st.stop()

# Python側の事前チェック関数
def validate_topic_input(topic_text):
    """入力されたテーマが安全かチェックする（問題があればエラーメッセージを返す）"""
    clean_text = topic_text.strip()

    # 1. 空欄・文字数チェック（異常に長い入力やプロンプト攻撃を防止）
    if not clean_text:
        return "テーマを入力してください。"
    if len(clean_text) > 100:
        return "テーマは100文字以内で入力してください。"

    # 2. 基本的なNGワードチェック（必要に応じてリストに追加可能）
    ng_words = ["死ね", "殺す", "バカ", "アホ", "暴力", "違法", "麻薬", "自殺"]
    for word in ng_words:
        if word in clean_text:
            return "不適切な表現が含まれているため、このテーマでは作成できません。"

    # 3. システム指示の上書き（プロンプトインジェクション）対策の簡易チェック
    if re.search(
        r"(ignore previous|システムプロンプト|命令を無視)",
        clean_text,
        re.IGNORECASE,
    ):
        return "システム上許可されていない文字列が含まれています。"

    return None  # 問題なし


# ================================================================= #
# データベース操作関数（INSERT / SELECT / UPDATE / DELETE）
# ================================================================= #
def get_db_connection():
    """PostgreSQLへの接続を確立する（Host=形式・postgresql://形式の両方に対応）"""
    if DATABASE_URL.startswith("Host="):
        parts = dict(
            item.split("=", 1) for item in DATABASE_URL.split(";") if "=" in item
        )
        host = parts.get("Host", "")
        if host and "." not in host:
            host = f"{host}.singapore-postgres.render.com"
        return psycopg2.connect(
            host=host,
            port=parts.get("Port", "5432"),
            dbname=parts.get("Database", ""),
            user=parts.get("Username", ""),
            password=parts.get("Password", ""),
            sslmode="require",
        )
    return psycopg2.connect(DATABASE_URL)

def save_lesson(
    level, scene, topic, english_script, japanese_notes, speech_rate, audio_bytes
):
    """【INSERT】新規作成した教材と音声バイナリを親テーブル（english_lessons）に保存する"""
    sql = """
        INSERT INTO english_lessons
            (level, scene, topic, english_script, japanese_notes, speech_rate, audio_data)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        RETURNING id;
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    level,
                    scene,
                    topic,
                    english_script,
                    japanese_notes,
                    speech_rate,
                    psycopg2.Binary(audio_bytes),
                ),
            )
            new_id = cur.fetchone()[0]
        conn.commit()
    return new_id

def search_lessons(level_filter, scene_filter, keyword, only_unmastered):
    """【SELECT】一覧用View（v_lesson_summaries）を WHERE 1=1 の動的SQLで絞り込み検索する"""
    sql = """
        SELECT id, level, scene, topic, is_mastered, phrase_count, created_at
        FROM v_lesson_summaries
        WHERE 1=1
    """
    params = []

    if level_filter != "すべて":
        sql += " AND level = %s"
        params.append(level_filter)

    if scene_filter != "すべて":
        sql += " AND scene = %s"
        params.append(scene_filter)

    if keyword.strip():
        sql += " AND topic ILIKE %s"
        params.append(f"%{keyword.strip()}%")

    if only_unmastered:
        sql += " AND is_mastered = FALSE"

    sql += " ORDER BY created_at DESC;"

    with get_db_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, tuple(params))
            return cur.fetchall()

def fetch_lesson_detail(lesson_id):
    """【SELECT】選択された1件の教材詳細と音声バイナリ（BYTEA）を取得する"""
    sql = "SELECT * FROM english_lessons WHERE id = %s;"
    with get_db_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, (lesson_id,))
            return cur.fetchone()


def toggle_mastered(lesson_id, current_status):
    """【UPDATE】教材の習得済みフラグ（TRUE / FALSE）を切り替える"""
    sql = "UPDATE english_lessons SET is_mastered = %s WHERE id = %s;"
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (not current_status, lesson_id))
        conn.commit()


def add_phrase(lesson_id, english_phrase, japanese_meaning):
    """【INSERT】子テーブル（saved_phrases）にお気に入り・聞き返しフレーズを追加する"""
    sql = """
        INSERT INTO saved_phrases (lesson_id, english_phrase, japanese_meaning)
        VALUES (%s, %s, %s);
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (lesson_id, english_phrase, japanese_meaning))
        conn.commit()


def fetch_phrases_by_lesson(lesson_id):
    """【SELECT】指定した教材に紐づくフレーズ一覧を取得する"""
    sql = """
        SELECT id, english_phrase, japanese_meaning, created_at
        FROM saved_phrases
        WHERE lesson_id = %s
        ORDER BY created_at ASC;
    """
    with get_db_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, (lesson_id,))
            return cur.fetchall()


def delete_phrase(phrase_id):
    """【DELETE】子テーブル（saved_phrases）から不要になったフレーズを削除する"""
    sql = "DELETE FROM saved_phrases WHERE id = %s;"
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (phrase_id,))
        conn.commit()

# ==========================================
# 全データ削除関数
# ==========================================
def delete_all_lessons():
    """【DELETE】全教材および紐づくフレーズをすべて削除し、ID連番をリセットする"""
    sql = "TRUNCATE TABLE english_lessons RESTART IDENTITY CASCADE;"
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()

# ==========================================
# １データのみを削除する関数
# ==========================================
def delete_lesson(lesson_id):
    """【DELETE】指定したIDの教材を1件削除する（紐づくフレーズもCASCADEで自動削除）"""
    sql = "DELETE FROM english_lessons WHERE id = %s;"
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (lesson_id,))
        conn.commit()

# ========================================== #
# AI・音声処理関数
# ========================================== #
def build_lesson_prompt(level, scene, topic):

   # ===================================================================== #
   # Gemini側のプロンプト指示によるブロック（第2段階）
   # 【重要セキュリティルール】
   # もし指定された「テーマ」が、暴力・差別・性的表現・犯罪・誹謗中傷など、
   # 教育用の英会話教材として不適切な内容である場合は、教材を一切作成せず、
   # 「[BLOCKED]」という文字だけを出力してください。
   # ===================================================================== #

    """選択された難易度・場面・テーマから、AIへの指示文（プロンプト）を組み立てる"""
    return f"""
    あなたは優秀な英語講師です。以下の条件に合わせて、
    「まず長文で文脈とパターンを理解し、その後に会話と聞き返し表現を学ぶ」ための教材を作成してください。

    【条件】
    ・難易度：{level}
    ・場面：{scene}
    ・テーマ：{topic}

    以下の2つのブロック（[ENGLISH] と [NOTES]）に厳密に分けて出力してください。

    [ENGLISH]
    （ここにはAさんとBさんの英会話スクリプト（4往復・計8行）のみを書いてください。
    音声読み上げに使用するため、「A:」「B:」などの話者名や日本語訳、記号は一切含めず、
    1行ごとにセリフだけを改行して並べてください。）

    [NOTES]
    ### 1. 会話の前提となる長文（背景・パターン理解）
    （この会話が起きる背景や状況を説明する3〜4文の英語長文と、その自然な日本語訳）

    ### 2. 会話スクリプトの日本語訳
    （[ENGLISH]の8行に対応する日本語訳）

    ### 3. 聞き取れなかった時の「聞き返し・確認フレーズ」3選
    （この場面で相手の言葉が聞き取れなかったり意味を確認したりする時に使える実践的な質問フレーズ3つと和訳）

    ### 4. 発音・音の繋がり（リエゾン）のポイント
    （今回の英文の中で、単語同士が繋がって音が変わる箇所や、綴りと実際の音のギャップに注意すべき単語を3つ選び、カタカナ発音の目安とコツを解説）
    """

def generate_lesson_with_retry(prompt):
    """Gemini APIを呼び出し、混雑（503/429）時は自動リトライ＆別モデルへ切り替える"""
    models_to_try = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite"]

    for model_name in models_to_try:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name, contents=prompt
                )
                return response.text
            except Exception as e:
                error_msg = str(e)
                if (
                    "503" in error_msg
                    or "UNAVAILABLE" in error_msg
                    or "429" in error_msg
                ):
                    time.sleep(3)
                    continue
                raise e

    raise RuntimeError(
        "現在AIサーバーが大変混雑しています。少し時間を置いてから再度お試しください。"
    )


def parse_ai_response(result_text):
    """AIの回答を [ENGLISH]（音声用）と [NOTES]（長文・解説用）に分割する"""
    if "[ENGLISH]" in result_text and "[NOTES]" in result_text:
        parts = result_text.split("[NOTES]")
        english_part = parts[0].replace("[ENGLISH]", "").strip()
        notes_part = parts[1].strip()
    else:
        english_part = result_text.strip()
        notes_part = ""
    return english_part, notes_part


async def generate_dialogue_audio_bytes(lines, rate):
    """Aさん（女性ボイス）とBさん（男性ボイス）を1行ずつ音声生成し、メモリ上で結合する"""
    combined_audio = bytearray()
    for i, line in enumerate(lines):
        clean_line = line.strip()
        if not clean_line:
            continue
        # 偶数行は女性（Jenny）、奇数行は男性（Guy）の声で交互に読み上げる
        voice = "en-US-JennyNeural" if i % 2 == 0 else "en-US-GuyNeural"
        communicate = edge_tts.Communicate(clean_line, voice, rate=rate)
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                combined_audio.extend(chunk["data"])
    return bytes(combined_audio)

# ========================================== #
#  画面レイアウト（Streamlit）
# ========================================== #
#st.set_page_config(page_title="AI英会話教材＆データベース", layout="wide")
#st.title("AI英会話教材ジェネレーター（PostgreSQL連携・検索版）")
st.set_page_config(page_title="AI資材＆データベース", layout="wide")
st.title("AI資材ジェネレーター（PostgreSQL連携版）")

LEVEL_OPTIONS = [
    "英検準2級レベル（基礎・日常）",
    "英検2級レベル（標準・実務）",
    "英検準1級レベル（応用・専門）",
]
SCENE_OPTIONS = [
    "日常会話",
    "観光案内・受付対応",
    "ビジネス・IT実務",
    "ニュース・社会トピック",
]

tab1, tab2, tab3, tab4 = st.tabs([
    "1. 英会話新規教材を作成・保存",
    "2. 英会話保存済み教材一覧（復習・再生）",
    "3. 有価証券報告書 TF-IDFランキング",
    "4. 債券市場予測（PCR法・マクロ/チャート分析）",    
])

#tab1, tab2 = st.tabs(
#    ["1. 新規教材を作成・保存", "2. 教材の絞り込み検索＆フレーズ帳"]
#)

# ========================================== #
#  タブ1：新規作成＆DB保存
# ========================================== #
with tab1:
    col_level, col_scene = st.columns(2)
    with col_level:
        level = st.selectbox("難易度を選択", LEVEL_OPTIONS, index=1)
    with col_scene:
        scene = st.selectbox("場面・シチュエーションを選択", SCENE_OPTIONS, index=1)

    topic = st.text_input(
        "具体的なテーマを入力してください",
        "駅で外国人観光客に電車の乗り換えを案内する",
    )
    st.caption(
        "※個人情報（氏名・住所・電話番号など）や不適切な表現は入力しないでください。"
    )

    speed = st.slider("読み上げ速度（%）", -30, 20, -10, step=5)
    rate_str = f"{speed:+d}%"


    if st.button("AIで教材を作成してDBに保存する", type="primary"):
        try:
            # 第1段階：Pythonによる高速事前チェック（空欄・文字数・明確な電話番号/住所パターン）
            error_msg = validate_topic_input(topic)
            if error_msg:
                st.warning(error_msg)
                st.stop()

            # 第2段階：Gemini AIによる文脈ベースの個人情報（PII）判定
            with st.spinner("AIが個人情報の有無を安全チェック中です..."):
                pii_result = check_pii_with_ai(topic)

            if pii_result.get("has_pii"):
                detected = pii_result.get("detected_type", "個人情報")
                reason = pii_result.get(
                    "reason", "個人情報が含まれているため作成できません。"
                )
                st.error(f"【個人情報検知：{detected}】 {reason}")
                st.stop()

            # 第1・第2段階を両方クリアした場合のみ、教材作成とDB保存を実行
            with st.spinner(
                f"【{level} / {scene}】の教材と男女掛け合い音声を作成中です..."
            ):
                prompt = build_lesson_prompt(level, scene, topic)
                result_text = generate_lesson_with_retry(prompt)
                # 以下、音声生成とDB保存処理へ続く...

                # 正常時の音声生成・DB保存処理
                english_part, notes_part = parse_ai_response(
                    result_text
                )
                lines = english_part.splitlines()
                audio_bytes = asyncio.run(
                    generate_dialogue_audio_bytes(lines, rate_str)
                )
                saved_id = save_lesson(
                    level,
                    scene,
                    topic,
                    english_part,
                    notes_part,
                    rate_str,
                    audio_bytes,
                )
                st.success(
                    f"データベースに保存しました！（教材ID: {saved_id}）"
                )

                st.subheader("英会話スクリプト（音声再生）")
                st.write(english_part)
                st.audio(audio_bytes, format="audio/mp3")

                if notes_part:
                    st.subheader(
                        "長文読解・和訳・聞き返し＆発音ポイント"
                    )
                    st.write(notes_part)
        except Exception as e:
            st.error(f"エラーが発生しました: {e}")

# ==========================================
# タブ2：動的SQL絞り込み検索＆お気に入りフレーズ帳
# ==========================================
with tab2:
    st.subheader("保存済み教材の絞り込み検索（View：v_lesson_summaries）")

    # 検索条件エリア（3列＋チェックボックス）
    s_col1, s_col2, s_col3 = st.columns([2, 2, 3])
    with s_col1:
        level_filter = st.selectbox(
            "難易度で絞り込み", ["すべて"] + LEVEL_OPTIONS
        )
    with s_col2:
        scene_filter = st.selectbox("場面で絞り込み", ["すべて"] + SCENE_OPTIONS)
    with s_col3:
        keyword = st.text_input(
            "テーマのキーワード検索（部分一致）", placeholder="例：駅、案内、打ち合わせ"
        )

    only_unmastered = st.checkbox("「未習得」の教材のみ表示する")

    try:
        # 動的SQL（WHERE 1=1）による検索実行
        lessons = search_lessons(
            level_filter, scene_filter, keyword, only_unmastered
        )

        if not lessons:
            st.info(
                "条件に一致する教材が見つかりませんでした。検索条件を変えるか、新規作成してください。"
            )
        else:
            st.caption(f"検索結果：{len(lessons)} 件")

            options = {
                f"[{'習得済' if r['is_mastered'] else '未習得'}] ID:{r['id']} | {r['level'].split('（')[0]} | {r['scene']} | {r['topic']} (登録フレーズ:{r['phrase_count']}件)": r[
                    "id"
                ]
                for r in lessons
            }
            selected_label = st.selectbox(
                "復習・フレーズ登録する教材を選択", list(options.keys())
            )
            selected_id = options[selected_label]

            # 選択された1件の詳細・音声バイナリを取得
            detail = fetch_lesson_detail(selected_id)

            if detail:
                st.divider()
                # 左側：教材内容と音声再生 ／ 右側：子テーブル（フレーズ帳）管理
                left_col, right_col = st.columns([3, 2])

                with left_col:
                    h_col1, h_col2 = st.columns([3, 1])
                    with h_col1:
                        st.markdown(f"### {detail['topic']}")
                        st.caption(
                            f"難易度: {detail['level']} ／ 場面: {detail['scene']} ／ 速度: {detail['speech_rate']}"
                        )
                    with h_col2:
                        btn_label = (
                            "未習得に戻す"
                            if detail["is_mastered"]
                            else "習得済みにする"
                        )
                        if st.button(btn_label, key=f"toggle_{detail['id']}"):
                            toggle_mastered(detail["id"], detail["is_mastered"])
                            st.rerun()

                    if detail["audio_data"]:
                        st.audio(bytes(detail["audio_data"]), format="audio/mp3")

                    st.markdown("#### 英会話スクリプト")
                    st.write(detail["english_script"])

                    if detail["japanese_notes"]:
                        with st.expander(
                            "長文読解・和訳・聞き返し＆発音ポイントを表示",
                            expanded=True,
                        ):
                            st.write(detail["japanese_notes"])

                    # 教材の詳細を開いた画面の隅に「この教材を削除」ボタンを置く（誤操作防止）
                    with st.expander("⚠️ この教材を削除する"):
                        st.caption("この教材と、登録されている関連フレーズがすべて削除されます。")
                        if st.button("🗑️ この教材を完全に削除", key=f"del_detail_{detail['id']}", type="primary"):
                            delete_lesson(detail["id"])
                            st.success("教材を削除しました。")
                            time.sleep(0.8)
                            st.rerun()

                with right_col:
                    st.markdown("### 重要・聞き返しフレーズ帳")
                    st.caption(
                        "この教材から覚えたい表現や聞き返しフレーズを子テーブル（saved_phrases）に保存できます。"
                    )

                    # フレーズ新規登録フォーム
                    with st.form(
                        key=f"phrase_form_{detail['id']}", clear_on_submit=True
                      ):
                      new_en = st.text_input(
                        "英語フレーズ",
                        placeholder="例：Could you say that again more slowly?",
                      )
                      new_ja = st.text_input(
                        "日本語訳・メモ",
                        placeholder="例：もう少しゆっくりもう一度言っていただけますか？",
                      )
                      submitted = st.form_submit_button("フレーズ帳に追加")
                      if submitted:
                        if new_en.strip():
                          add_phrase(
                            detail["id"], new_en.strip(), new_ja.strip()
                          )
                          st.success("フレーズを追加しました！")
                          st.rerun()
                        else:
                          st.warning("英語フレーズを入力してください。")

                    # 登録済みフレーズの一覧表示と削除ボタン
                    phrases = fetch_phrases_by_lesson(detail["id"])
                    if not phrases:
                        st.info("まだ登録されたフレーズはありません。")
                    else:
                        for p in phrases:
                            with st.container(border=True):
                                p_col1, p_col2 = st.columns([4, 1])
                                with p_col1:
                                    st.markdown(f"**{p['english_phrase']}**")
                                    if p["japanese_meaning"]:
                                        st.caption(p["japanese_meaning"])
                                with p_col2:
                                    if st.button(
                                        "削除", key=f"del_phrase_{p['id']}"
                                    ):
                                        delete_phrase(p["id"])
                                        st.rerun()
    except Exception as e:
        st.error(f"検索・データ取得エラー: {e}")

# メンテナンス画面UI
with st.sidebar:
    st.divider()
    with st.expander("🛠️ 管理者メンテナンス"):
        st.warning("⚠️ 全教材・音声・フレーズ帳が完全に削除されます（元に戻せません）。")
        
        admin_pass = st.text_input("管理者パスワード", type="password", key="admin_del_pass")
        confirm_check = st.checkbox("全データを削除することに同意します", key="admin_del_check")
        
        if st.button("🗑️ 全データを完全に削除", type="primary", use_container_width=True, disabled=not confirm_check):
            expected_pass = os.getenv("ADMIN_PASSWORD")
            if not expected_pass:
                st.error("環境変数 ADMIN_PASSWORD が設定されていません。")
            elif admin_pass and admin_pass == expected_pass:
                delete_all_lessons()
                st.success("全データを削除し、IDをリセットしました。")
                time.sleep(1)
                st.rerun()
            else:
                st.error("管理者パスワードが正しくありません。")

# ==========================================
# タブ3：有価証券報告書 TF-IDF 特徴語ランキング
# ==========================================
with tab3:
  st.subheader("有価証券報告書 TF-IDF 特徴語ランキング比較")
  st.caption(
      "EDINET APIから実データを自動取得するか、任意のテキストを貼り付けて各社の特徴的なキーワードを比較できます（DB保存なし・メモリ処理）。"
  )

  # 初回アクセス時のみサンプルデータをセット
  if "yuho_initialized" not in st.session_state:
    st.session_state["yuho_initialized"] = True
    st.session_state["input_c1"] = "A社（自動車メーカーサンプル）"
    st.session_state["input_t1"] = (
        "当社グループは自動車の電動化および自動運転技術の研究開発に注力しています。"
        "ハイブリッド車や電気自動車のグローバル販売台数が堅調に推移し、半導体不足の影響も緩和しました。"
        "カーボンニュートラル実現に向けた次世代バッテリーの投資を拡大します。"
    )
    st.session_state["input_c2"] = "B社（IT・クラウド企業サンプル）"
    st.session_state["input_t2"] = (
        "当社はクラウド基盤および生成AIを活用した法人向けソフトウェア開発を展開しています。"
        "サブスクリプションモデルの継続率が高く、セキュリティ対策やDX支援の需要が拡大しました。"
        "データセンターの増強とエンジニア採用による開発体制の強化を進めます。"
    )
    st.session_state["input_c3"] = "C社（銀行・金融機関サンプル）"
    st.session_state["input_t3"] = (
        "当行は法人向け融資および資産運用サービスの提供を通じて地域経済の活性化に貢献しています。"
        "金利上昇局面における預貸金利ざやの改善と、サステナブルファイナンスの組成額が増加しました。"
        "強固な自己資本比率を維持しつつ、デジタルバンキングの利便性を向上させます。"
    )

  # ==================================================================== #
  # 1. EDINET API 自動取得＆クリア操作バー
  # ==================================================================== #
  col_date, col_fetch, col_clear = st.columns(3)
  with col_date:
    target_date = st.text_input("EDINET提出日 (YYYY-MM-DD)", "2025-06-27")

  with col_fetch:
    st.write("")
    st.write("")
    if st.button("EDINETから実データを自動取得"):
      with st.spinner("EDINET APIから有価証券報告書を取得中..."):
        try:
          fetched = fetch_yuho_texts(target_date, max_companies=4)
          if not fetched:
            st.warning(
                f"{target_date} の有価証券報告書（CSV）が見つかりませんでした。別の平日をお試しください。"
            )
          else:
            for i in range(1, 4):
              st.session_state[f"input_c{i}"] = ""
              st.session_state[f"input_t{i}"] = ""
            for idx, (c_name, t_body) in enumerate(fetched.items(), start=1):
              st.session_state[f"input_c{idx}"] = c_name
              st.session_state[f"input_t{idx}"] = t_body
            st.rerun()
        except Exception as e:
          st.error(f"取得エラー: {e}")

  with col_clear:
    st.write("")
    st.write("")
    if st.button("入力欄をすべてクリア"):
      for i in range(1, 4):
        st.session_state[f"input_c{i}"] = ""
        st.session_state[f"input_t{i}"] = ""
      st.rerun()

  st.divider()

  # ==================================================================== #
  # 2. 3社分の入力エリア（valueを指定せずkeyのみでセッション状態と自動連動）
  # ==================================================================== #
  cols = st.columns(3)
  #cols = st.columns(4)
  current_docs = {}
  for i in range(1, 4):
    with cols[i - 1]:
      c_val = st.text_input(f"企業名 {i}", key=f"input_c{i}")
      t_val = st.text_area(f"本文テキスト {i}", height=180, key=f"input_t{i}")

      if t_val.strip():
        label = c_val.strip() or f"企業{i}"
        if label in current_docs:
          label = f"{label}_{i}"
        current_docs[label] = t_val.strip()

  # ==================================================================== #
  # 3. 解析実行とランキング表の表示
  # ==================================================================== #
  if st.button("TF-IDFを計算してランキング表示", type="primary"):
    if len(current_docs) < 2:
      st.warning("比較計算を行うため、2社以上のテキストを入力してください。")
    else:
      with st.spinner("形態素解析（Janome）とTF-IDFを計算中..."):
        ranking_dfs = calculate_tfidf_df(current_docs, top_n=10)
        if not ranking_dfs:
          st.warning(
              "有効な名詞が抽出できませんでした。別のテキストでお試しください。"
          )
        else:
          st.markdown("### 解析結果（特徴語 TOP 10）")
          res_cols = st.columns(len(ranking_dfs))
          for idx, (comp_name, df_res) in enumerate(ranking_dfs.items()):
            with res_cols[idx]:
              st.markdown(f"**{comp_name}**")
              st.dataframe(df_res, use_container_width=True, hide_index=True)

# ======================================================================================#
# タブ4：債券市場予測（PCR法：財務省実データ・イールドカーブ分析）
# ======================================================================================#
with tab4:
  st.subheader("債券市場（10年国債利回り）月次変動予測：PCR法（主成分回帰）")
  st.caption(
      "APIキー・DB保存不要。財務省「国債金利情報」の公開CSVからイールドカーブ実データ（1年〜30年債）をメモリ上に直接取得し、主成分分析（PCA）＋回帰予測の結果をグラフと表で表示します。"
  )

  col_btn1, col_btn2, _ = st.columns([2, 2, 4])
  with col_btn1:
    if st.button("財務省から最新実データを自動取得", type="primary"):
      with st.spinner("財務省公式サイトから国債金利実データを取得中..."):
        try:
          real_df = fetch_mof_jgb_real_data(months=48)
          st.session_state["bond_real_df"] = real_df
          st.success(f"財務省から直近 {len(real_df)} ヶ月分の実データを取得しました！")
        except Exception as e:
          st.error(f"データ取得エラー: {e}")

  # ==================================================================== #
  # 初回アクセス時も自動で実データ取得を試みる
  # ==================================================================== #
  if "bond_real_df" not in st.session_state:
    try:
      st.session_state["bond_real_df"] = fetch_mof_jgb_real_data(months=48)
    except Exception:
      st.warning("上の「財務省から最新実データを自動取得」ボタンを押してデータを読み込んでください。")

  if "bond_real_df" in st.session_state:
    with st.expander("取得した財務省の国債金利実データ（月次・%）を確認・直接編集", expanded=False):
      edited_df = st.data_editor(
          st.session_state["bond_real_df"],
          use_container_width=True,
          num_rows="dynamic",
          key="bond_real_editor",
      )

    df_work = edited_df.copy().set_index("年月")
    for c in df_work.columns:
      df_work[c] = pd.to_numeric(df_work[c], errors="coerce")

    # ==================================================================== #
    # 特徴量作成（各年限の金利前月差 ＋ イールドカーブの傾きスプレッド）
    # ==================================================================== #
    df_feat = pd.DataFrame(index=df_work.index)
    for col in df_work.columns:
      df_feat[f"{col}債_前月差"] = df_work[col].diff()
    if "10年" in df_work.columns and "2年" in df_work.columns:
      df_feat["長短金利差(10年-2年)"] = df_work["10年"] - df_work["2年"]
    if "30年" in df_work.columns and "10年" in df_work.columns:
      df_feat["超長期スプレッド(30年-10年)"] = df_work["30年"] - df_work["10年"]

    # ==================================================================== #
    # 目的変数：翌月の10年国債利回り変動幅（%ポイント）
    # ==================================================================== #
    df_feat["翌月_10年債変動幅"] = df_feat["10年債_前月差"].shift(-1)
    df_model = df_feat.dropna().copy()

    feature_cols = [c for c in df_model.columns if c != "翌月_10年債変動幅"]
    X = df_model[feature_cols]
    y = df_model["翌月_10年債変動幅"]

    # ==================================================================== #
    # パラメータ操作スライダー
    # ==================================================================== #
    col_p1, col_p2 = st.columns(2)
    with col_p1:
      n_components = st.slider(
          "PCR法で使用する主成分数（n_components）",
          min_value=1,
          max_value=len(feature_cols),
          value=min(3, len(feature_cols)),
      )
    with col_p2:
      train_ratio = st.slider("学習データの割合（時系列分割 %）", 60, 85, 75, step=5)

    # ======================================================================================================== #
    # 全データを「AIに勉強させるための『過去データ（学習用）』」と「実力をテストするための『未来データ（検証用）』」に、
    # 時系列の順番を崩さずに2つに分割する役割
    # ======================================================================================================== #
    split_idx = int(len(df_model) * (train_ratio / 100))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # ======================================== #
    # PCR法（標準化 → 主成分分析PCA → 線形回帰）
    # ======================================== #
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    reg = LinearRegression()
    reg.fit(X_train_pca, y_train)
    y_pred = reg.predict(X_test_pca)

    # ========================================================================= #
    # 1. 予測精度サマリー（KPI表示）
    # ------------------------------------------------------------------------- #
    # 「AIモデルの予測がどれくらい正確だったか（成績表となる4つの評価指標）」を計算し、
    #  Web画面の上部に4列のKPIカード（大きな数字パネル）として見やすく並べる
    # ========================================================================= #
    # MAE（平均絶対誤差）の計算
    mae = mean_absolute_error(y_test, y_pred)
    
    # RMSE（二乗平均平方根誤差）の計算
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    # 方向的中率（%）の計算
    direction_acc = np.mean(np.sign(y_test.values) == np.sign(y_pred)) * 100
    cum_var_ratio = np.sum(pca.explained_variance_ratio_) * 100

    # 累積寄与率（情報保持率 %）の計算
    st.markdown("### 1. PCR法 予測精度サマリー（テスト期間）")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("方向的中率（上昇/下落）", f"{direction_acc:.1f} %")
    m2.metric("MAE（平均絶対誤差）", f"{mae:.4f} %")
    m3.metric("RMSE（二乗平均平方根誤差）", f"{rmse:.4f} %")
    m4.metric("累積寄与率（情報保持率）", f"{cum_var_ratio:.1f} %")

    # ======================================== #
    # 2. グラフ表示（実績値 vs PCR予測値）
    # ======================================== #
    st.markdown("### 2. 翌月10年国債利回り変動幅：実績値 vs PCR予測値（グラフ）")
    df_result = pd.DataFrame({
        "実績値（前月差 %）": y_test.values,
        "PCR予測値（前月差 %）": np.round(y_pred, 4),
    }, index=y_test.index)
    
    df_result["誤差（実績 - 予測）"] = np.round(
        df_result["実績値（前月差 %）"] - df_result["PCR予測値（前月差 %）"], 4
    )

    df_result["方向判定"] = np.where(
        np.sign(df_result["実績値（前月差 %）"]) == np.sign(df_result["PCR予測値（前月差 %）"]),
        "〇 的中",
        "× 外れ",
    )

    # ====================================================================== #
    # 「実際の金利変動（実績値）」と「AIが予測した金利変動（PCR予測値）」の
    #   2本の折れ線グラフを1つのチャートに重ねてWeb画面に描画する
    # ====================================================================== #
    st.line_chart(df_result[["実績値（前月差 %）", "PCR予測値（前月差 %）"]])

    # ======================================== #
    # 3. 詳細表と主成分負荷量表
    # ======================================== #
    col_tbl1, col_tbl2 = st.columns(2)
    with col_tbl1:
      st.markdown("### 3. 月次予測結果の詳細表")
      st.dataframe(df_result, use_container_width=True)

    with col_tbl2:
      st.markdown("### 4. 主成分負荷量（各年限・スプレッドの寄与構造）")
      pc_names = [f"PC{i+1} ({r*100:.1f}%)" for i, r in enumerate(pca.explained_variance_ratio_)]
      df_loadings = pd.DataFrame(
          np.round(pca.components_.T, 3),
          index=feature_cols,
          columns=pc_names,
      )
      st.dataframe(df_loadings, use_container_width=True)