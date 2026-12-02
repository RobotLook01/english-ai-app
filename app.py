import time
import asyncio
import os
import edge_tts
import psycopg2
from psycopg2.extras import RealDictCursor
import streamlit as st
from dotenv import load_dotenv
from google import genai

# 環境変数の読み込み
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
DATABASE_URL = os.getenv("DATABASE_URL")

def generate_lesson_with_retry(prompt):
    # 優先順位順に試すモデルリスト（1つ目が混雑していたら2つ目を試す）
    models_to_try = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite"]

    for model_name in models_to_try:
        for attempt in range(2):  # 各モデル最大2回まで試行
            try:
                response = client.models.generate_content(
                    model=model_name, contents=prompt
                )
                return response.text
            except Exception as e:
                error_msg = str(e)
                # 503（サーバー混雑）や429（一時制限）の場合は3秒待って再試行
                if (
                    "503" in error_msg
                    or "UNAVAILABLE" in error_msg
                    or "429" in error_msg
                ):
                    time.sleep(3)
                    continue
                else:
                    raise e
    raise RuntimeError(
        "現在AIサーバーが大変混雑しています。少し時間を置いてから再度お試しください。"
    )

# --- データベース操作関数 ---
def get_db_connection():
    return psycopg2.connect(DATABASE_URL)


def save_lesson(topic, english_script, japanese_notes, speech_rate, audio_bytes):
    sql = """
        INSERT INTO english_lessons (topic, english_script, japanese_notes, speech_rate, audio_data)
        VALUES (%s, %s, %s, %s, %s)
        RETURNING id;
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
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


def fetch_all_lessons():
    sql = """
        SELECT id, topic, is_mastered, created_at
        FROM english_lessons
        ORDER BY created_at DESC;
    """
    with get_db_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql)
            return cur.fetchall()


def fetch_lesson_detail(lesson_id):
    sql = "SELECT * FROM english_lessons WHERE id = %s;"
    with get_db_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, (lesson_id,))
            return cur.fetchone()


def toggle_mastered(lesson_id, current_status):
    sql = "UPDATE english_lessons SET is_mastered = %s WHERE id = %s;"
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (not current_status, lesson_id))
        conn.commit()


# --- 音声合成関数（男女の掛け合い） ---
async def generate_dialogue_audio_bytes(lines, rate):
    combined_audio = bytearray()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        voice = "en-US-JennyNeural" if i % 2 == 0 else "en-US-GuyNeural"
        communicate = edge_tts.Communicate(line.strip(), voice, rate=rate)
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                combined_audio.extend(chunk["data"])
    return bytes(combined_audio)


# --- 画面レイアウト ---
st.set_page_config(page_title="AI英会話教材＆データベース", layout="wide")
st.title("AI英会話教材ジェネレーター（PostgreSQL連携版）")

tab1, tab2 = st.tabs(["1. 新規教材を作成・保存", "2. 保存済み教材一覧（復習・再生）"])

# ==========================================
# タブ1：新規作成＆DB保存（難易度・場面選択つき）
# ==========================================
with tab1:
    # 1. 難易度と場面のプルダウンを横並びで表示
    col_level, col_scene = st.columns(2)
    with col_level:
        level = st.selectbox(
            "難易度を選択",
            [
                "英検準2級レベル（基礎・日常）",
                "英検2級レベル（標準・実務）",
                "英検準1級レベル（応用・専門）",
            ],
            index=1,
        )
    with col_scene:
        scene = st.selectbox(
            "場面・シチュエーションを選択",
            [
                "日常会話",
                "観光案内・受付対応",
                "ビジネス・IT実務",
                "ニュース・社会トピック",
            ],
            index=1,
        )

    # 2. 具体的なテーマ入力と速度設定
    topic = st.text_input(
        "具体的なテーマを入力してください",
        "駅で外国人観光客に電車の乗り換えを案内する",
    )
    speed = st.slider("読み上げ速度（%）", -30, 20, -10, step=5)
    rate_str = f"{speed:+d}%"

    if st.button("AIで教材を作成してDBに保存する", type="primary"):
        if not topic.strip():
            st.warning("テーマを入力してください。")
        else:
            with st.spinner(
                f"【{level} / {scene}】の教材と音声を作成中です..."
            ):
                try:
                    # 選択された「難易度」と「場面」をプロンプトに組み込む
                    prompt = f"""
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

                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite", contents=prompt
                    )
                    result_text = response.text

                    if "[ENGLISH]" in result_text and "[NOTES]" in result_text:
                        parts = result_text.split("[NOTES]")
                        english_part = parts[0].replace("[ENGLISH]", "").strip()
                        notes_part = parts[1].strip()
                    else:
                        english_part = result_text
                        notes_part = ""

                    # 音声生成（1行ごとに男女切り替え）
                    lines = english_part.splitlines()
                    audio_bytes = asyncio.run(
                        generate_dialogue_audio_bytes(lines, rate_str)
                    )

                    # DB保存時のテーマ名に難易度と場面のタグを自動付与
                    saved_topic = f"[{level.split('（')[0]} / {scene}] {topic}"
                    saved_id = save_lesson(
                        saved_topic,
                        english_part,
                        notes_part,
                        rate_str,
                        audio_bytes,
                    )
                    st.success(
                        f"データベースに保存しました！（教材ID: {saved_id}）"
                    )

                    st.subheader("英会話スクリプト")
                    st.write(english_part)
                    st.audio(audio_bytes, format="audio/mp3")

                    if notes_part:
                        st.subheader("長文読解・和訳・聞き返し＆発音ポイント")
                        st.write(notes_part)

                except Exception as e:
                    if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                        st.warning(
                            "アクセスが集中しています。1分ほど待ってから再度お試しください。"
                        )
                    else:
                        st.error(f"エラーが発生しました: {e}")

# ==========================================
# タブ1：新規作成＆DB保存
# ==========================================
#with tab1:
#    topic = st.text_input(
#        "学習テーマを入力してください",
#        "駅で外国人観光客に電車の乗り換えを案内する",
#    )
#    speed = st.slider("読み上げ速度（%）", -30, 20, -10, step=5)
#    rate_str = f"{speed:+d}%"
#
#    if st.button("AIで教材を作成してDBに保存する", type="primary"):
#        if not topic.strip():
#            st.warning("テーマを入力してください。")
#        else:
#            with st.spinner("AIがスクリプトと男女の掛け合い音声を作成中です..."):
#                try:
#                    prompt = f"""
#                    テーマ「{topic}」に沿った、実用的な英会話スクリプト（4往復程度）を作成してください。
#                    以下の形式で出力してください。
#
#                    [ENGLISH]
#                    （英語の会話文のみを記載。話者名A: B:は含めず、セリフだけを1行ずつ改行して並べる）
#
#                    [JAPANESE_AND_NOTES]
#                    （日本語訳と、聞き取りのポイント・聞き返しの便利フレーズ解説を記載）
#                    """
#                    response = client.models.generate_content(
#                        model="gemini-3.5-flash-lite", contents=prompt
#                    )
#                    result_text = response.text
#
#                    if (
#                        "[ENGLISH]" in result_text
#                        and "[JAPANESE_AND_NOTES]" in result_text
#                    ):
#                        parts = result_text.split("[JAPANESE_AND_NOTES]")
#                        english_part = parts[0].replace("[ENGLISH]", "").strip()
#                        notes_part = parts[1].strip()
#                    else:
#                        english_part = result_text
#                        notes_part = ""
#
#                    # 音声生成（1行ごとに男女切り替え）
#                    lines = english_part.splitlines()
#                    audio_bytes = asyncio.run(
#                        generate_dialogue_audio_bytes(lines, rate_str)
#                    )
#
#                    # PostgreSQLへ保存
#                    saved_id = save_lesson(
#                        topic, english_part, notes_part, rate_str, audio_bytes
#                    )
#                    st.success(
#                        f"データベースに保存しました！（教材ID: {saved_id}）"
#                    )
#
#                    st.subheader("英会話スクリプト")
#                    st.write(english_part)
#                    st.audio(audio_bytes, format="audio/mp3")
#
#                    if notes_part:
#                        st.subheader("和訳・聞き取り＆聞き返しポイント")
#                        st.write(notes_part)
#
#                except Exception as e:
#                    if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
#                        st.warning(
#                            "アクセスが集中しています。1分ほど待ってから再度お試しください。"
#                        )
#                    else:
#                        st.error(f"エラーが発生しました: {e}")
#######################################################################################################

# ==========================================
# タブ2：DB保存済み一覧と即時再生
# ==========================================
with tab2:
    st.subheader("保存された教材一覧")
    try:
        lessons = fetch_all_lessons()
        if not lessons:
            st.info(
                "まだ保存された教材がありません。「新規教材を作成・保存」タブから作成してください。"
            )
        else:
            # 一覧から選択するセレクトボックス
            options = {
                f"[{'習得済' if row['is_mastered'] else '未習得'}] ID:{row['id']} - {row['topic']} ({row['created_at'].strftime('%Y-%m-%d %H:%M')})": row[
                    "id"
                ]
                for row in lessons
            }
            selected_label = st.selectbox("復習する教材を選択", list(options.keys()))
            selected_id = options[selected_label]

            # 選択された教材の詳細と音声データをDBから取得
            detail = fetch_lesson_detail(selected_id)
            if detail:
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.markdown(f"### テーマ：{detail['topic']}")
                with col2:
                    btn_label = (
                        "未習得に戻す"
                        if detail["is_mastered"]
                        else "習得済みにする"
                    )
                    if st.button(btn_label, key=f"toggle_{detail['id']}"):
                        toggle_mastered(detail["id"], detail["is_mastered"])
                        st.rerun()

                st.write(f"生成時の速度設定: {detail['speech_rate']}")

                # DBのBYTEAカラムから音声を直接再生（API消費なし）
                if detail["audio_data"]:
                    st.audio(bytes(detail["audio_data"]), format="audio/mp3")

                st.markdown("#### 英会話スクリプト")
                st.write(detail["english_script"])

                if detail["japanese_notes"]:
                    with st.expander("和訳・聞き取りポイントを表示する", expanded=True):
                        st.write(detail["japanese_notes"])

    except Exception as e:
        st.error(f"データベース接続エラー: {e}")
