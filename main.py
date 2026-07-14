import os
import re
import urllib.request
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from wordcloud import WordCloud
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# =========================================================
# 기본 설정
# =========================================================
st.set_page_config(page_title="유튜브 댓글 분석기", page_icon="🎬", layout="wide")

# 시스템에 설치되어 있을 수 있는 한글 폰트 후보 경로들
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]

# 시스템 폰트를 못 찾을 경우 앱이 직접 내려받아 쓰는 예비 폰트
FONT_DOWNLOAD_URL = (
    "https://raw.githubusercontent.com/googlefonts/nanum-gothic/main/fonts/ttf/NanumGothic-Regular.ttf"
)
LOCAL_FONT_PATH = os.path.join(os.path.dirname(__file__), "NanumGothic-Regular.ttf")


@st.cache_resource(show_spinner=False)
def get_font_path():
    """사용 가능한 한글 폰트 경로를 찾아 반환. 없으면 다운로드해서 로컬에 저장."""
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return path

    if os.path.exists(LOCAL_FONT_PATH):
        return LOCAL_FONT_PATH

    try:
        urllib.request.urlretrieve(FONT_DOWNLOAD_URL, LOCAL_FONT_PATH)
        return LOCAL_FONT_PATH
    except Exception:
        return None


FONT_PATH = get_font_path()

if FONT_PATH:
    # matplotlib(막대그래프, 원그래프 등)에도 한글 폰트를 등록
    fm.fontManager.addfont(FONT_PATH)
    FONT_NAME = fm.FontProperties(fname=FONT_PATH).get_name()
    plt.rcParams["font.family"] = FONT_NAME
    plt.rcParams["axes.unicode_minus"] = False
else:
    FONT_NAME = None
    st.warning(
        "한글 폰트를 불러오지 못했습니다. 워드클라우드/그래프의 한글이 깨질 수 있어요. "
        "네트워크 상태를 확인하거나 잠시 후 새로고침 해주세요."
    )

STOPWORDS = set("""
그리고 그런데 그래서 하지만 이거 저거 그거 진짜 정말 완전 그냥 너무 정도
이런 저런 그런 이거는 저거는 것들 수도 등등 그것 저것 이것 우리 당신
이런거 저런거 그런거 근데 아니 아니요 진짜로 완전히 그니까 이제 지금
""".split())

POSITIVE_WORDS = set("""
좋아요 최고 대박 감사 사랑 재밌 재미 멋지다 멋져요 감동 응원 화이팅
훌륭 존예 존잘 꿀잼 힐링 행복 미쳤다 소름 완벽 짱 귀엽 예쁘다 굿
""".split())

NEGATIVE_WORDS = set("""
싫어요 별로 최악 실망 노잼 지루 짜증 화나요 화남 슬프다 아쉽다 후회
그만 노답 불편 답답 실패 불쾌 별루 최저
""".split())


# =========================================================
# 유틸 함수
# =========================================================
def get_video_id(url_or_id: str) -> str:
    """유튜브 URL 또는 영상 ID에서 video_id 추출"""
    patterns = [r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})"]
    for p in patterns:
        m = re.search(p, url_or_id)
        if m:
            return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url_or_id.strip()):
        return url_or_id.strip()
    return ""


def clean_text(text: str) -> str:
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^가-힣a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_korean(text: str):
    """형태소 분석기 없이 2글자 이상 한글 단어를 추출하는 간단한 토크나이저"""
    words = re.findall(r"[가-힣]{2,}", text)
    return [w for w in words if w not in STOPWORDS]


def simple_sentiment(text: str) -> str:
    pos = sum(1 for w in POSITIVE_WORDS if w in text)
    neg = sum(1 for w in NEGATIVE_WORDS if w in text)
    if pos > neg:
        return "긍정"
    elif neg > pos:
        return "부정"
    return "중립"


@st.cache_data(show_spinner=False)
def fetch_comments(api_key: str, video_id: str, max_comments: int = 500):
    youtube = build("youtube", "v3", developerKey=api_key)
    comments = []
    next_page_token = None

    while len(comments) < max_comments:
        try:
            response = youtube.commentThreads().list(
                part="snippet",
                videoId=video_id,
                maxResults=min(100, max_comments - len(comments)),
                pageToken=next_page_token,
                order="relevance",
                textFormat="plainText",
            ).execute()
        except HttpError as e:
            st.error(f"유튜브 API 오류가 발생했습니다: {e}")
            break

        for item in response.get("items", []):
            snippet = item["snippet"]["topLevelComment"]["snippet"]
            comments.append(
                {
                    "author": snippet.get("authorDisplayName", ""),
                    "text": snippet.get("textDisplay", ""),
                    "likeCount": snippet.get("likeCount", 0),
                    "publishedAt": snippet.get("publishedAt", ""),
                }
            )

        next_page_token = response.get("nextPageToken")
        if not next_page_token:
            break

    return comments[:max_comments]


def make_wordcloud(freq: dict):
    # 원형 마스크 생성 (동그란 워드클라우드)
    x, y = np.ogrid[:600, :600]
    circle_mask = (x - 300) ** 2 + (y - 300) ** 2 > 290 ** 2
    mask = np.where(circle_mask, 255, 0).astype(np.uint8)

    palette = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#FFA502", "#7BCFA1", "#B983FF", "#FF7EB6"]

    def color_func(word, font_size, position, orientation, random_state=None, **kwargs):
        return palette[hash(word) % len(palette)]

    wc = WordCloud(
        font_path=FONT_PATH,
        width=600,
        height=600,
        background_color="white",
        mask=mask,
        max_words=150,
        prefer_horizontal=0.9,
        color_func=color_func,
        relative_scaling=0.4,
        min_font_size=8,
    ).generate_from_frequencies(freq)

    return wc


# =========================================================
# 사이드바 - 입력
# =========================================================
st.sidebar.title("🎬 설정")

# secrets.toml에 저장된 키를 우선 사용, 없으면 직접 입력받음
default_key = st.secrets.get("YOUTUBE_API_KEY", "")
api_key = st.sidebar.text_input(
    "YouTube API Key",
    value=default_key,
    type="password",
    help="Streamlit Cloud의 Settings > Secrets에 YOUTUBE_API_KEY를 등록해두면 자동으로 채워집니다.",
)

video_input = st.sidebar.text_input("영상 URL 또는 ID", placeholder="https://www.youtube.com/watch?v=...")
max_comments = st.sidebar.slider("가져올 댓글 수", min_value=50, max_value=1000, value=300, step=50)
run_btn = st.sidebar.button("🔍 댓글 분석 시작", type="primary", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.caption("만든 학생/선생님을 위한 팁: 댓글 수가 많을수록 API 할당량을 더 많이 소모해요.")

# =========================================================
# 메인 화면
# =========================================================
st.title("🎬 유튜브 댓글 분석기")
st.caption("댓글을 가져와 감정 분석과 워드클라우드로 시각화합니다.")

if "df" not in st.session_state:
    st.session_state.df = None

if run_btn:
    if not api_key:
        st.error("YouTube API Key를 입력해주세요.")
    elif not video_input:
        st.error("영상 URL 또는 ID를 입력해주세요.")
    else:
        video_id = get_video_id(video_input)
        if not video_id:
            st.error("올바른 유튜브 URL 또는 영상 ID가 아닙니다.")
        else:
            with st.spinner("댓글을 가져오는 중입니다..."):
                raw_comments = fetch_comments(api_key, video_id, max_comments)

            if not raw_comments:
                st.warning("댓글을 가져오지 못했습니다. 댓글이 비활성화된 영상이거나 API 키를 확인해주세요.")
            else:
                df = pd.DataFrame(raw_comments)
                df["clean_text"] = df["text"].apply(clean_text)
                df["sentiment"] = df["clean_text"].apply(simple_sentiment)
                st.session_state.df = df
                st.success(f"댓글 {len(df)}개를 가져왔습니다!")

# =========================================================
# 결과 표시
# =========================================================
df = st.session_state.df

if df is not None:
    # ---- 요약 지표 ----
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("총 댓글 수", f"{len(df):,}개")
    col2.metric("평균 좋아요", f"{df['likeCount'].mean():.1f}개")
    pos_ratio = (df["sentiment"] == "긍정").mean() * 100
    col3.metric("긍정 댓글 비율", f"{pos_ratio:.1f}%")
    neg_ratio = (df["sentiment"] == "부정").mean() * 100
    col4.metric("부정 댓글 비율", f"{neg_ratio:.1f}%")

    tab1, tab2, tab3 = st.tabs(["☁️ 워드클라우드", "📊 감정 분석", "📋 댓글 데이터"])

    # ---- 워드클라우드 탭 ----
    with tab1:
        all_tokens = []
        for text in df["clean_text"]:
            all_tokens.extend(tokenize_korean(text))

        if not all_tokens:
            st.info("워드클라우드를 만들 만한 한글 단어가 충분하지 않습니다.")
        elif not FONT_PATH:
            st.error("한글 폰트를 불러오지 못해 워드클라우드를 생성할 수 없습니다. 잠시 후 새로고침 해주세요.")
        else:
            freq = Counter(all_tokens)

            wc_col, bar_col = st.columns([3, 2])

            with wc_col:
                wc = make_wordcloud(dict(freq))
                fig, ax = plt.subplots(figsize=(6, 6))
                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                st.pyplot(fig)

                # 다운로드 버튼
                wc.to_file("wordcloud.png")
                with open("wordcloud.png", "rb") as f:
                    st.download_button(
                        "🖼️ 워드클라우드 이미지 다운로드",
                        data=f,
                        file_name="wordcloud.png",
                        mime="image/png",
                        use_container_width=True,
                    )

            with bar_col:
                st.markdown("**자주 등장한 단어 TOP 15**")
                top15 = freq.most_common(15)
                top_df = pd.DataFrame(top15, columns=["단어", "빈도수"])
                fig2, ax2 = plt.subplots(figsize=(5, 6))
                ax2.barh(top_df["단어"][::-1], top_df["빈도수"][::-1], color="#4ECDC4")
                ax2.set_xlabel("빈도수")
                plt.rcParams["font.family"] = FONT_NAME if FONT_NAME else "sans-serif"
                st.pyplot(fig2)

    # ---- 감정 분석 탭 ----
    with tab2:
        sentiment_counts = df["sentiment"].value_counts()
        c1, c2 = st.columns([1, 1])

        with c1:
            fig3, ax3 = plt.subplots()
            plt.rcParams["font.family"] = FONT_NAME if FONT_NAME else "sans-serif"
            colors = {"긍정": "#4ECDC4", "중립": "#B0B0B0", "부정": "#FF6B6B"}
            ax3.pie(
                sentiment_counts.values,
                labels=sentiment_counts.index,
                autopct="%1.1f%%",
                colors=[colors.get(s, "#999999") for s in sentiment_counts.index],
                startangle=90,
            )
            ax3.axis("equal")
            st.pyplot(fig3)

        with c2:
            st.markdown("**감정별 좋아요 많은 댓글 예시**")
            for label in ["긍정", "부정"]:
                sub = df[df["sentiment"] == label].sort_values("likeCount", ascending=False)
                if not sub.empty:
                    top = sub.iloc[0]
                    st.markdown(f"- **[{label}]** {top['text'][:80]} (👍 {top['likeCount']})")

        st.caption(
            "※ 감정 분석은 간단한 단어 사전 기반 방식이라 정확도에 한계가 있습니다. "
            "수업용 참고 자료로 활용해주세요."
        )

    # ---- 데이터 탭 ----
    with tab3:
        st.dataframe(
            df[["author", "text", "likeCount", "publishedAt", "sentiment"]],
            use_container_width=True,
            height=500,
        )
        csv = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📥 CSV로 다운로드",
            data=csv,
            file_name="youtube_comments.csv",
            mime="text/csv",
        )
else:
    st.info("왼쪽 사이드바에서 영상 URL을 입력하고 '댓글 분석 시작' 버튼을 눌러주세요.")
