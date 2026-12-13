import os
import re
import time
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="화학 원소 탐구 대시보드", page_icon="🧪", layout="wide")

CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "periodic_table_cache.csv")

CLEAN_COLS = [
    "Z", "Symbol", "Element", "Name_origin", "Group", "Period", "Block",
    "Atomic_weight", "Density", "Melting_point", "Boiling_point",
    "Specific_heat_capacity", "Electronegativity", "Abundance_crust",
    "Origin", "Phase",
]
NUMERIC_COLS = [
    "Z", "Group", "Period", "Atomic_weight", "Density", "Melting_point",
    "Boiling_point", "Specific_heat_capacity", "Electronegativity", "Abundance_crust",
]

BLOCK_COLORS = {
    "s-block": "#257de0",
    "p-block": "#f47230",
    "d-block": "#00b894",
    "f-block": "#f2a600",
}
BLOCK_EMOJI = {
    "s-block": "🟦",
    "p-block": "🟧",
    "d-block": "🟩",
    "f-block": "🟨",
}

COLUMN_LABELS = {
    "Z": "원자번호 (Z)",
    "Group": "족 (Group)",
    "Period": "주기 (Period)",
    "Atomic_weight": "원자량 Atomic Weight (Da)",
    "Density": "밀도 Density (g/cm³)",
    "Melting_point": "녹는점 Melting Point (K)",
    "Boiling_point": "끓는점 Boiling Point (K)",
    "Specific_heat_capacity": "비열 Specific Heat Capacity (J/g·K)",
    "Electronegativity": "전기음성도 Electronegativity (Pauling Scale)",
    "Abundance_crust": "지각 내 존재비 Abundance (mg/kg)",
}


def label_for(col):
    return COLUMN_LABELS.get(col, col)


def inject_custom_css():
    st.markdown(
        """
        <style>
        html, body, [class*="css"] {
            font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
        }
        div[data-testid="stMetric"] {
            background: #f9f9f9;
            border: 1px solid rgba(11, 11, 11, 0.10);
            border-radius: 12px;
            padding: 1rem 1rem 0.6rem 1rem;
        }
        div[data-testid="stMetricLabel"] {
            color: #666666;
        }
        div[data-testid="stButton"] > button,
        div[data-testid="stDownloadButton"] > button {
            border-radius: 8px;
            font-weight: 600;
        }
        section[data-testid="stSidebar"] {
            background: #f9f9f9;
            border-right: 1px solid rgba(11, 11, 11, 0.10);
        }
        div[data-testid="stDataFrame"] {
            border-radius: 10px;
            overflow: hidden;
            border: 1px solid rgba(11, 11, 11, 0.10);
        }
        h1, h2, h3 {
            color: #191919;
        }
        .hero-banner {
            background: linear-gradient(135deg, #257de0 0%, #00b894 100%);
            padding: 2.2rem 2rem;
            border-radius: 16px;
            margin-bottom: 1.2rem;
            color: #ffffff;
        }
        .hero-banner .hero-title {
            font-size: 2rem;
            font-weight: 800;
            line-height: 1.3;
        }
        .hero-banner .hero-sub {
            font-size: 1.02rem;
            margin-top: 0.5rem;
            opacity: 0.95;
        }
        .feature-card {
            background: #f9f9f9;
            border: 1px solid rgba(11, 11, 11, 0.10);
            border-radius: 12px;
            padding: 1rem 1.1rem;
            height: 100%;
            margin-bottom: 0.8rem;
        }
        .feature-card .f-icon { font-size: 1.6rem; }
        .feature-card .f-title { font-weight: 700; margin: 0.35rem 0 0.25rem 0; font-size: 1rem; }
        .feature-card .f-desc { font-size: 0.85rem; color: #666666; line-height: 1.4; }
        </style>
        """,
        unsafe_allow_html=True,
    )

# Selenium 불필요 (정적 페이지)
API_URL = "https://en.wikipedia.org/w/api.php"


@st.cache_data(ttl=3600, show_spinner="위키백과에서 주기율표 데이터를 가져오는 중...")
def load_periodic_table():
    headers = {
        "User-Agent": "SNU-F37206-FinalProject/1.0 (educational web-scraping coursework project)"
    }
    params = {
        "action": "parse",
        "page": "List_of_chemical_elements",
        "format": "json",
        "formatversion": "2",
        "prop": "text",
    }

    # 최대 3번 재시도
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=2.0, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))

    response = session.get(API_URL, params=params, headers=headers, timeout=15)
    response.raise_for_status()
    payload = response.json()
    if "parse" not in payload:
        raise ValueError(f"위키백과 API가 예상과 다른 응답을 반환했습니다: {payload}")
    html_fragment = payload["parse"]["text"]
    soup = BeautifulSoup(html_fragment, "html.parser")

    # 행 100개 넘는 wikitable만 사용
    all_wikitables = soup.find_all("table", class_="wikitable")
    target_table = None
    for t in all_wikitables:
        if len(t.find_all("tr")) > 100:
            target_table = t
            break
    if target_table is None:
        raise ValueError(
            "주기율표 데이터 테이블을 찾지 못했습니다. "
            f"(status={response.status_code}, HTML 길이={len(html_fragment)}자, "
            f"wikitable 개수={len(all_wikitables)}, "
            f"각 wikitable 행 수={[len(t.find_all('tr')) for t in all_wikitables]}) "
            "— 위키백과 쪽 일시적 문제일 수 있으니 '다시 불러오기' 버튼을 눌러보세요."
        )

    rows = target_table.find_all("tr")

    # 첫 행은 제목 행이라 건너뜀
    header_row_idx = None
    for i, row in enumerate(rows[:5]):
        texts = [c.get_text(" ", strip=True) for c in row.find_all(["th", "td"])]
        if any("Atomic" in txt for txt in texts):
            header_row_idx = i
            break
    if header_row_idx is None:
        raise ValueError("헤더 행을 찾지 못했습니다.")

    header_cells = [c.get_text(" ", strip=True) for c in rows[header_row_idx].find_all(["th", "td"])]

    data = []
    for row in rows[header_row_idx + 1:]:
        cells = [td.get_text(" ", strip=True) for td in row.find_all(["td", "th"])]
        if len(cells) == len(header_cells):
            data.append(cells)

    df = pd.DataFrame(data, columns=header_cells)
    df.columns = CLEAN_COLS
    return df


def clean_numeric(raw):
    if pd.isna(raw):
        return np.nan
    s = str(raw)
    s = re.sub(r"[\s ⁠​]+", "", s)  # 공백류 전부 제거
    # 알파벳이 섞인 각주 괄호는 먼저 제거
    s = re.sub(r"\[[^\]]*[a-zA-Z][^\]]*\]", "", s)
    s = re.sub(r"\([^)]*[a-zA-Z][^)]*\)", "", s)
    if s in ("", "–", "-", "—", "?", "N/A"):
        return np.nan

    number_pattern = r"[0-9]*\.?[0-9]+"

    # 괄호 밖 숫자 우선
    outside = re.sub(r"\[[^\]]*\]|\([^)]*\)", "", s)
    m = re.search(number_pattern, outside)
    if m:
        s = m.group(0)
    else:
        # 없으면 괄호 안 첫 숫자 사용
        m2 = re.search(number_pattern, s)
        s = m2.group(0) if m2 else ""

    if s == "":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _read_disk_cache():
    if not os.path.exists(CACHE_FILE):
        return None, None
    try:
        cached_df = pd.read_csv(CACHE_FILE)
        age_seconds = time.time() - os.path.getmtime(CACHE_FILE)
        return cached_df, age_seconds
    except Exception:
        return None, None


def _write_disk_cache(df):
    try:
        df.to_csv(CACHE_FILE, index=False)
    except Exception:
        pass


def get_clean_df():
    # data_status 기록 위해 캐시 안 함
    try:
        df = load_periodic_table().copy()
        for col in NUMERIC_COLS:
            df[col] = df[col].apply(clean_numeric)
        _write_disk_cache(df)
        st.session_state["data_status"] = {"source": "live", "checked_at": time.time()}
        return df
    except Exception as live_error:
        cached_df, age_seconds = _read_disk_cache()
        if cached_df is not None:
            st.session_state["data_status"] = {
                "source": "cache", "age_seconds": age_seconds, "error": str(live_error),
            }
            return cached_df
        st.session_state["data_status"] = {"source": "error", "error": str(live_error)}
        raise


def render_data_status_badge():
    status = st.session_state.get("data_status")
    if status is None:
        return
    if status["source"] == "live":
        st.caption("🟢 위키백과에서 방금 실시간으로 가져온 데이터입니다.")
    elif status["source"] == "cache":
        age_min = int(status["age_seconds"] // 60)
        st.caption(
            f"🟡 실시간 요청에 실패해 약 {age_min}분 전에 저장해둔 로컬 캐시(`periodic_table_cache.csv`)를 "
            "대신 사용 중입니다."
        )


def expand_parentheses(formula):
    pattern = re.compile(r"\(([A-Za-z0-9]+)\)(\d*)")
    while "(" in formula:
        def repl(m):
            group, mult = m.group(1), m.group(2)
            mult = int(mult) if mult else 1
            inner_tokens = re.findall(r"([A-Z][a-z]?)(\d*)", group)
            expanded = ""
            for sym, cnt in inner_tokens:
                cnt = int(cnt) if cnt else 1
                expanded += sym + str(cnt * mult)
            return expanded

        new_formula = pattern.sub(repl, formula)
        if new_formula == formula:
            break
        formula = new_formula
    return formula


def parse_formula(formula, df):
    expanded = expand_parentheses(formula.strip())
    tokens = re.findall(r"([A-Z][a-z]?)(\d*)", expanded)
    if not tokens or all(t[0] == "" for t in tokens):
        raise ValueError("화학식을 인식하지 못했습니다. 예: NaCl, H2O, C6H12O6")

    total_mass = 0.0
    breakdown = []
    for symbol, count in tokens:
        if symbol == "":
            continue
        count = int(count) if count else 1
        match = df[df["Symbol"] == symbol]
        if match.empty:
            raise ValueError(f"'{symbol}' 기호를 주기율표에서 찾을 수 없습니다.")
        mass = match.iloc[0]["Atomic_weight"]
        if pd.isna(mass):
            raise ValueError(f"'{symbol}'의 원자량 데이터가 없습니다.")
        total_mass += mass * count
        breakdown.append((symbol, count, mass, mass * count))
    return total_mass, breakdown


def build_position_map():
    pos = {}
    main_rows = {
        1: [1] + [None] * 16 + [2],
        2: [3, 4] + [None] * 10 + [5, 6, 7, 8, 9, 10],
        3: [11, 12] + [None] * 10 + [13, 14, 15, 16, 17, 18],
        4: list(range(19, 37)),
        5: list(range(37, 55)),
        6: [55, 56, 57] + list(range(72, 87)),
        7: [87, 88, 89] + list(range(104, 119)),
    }
    for period, zs in main_rows.items():
        for col, z in enumerate(zs, start=1):
            if z is not None:
                pos[z] = (period, col)
    for i, z in enumerate(range(58, 72)):
        pos[z] = (9, 4 + i)
    for i, z in enumerate(range(90, 104)):
        pos[z] = (10, 4 + i)
    return pos


# 페이지별 함수


def show_fetch_error(e):
    st.error(f"데이터를 불러오는 중 오류가 발생했습니다: {e}")
    if st.button("🔄 데이터 다시 불러오기", key=f"retry_{id(e)}"):
        load_periodic_table.clear()  # get_clean_df는 캐싱되지 않으므로 clear() 불필요
        st.rerun()


FEATURES = [
    ("📊", "주기율표 데이터", "위키백과에서 실시간으로 수집한 118개 원소의 전체 데이터를 표로 확인하고, 엑셀 파일로 내려받을 수 있어요."),
    ("📈", "원소 특성 분석", "원자번호에 따른 경향성, 속성 간 상관관계, 블록(s/p/d/f)별 분포를 그래프로 살펴볼 수 있어요."),
    ("🔍", "원소 검색", "클릭 가능한 주기율표에서 원하는 원소를 고르면 원자량, 녹는점, 끓는점 등 상세 정보가 바로 나와요."),
    ("🧮", "실험 계산기", "화학식을 입력해 분자량을 구하거나, 몰 농도, 희석 공식을 실제 원자량 데이터로 바로 계산할 수 있어요."),
    ("🤖", "원소 특성 예측", "다른 주기적 속성들을 바탕으로 녹는점, 끓는점, 밀도 같은 물리적 특성을 머신러닝으로 예측해볼 수 있어요."),
]


def page_home():
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🧪 화학 원소 탐구 대시보드</div>
            <div class="hero-sub">
                위키백과에서 실시간으로 수집한 118개 원소 데이터를 탐색하고,
                직접 실험 계산과 성질 예측까지 해볼 수 있는 화학 웹앱입니다.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "중간프로젝트1에서 만든 **Lab Calculator**(몰 농도, 희석, 화학식 계산기)를 확장해서, "
        "하드코딩된 원자량 대신 실제로 스크래핑한 주기율표 데이터를 사용하도록 다시 만들었습니다."
    )

    st.subheader("이 웹앱에서 할 수 있는 것")
    for i in range(0, len(FEATURES), 3):
        cols = st.columns(3)
        for col, (icon, title, desc) in zip(cols, FEATURES[i:i + 3]):
            col.markdown(
                f"""
                <div class="feature-card">
                    <div class="f-icon">{icon}</div>
                    <div class="f-title">{title}</div>
                    <div class="f-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    try:
        df = get_clean_df()
        render_data_status_badge()
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("수록된 원소 수", f"{df['Z'].notna().sum():.0f}개")
        col2.metric("고체 원소 수", f"{(df['Phase'] == 'solid').sum()}개")
        col3.metric("기체 원소 수", f"{(df['Phase'] == 'gas').sum()}개")
        col4.metric("원자량 데이터 보유", f"{df['Atomic_weight'].notna().sum()}개")
    except Exception as e:
        show_fetch_error(e)


def page_data():
    st.title("📊 주기율표 데이터")
    st.markdown("위키백과에서 실시간으로 가져온 118개 원소의 전체 데이터입니다. 엑셀 파일로도 내려받을 수 있어요.")

    try:
        df = get_clean_df()
    except Exception as e:
        show_fetch_error(e)
        return

    render_data_status_badge()

    display_df = df.rename(columns=label_for)
    st.dataframe(display_df, use_container_width=True)

    st.subheader("엑셀로 내보내기")
    buffer = BytesIO()
    display_df.to_excel(buffer, index=False, engine="openpyxl")
    st.download_button(
        label="📥 전체 데이터 엑셀 다운로드",
        data=buffer.getvalue(),
        file_name="periodic_table.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def page_eda():
    st.title("📈 원소 특성 분석 (EDA)")
    try:
        df = get_clean_df()
    except Exception as e:
        show_fetch_error(e)
        return

    tab1, tab2, tab3 = st.tabs(["주기적 경향성", "상관관계", "블록별 분포"])

    with tab1:
        prop = st.selectbox(
            "확인할 속성 선택",
            ["Atomic_weight", "Density", "Melting_point", "Boiling_point", "Electronegativity"],
            format_func=label_for,
        )
        fig = px.scatter(
            df, x="Z", y=prop, color="Block", hover_name="Element",
            color_discrete_map=BLOCK_COLORS,
            category_orders={"Block": ["s-block", "p-block", "d-block", "f-block"]},
            labels={"Z": label_for("Z"), prop: label_for(prop)},
            title=f"원자번호(Z)에 따른 {label_for(prop)} 변화",
        )
        fig.update_layout(plot_bgcolor="#ffffff", paper_bgcolor="#ffffff")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        numeric_cols = [
            "Atomic_weight", "Density", "Melting_point", "Boiling_point",
            "Specific_heat_capacity", "Electronegativity",
        ]
        corr = df[numeric_cols].corr().rename(index=label_for, columns=label_for)
        # -1~1 값이라 diverging 스케일 사용
        diverging_scale = [[0.0, "#1757ac"], [0.5, "#efefef"], [1.0, "#ec4647"]]
        fig2 = px.imshow(
            corr, text_auto=".2f", title="수치형 속성 간 상관관계",
            color_continuous_scale=diverging_scale, zmin=-1, zmax=1,
        )
        fig2.update_layout(plot_bgcolor="#ffffff", paper_bgcolor="#ffffff")
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        fig3 = px.pie(
            df, names="Block", title="블록(s/p/d/f)별 원소 분포",
            color="Block", color_discrete_map=BLOCK_COLORS,
            category_orders={"Block": ["s-block", "p-block", "d-block", "f-block"]},
        )
        fig3.update_layout(paper_bgcolor="#ffffff")
        st.plotly_chart(fig3, use_container_width=True)


def render_element_detail(row):
    st.subheader(f'{row["Element"]} ({row["Symbol"]}) — 원자번호 {int(row["Z"])}')
    col1, col2 = st.columns(2)
    with col1:
        st.metric("기호", row["Symbol"])
        st.metric("원자번호", f'{row["Z"]:.0f}')
        st.metric("원자량 (Da)", row["Atomic_weight"] if pd.notna(row["Atomic_weight"]) else "데이터 없음")
        st.metric("블록", row["Block"])
    with col2:
        st.metric("녹는점 (K)", row["Melting_point"] if pd.notna(row["Melting_point"]) else "데이터 없음")
        st.metric("끓는점 (K)", row["Boiling_point"] if pd.notna(row["Boiling_point"]) else "데이터 없음")
        st.metric("전기음성도", row["Electronegativity"] if pd.notna(row["Electronegativity"]) else "데이터 없음")
        st.metric("상태(Phase)", row["Phase"])


def page_lookup():
    st.title("🔍 원소 검색")
    try:
        df = get_clean_df()
    except Exception as e:
        show_fetch_error(e)
        return

    z_to_row = df.set_index("Z").to_dict("index")

    if "selected_Z" not in st.session_state:
        st.session_state.selected_Z = 1

    st.markdown(
        "아래 주기율표에서 원소를 **클릭**하면 하단에 정보가 표시됩니다. "
        "(🟦 s-block, 🟧 p-block, 🟩 d-block, 🟨 f-block)"
    )

    pos = build_position_map()
    row_order = [1, 2, 3, 4, 5, 6, 7, None, 9, 10]
    for period in row_order:
        if period is None:
            st.write("")  # 표 사이 공백
            continue
        cols = st.columns(18)
        row_cells = {c: z for z, (p, c) in pos.items() if p == period}
        for col in range(1, 19):
            z = row_cells.get(col)
            if z is None:
                continue
            info = z_to_row.get(z)
            if info is None:
                continue
            emoji = BLOCK_EMOJI.get(info["Block"], "⬜")
            label = f'{emoji} {info["Symbol"]}'
            is_selected = z == st.session_state.selected_Z
            if cols[col - 1].button(
                label, key=f"elem_btn_{z}", use_container_width=True,
                type="primary" if is_selected else "secondary",
            ):
                st.session_state.selected_Z = z
                st.rerun()  # 즉시 재실행해 하이라이트 지연 방지

    st.markdown("---")

    element_names = df.sort_values("Z")["Element"].tolist()
    current_name = z_to_row[st.session_state.selected_Z]["Element"]
    element_name = st.selectbox(
        "또는 목록에서 선택하세요", element_names, index=element_names.index(current_name)
    )
    selected_z_from_box = df[df["Element"] == element_name].iloc[0]["Z"]
    if selected_z_from_box != st.session_state.selected_Z:
        st.session_state.selected_Z = selected_z_from_box
        st.rerun()  # 드롭다운 변경 시에도 하이라이트 동기화

    render_element_detail(z_to_row[st.session_state.selected_Z] | {"Z": st.session_state.selected_Z})


def page_calculator():
    st.title("🧮 실험 계산기")
    st.markdown("화학식을 입력해 분자량을 계산하거나, 몰 농도, 희석 공식을 바로 계산해보세요.")
    try:
        df = get_clean_df()
    except Exception as e:
        show_fetch_error(e)
        return

    calc_type = st.radio("계산 종류", ["분자량 계산", "몰 농도 (M = mol/L)", "희석 공식 (C1V1 = C2V2)"])

    if calc_type == "분자량 계산":
        formula = st.text_input("화학식 입력 (예: NaCl, H2O, C6H12O6, Ca(OH)2)", "NaCl")
        if formula:
            try:
                total_mass, breakdown = parse_formula(formula, df)
                st.success(f"{formula}의 분자량: **{total_mass:.3f} g/mol**")
                st.table(pd.DataFrame(breakdown, columns=["원소", "개수", "원자량", "소계"]))
            except ValueError as e:
                st.error(str(e))

    elif calc_type == "몰 농도 (M = mol/L)":
        formula = st.text_input("용질의 화학식", "NaCl", key="molarity_formula")
        mass_g = st.number_input("용질의 질량 (g)", min_value=0.0, value=5.0)
        volume_l = st.number_input("용액의 부피 (L)", min_value=0.0001, value=1.0)
        if formula:
            try:
                molar_mass, _ = parse_formula(formula, df)
                moles = mass_g / molar_mass
                molarity = moles / volume_l
                st.success(f"몰수: {moles:.4f} mol | 몰 농도: **{molarity:.4f} M**")
            except ValueError as e:
                st.error(str(e))

    else:  # 희석
        c1 = st.number_input("초기 농도 C1 (M)", min_value=0.0, value=1.0)
        v1 = st.number_input("초기 부피 V1 (mL)", min_value=0.0, value=10.0)
        c2 = st.number_input("목표 농도 C2 (M)", min_value=0.0001, value=0.1)
        v2 = c1 * v1 / c2
        st.success(f"필요한 최종 부피 V2: **{v2:.2f} mL** (추가해야 할 용매: {v2 - v1:.2f} mL)")


def page_ml():
    st.title("🤖 원소 특성 예측")
    st.markdown("다른 주기적 속성들을 바탕으로 원소의 물리적 특성을 머신러닝으로 예측해보세요.")
    try:
        df = get_clean_df()
    except Exception as e:
        show_fetch_error(e)
        return

    all_numeric = ["Atomic_weight", "Group", "Period", "Specific_heat_capacity",
                    "Electronegativity", "Density", "Melting_point", "Boiling_point"]

    target = st.selectbox(
        "예측할 속성", ["Melting_point", "Boiling_point", "Density"], format_func=label_for,
    )
    feature_options = [c for c in all_numeric if c != target]
    features = st.multiselect(
        "입력(예측에 사용할) 속성 선택", feature_options, default=feature_options[:3], format_func=label_for,
    )

    if len(features) == 0:
        st.warning("최소 1개 이상의 입력 속성을 선택하세요.")
        return

    model_df = df[features + [target]].dropna()
    st.write(f"학습에 사용 가능한 데이터: {len(model_df)}개 원소 (결측치 제외)")

    if len(model_df) < 10:
        st.warning("학습 데이터가 너무 적습니다. 다른 속성을 선택해보세요.")
        return

    X = model_df[features]
    y = model_df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)

    st.metric("R² Score", f"{r2:.3f}")
    st.caption("선택한 입력 속성들이 목표 속성의 변화를 얼마나 잘 설명하는지 나타내는 값 (1에 가까울수록 설명력이 높음)")

    fig = px.scatter(
        x=y_test, y=y_pred, labels={"x": "실제값", "y": "예측값"},
        title="실제값 vs 예측값",
    )
    fig.add_shape(
        type="line", x0=y_test.min(), y0=y_test.min(), x1=y_test.max(), y1=y_test.max(),
        line=dict(dash="dash"),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("직접 값을 입력해서 예측해보기")
    input_vals = {}
    for f in features:
        col_min, col_max = float(model_df[f].min()), float(model_df[f].max())
        input_vals[f] = st.slider(label_for(f), col_min, col_max, float(model_df[f].mean()))

    pred = model.predict(pd.DataFrame([input_vals]))[0]
    st.success(f"예측된 {label_for(target)}: **{pred:.2f}**")


def main():
    inject_custom_css()
    st.sidebar.title("🧪 화학/연구 탐구 웹앱")
    menu = st.sidebar.radio(
        "페이지 선택",
        ["홈", "주기율표 데이터", "원소 특성 분석", "원소 검색", "실험 계산기", "원소 특성 예측"],
    )

    if menu == "홈":
        page_home()
    elif menu == "주기율표 데이터":
        page_data()
    elif menu == "원소 특성 분석":
        page_eda()
    elif menu == "원소 검색":
        page_lookup()
    elif menu == "실험 계산기":
        page_calculator()
    elif menu == "원소 특성 예측":
        page_ml()


if __name__ == "__main__":
    main()
