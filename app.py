import os
import io
import warnings
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Workspace rule: 모든 CSV는 CP-949로 읽기
DATA_FILE_SUM = "202508_202508_연령별인구현황_월간_남녀합계.csv"
DATA_FILE_SEX = "202508_202508_연령별인구현황_월간_남녀구분.csv"


@st.cache_data(show_spinner=False)
def load_csv_cp949(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        st.error(f"파일을 찾을 수 없습니다: {path}")
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, encoding="cp949")
        return df
    except UnicodeDecodeError:
        # 일부 환경에서 BOM/인코딩 이슈 방어
        with open(path, "rb") as f:
            raw = f.read()
        text = raw.decode("cp949", errors="replace")
        return pd.read_csv(io.StringIO(text))


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    # 열 이름 양끝 공백 제거 및 통일
    df = df.rename(columns={c: c.strip() for c in df.columns})
    return df


def detect_region_column(df: pd.DataFrame) -> str | None:
    # 첫 열이 대개 지역명과 코드가 함께 들어있음
    if df.empty:
        return None
    first_col = df.columns[0]
    return first_col


def melt_age_columns(df: pd.DataFrame) -> pd.DataFrame:
    # 나이 열은 "..._0세" ~ "..._100세 이상" 과 같은 패턴으로 존재
    region_col = detect_region_column(df)
    if region_col is None:
        return df

    # 나이 관련 열만 선별
    age_cols = [c for c in df.columns if ("0" in c or "1" in c or "2" in c or "3" in c or "4" in c or "5" in c or "6" in c or "7" in c or "8" in c or "9" in c) and ("세" in c or "歲" in c or "\uc138" in c)]
    # 만약 위 탐지가 실패하면, 두 번째 열 이후 전부를 시도
    if len(age_cols) < 5:
        age_cols = df.columns[1:]

    id_vars = [region_col]
    value_vars = [c for c in age_cols if c != region_col]
    long_df = df.melt(id_vars=id_vars, value_vars=value_vars, var_name="age_label", value_name="population")

    # 숫자 변환 (천 단위 콤마 제거)
    long_df["population"] = (
        long_df["population"].astype(str).str.replace(",", "", regex=False).str.replace(" ", "", regex=False)
    )
    long_df["population"] = pd.to_numeric(long_df["population"], errors="coerce")

    # 연령 숫자 추출
    def parse_age(a: str) -> int:
        if pd.isna(a):
            return np.nan
        s = str(a)
        # "100세 이상" 처리
        if "100" in s:
            return 100
        # 일반 ".._35세" 형태에서 숫자만 추출
        digits = "".join(ch for ch in s if ch.isdigit())
        return int(digits) if digits else np.nan

    long_df["age"] = long_df["age_label"].apply(parse_age)
    long_df = long_df.dropna(subset=["age"])  # 나이 파싱 실패 행 제거
    long_df["age"] = long_df["age"].astype(int)
    long_df = long_df.rename(columns={region_col: "region"})

    # 지역 텍스트 정리 (예: "전국  (0000000000)" → "전국")
    long_df["region"] = long_df["region"].astype(str).str.replace(r"\s*\(.*\)$", "", regex=True).str.strip()

    return long_df


def melt_age_sex_columns(df: pd.DataFrame) -> pd.DataFrame:
    """남녀구분 원본에서 연령별 남/여 값을 긴 형태로 변환한다.
    - 가정: 열 이름 안에 연령(..세)과 성별 키워드(남,여)가 함께 존재하거나,
      최소한 성별 키워드가 포함되어 있다.
    """
    if df.empty:
        return df

    region_col = detect_region_column(df)
    if region_col is None:
        return pd.DataFrame()

    cols = [c for c in df.columns if c != region_col]
    # 남/여 후보 식별
    male_like = [c for c in cols if ("남" in c)]
    female_like = [c for c in cols if ("여" in c)]

    # 모든 값 천단위 콤마 제거 준비를 위해 melt
    long_df = df.melt(id_vars=[region_col], value_vars=cols, var_name="col", value_name="population")

    # 성별 라벨 추출
    def extract_sex(col: str) -> str:
        if "남" in col and "여" not in col:
            return "남자"
        if "여" in col and "남" not in col:
            return "여자"
        # 모호하면 빈값
        return ""

    long_df["sex"] = long_df["col"].apply(extract_sex)

    # 연령 숫자 추출 (100세 이상 포함)
    def parse_age_from_col(col: str) -> int | float:
        if "100" in col:
            return 100
        digits = "".join(ch for ch in col if ch.isdigit())
        return int(digits) if digits else np.nan

    long_df["age"] = long_df["col"].apply(parse_age_from_col)
    long_df = long_df.dropna(subset=["age"])  # 나이 없는 열 제외
    long_df["age"] = long_df["age"].astype(int)

    # 값 숫자화
    long_df["population"] = (
        long_df["population"].astype(str).str.replace(",", "", regex=False).str.replace(" ", "", regex=False)
    )
    long_df["population"] = pd.to_numeric(long_df["population"], errors="coerce").fillna(0)

    # 지역명 정리
    long_df = long_df.rename(columns={region_col: "region"})
    long_df["region"] = long_df["region"].astype(str).str.replace(r"\s*\(.*\)$", "", regex=True).str.strip()

    # 성별 라벨 없으면 제거
    long_df = long_df[long_df["sex"] != ""]

    return long_df[["region", "age", "sex", "population"]]


def load_and_prepare():
    df_sum = load_csv_cp949(DATA_FILE_SUM)
    df_sex = load_csv_cp949(DATA_FILE_SEX)
    if df_sum.empty and df_sex.empty:
        return pd.DataFrame(), pd.DataFrame()

    df_sum = standardize_columns(df_sum)
    df_sex = standardize_columns(df_sex)

    long_sum = melt_age_columns(df_sum)
    # 남녀구분 데이터를 실제 성별 컬럼 포함 긴 형태로 구성 시도
    long_sex = melt_age_sex_columns(df_sex)

    return long_sum, long_sex


def render_sidebar_filters(df: pd.DataFrame):
    st.sidebar.header("필터")
    regions = sorted(df["region"].unique().tolist()) if not df.empty else []
    default_region = "전국" if "전국" in regions else (regions[0] if regions else None)
    region = st.sidebar.selectbox("지역 선택", regions, index=(regions.index(default_region) if default_region in regions else 0) if regions else 0)

    age_min = int(df["age"].min()) if not df.empty else 0
    age_max = int(df["age"].max()) if not df.empty else 100
    age_range = st.sidebar.slider("연령 범위", min_value=age_min, max_value=age_max, value=(0, 100), step=1)
    return region, age_range


def plot_population_pyramid(df_sex_long: pd.DataFrame, region: str, age_range: tuple[int, int]):
    # df_sex_long는 성별 구분이 포함된 긴 형태를 기대하지만, 원본 구조를 확정할 수 없어 대안:
    # 남녀합계(long_sum)만 있는 경우에도 좌우 동일 막대로 피라미드 비주얼을 제공
    subset = df_sex_long[df_sex_long["region"] == region] if "region" in df_sex_long.columns else pd.DataFrame()
    if subset.empty and not df_sex_long.empty:
        subset = df_sex_long.copy()

    # 성별 구분이 없으면 합계로 대체
    has_sex = ("sex" in subset.columns) and (subset["sex"].notna().any())
    males = subset.copy()
    females = subset.copy()
    if has_sex:
        males = subset[subset["sex"].str.contains("남", na=False)].copy()
        females = subset[subset["sex"].str.contains("여", na=False)].copy()
    else:
        males["sex"] = "남자(합계 추정)"
        females["sex"] = "여자(합계 추정)"

    males = males[(males["age"] >= age_range[0]) & (males["age"] <= age_range[1])]
    females = females[(females["age"] >= age_range[0]) & (females["age"] <= age_range[1])]

    males_sorted = males.sort_values("age")
    females_sorted = females.sort_values("age")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=-males_sorted["population"],
            y=males_sorted["age"],
            name="남자",
            orientation="h",
            marker_color="#4C78A8",
            hovertemplate="남자 %{y}세: %{x:,.0f}명<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=females_sorted["population"],
            y=females_sorted["age"],
            name="여자",
            orientation="h",
            marker_color="#F58518",
            hovertemplate="여자 %{y}세: %{x:,.0f}명<extra></extra>",
        )
    )

    fig.update_layout(
        barmode="relative",
        title=f"인구 피라미드 - {region}",
        xaxis_title="인구수",
        yaxis_title="연령(세)",
        xaxis=dict(tickformat=",", zeroline=True),
        bargap=0.05,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        font=dict(family="Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, Arial", size=12),
    )
    return fig


def plot_age_distribution(df_long: pd.DataFrame, region: str, age_range: tuple[int, int]):
    sub = df_long[(df_long["region"] == region) & (df_long["age"].between(age_range[0], age_range[1]))]
    sub = sub.groupby("age", as_index=False)["population"].sum()
    fig = px.line(sub, x="age", y="population", markers=True, title=f"연령 분포 - {region}")
    fig.update_layout(template="plotly_white", xaxis_title="연령(세)", yaxis_title="인구수", font=dict(family="Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, Arial", size=12))
    return fig


def plot_region_totals(df_long: pd.DataFrame, age_range: tuple[int, int]):
    sub = df_long[df_long["age"].between(age_range[0], age_range[1])]
    totals = sub.groupby("region", as_index=False)["population"].sum().sort_values("population", ascending=False)
    fig = px.bar(totals, x="region", y="population", title="지역별 인구 합계", color="population", color_continuous_scale="Blues")
    fig.update_layout(template="plotly_white", xaxis_title="지역", yaxis_title="인구수", font=dict(family="Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, Arial", size=12))
    fig.update_xaxes(tickangle=45)
    return fig


def main():
    st.set_page_config(page_title="연령별 인구 현황", layout="wide")
    st.title("연령별 인구 현황 시각화")
    st.caption("데이터 인코딩: CP-949 | 시각화: Plotly (pyplot 미사용)")

    long_sum, long_sex = load_and_prepare()

    if long_sum.empty and long_sex.empty:
        st.stop()

    # 성별 데이터가 없으면 합계 기반으로 대체
    base_df = long_sex if not long_sex.empty else long_sum

    region, age_range = render_sidebar_filters(base_df)

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("인구 피라미드")
        pyramid_fig = plot_population_pyramid(base_df, region, age_range)
        st.plotly_chart(pyramid_fig, use_container_width=True)

    with col2:
        st.subheader("연령 분포")
        age_fig = plot_age_distribution(long_sum if not long_sum.empty else base_df, region, age_range)
        st.plotly_chart(age_fig, use_container_width=True)

    st.subheader("지역별 인구 합계 비교")
    totals_fig = plot_region_totals(long_sum if not long_sum.empty else base_df, age_range)
    st.plotly_chart(totals_fig, use_container_width=True)

    # 데이터 미리보기
    with st.expander("원본/전처리 데이터 미리보기"):
        st.write("남녀합계(롱형):", (long_sum.head() if not long_sum.empty else "없음"))
        st.write("남녀구분(롱형):", (long_sex.head() if not long_sex.empty else "없음"))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()


