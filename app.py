# =========================================================
# 交易預警與覆核平台  (Streamlit 網站主程式)
# 前台：顧客服務中心　後台：風控人員工作台（需登入）
# 資料來源：Kaggle IEEE-CIS Fraud Detection
# 模型：XGBoost + CatBoost + LightGBM 三模型 Rank 融合
# ---------------------------------------------------------
# 本機執行方式：在終端機輸入  streamlit run app.py
# =========================================================

import hmac
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------
# 0. 基本設定
# ---------------------------------------------------------
st.set_page_config(page_title="交易預警與覆核平台", layout="wide")

BANK_NAME = "模擬銀行"                      # 想換銀行名稱，改這裡就好

DATA_DIR = Path(__file__).parent          # 資料檔和 app.py 放在同一個資料夾
START_DATE = pd.Timestamp("2017-11-30")   # TransactionDT 的推估起點（與模型程式相同）

# 圖表配色（主色藍；風險等級用固定的狀態色，並一律搭配圖示與文字）
BLUE = "#257de0"
LEVEL_STYLE = {
    "高風險": {"color": "#dc3c3d"},
    "中風險": {"color": "#f18a59"},
    "低風險": {"color": "#0aac23"},
}

# 欄位中文名稱（顯示用）
COL_NAMES = {
    "TransactionID": "交易編號",
    "Date": "推估交易時間",
    "TransactionAmt": "金額 (USD)",
    "ProductCD": "產品類別",
    "card4": "卡片品牌",
    "card6": "卡片種類",
    "P_emaildomain": "Email 網域",
    "addr1": "地區代碼",
    "DeviceType": "裝置類型",
    "DeviceInfo": "裝置資訊",
    "risk_score": "風險分數",
    "level": "風險等級",
}


# ---------------------------------------------------------
# 1. 讀取資料（@st.cache_data 讓資料只讀一次，網站才會快）
# ---------------------------------------------------------
@st.cache_data
def load_metrics():
    with open(DATA_DIR / "metrics.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_data(fraud_rate: float):
    df = pd.read_parquet(DATA_DIR / "web_data.parquet")

    # 秒數 → 推估日期
    df["Date"] = START_DATE + pd.to_timedelta(df["TransactionDT"], unit="s")

    # 缺值補上「未知」，表格與圖表比較好讀
    for col in ["card4", "card6", "P_emaildomain", "DeviceType", "DeviceInfo"]:
        df[col] = df[col].fillna("未知")

    # 風險分數是「排名」不是機率 → 用百分位切等級
    #   高風險：分數最高的那一群，比例 = 訓練資料的詐欺率（約 3.5%）
    #   中風險：接下來到前 10%
    high_cut = df["risk_score"].quantile(1 - fraud_rate)
    mid_cut = df["risk_score"].quantile(0.90)
    df["level"] = np.select(
        [df["risk_score"] >= high_cut, df["risk_score"] >= mid_cut],
        ["高風險", "中風險"],
        default="低風險",
    )
    # 百分位：這筆交易比多少 % 的交易更可疑
    df["percentile"] = df["risk_score"].rank(pct=True) * 100
    return df, high_cut, mid_cut


metrics = load_metrics()

# ---------------------------------------------------------
# 訓練過程紀錄（數字抄自 Kaggle 筆記本的訓練輸出）
# ---------------------------------------------------------
FOLD_AUC = pd.DataFrame({
    "折": [f"第 {i} 折" for i in range(1, 7)],
    "XGBoost":  [0.92605, 0.96232, 0.96186, 0.95355, 0.96663, 0.96925],
    "CatBoost": [0.92627, 0.94959, 0.94893, 0.93052, 0.95695, 0.95487],
    "LightGBM": [0.92836, 0.96346, 0.96357, 0.95252, 0.97064, 0.97024],
})
# CatBoost 每 500 次迭代的驗證 AUC（第 4、5 折提早停止，所以點比較少）
CAT_CURVE = {
    "第 1 折": [0.90172, 0.91358, 0.91878, 0.92149, 0.92383, 0.92513, 0.92622],
    "第 2 折": [0.91979, 0.93314, 0.93976, 0.94397, 0.94602, 0.94833, 0.94958],
    "第 3 折": [0.92188, 0.93260, 0.93892, 0.94290, 0.94548, 0.94726, 0.94891],
    "第 4 折": [0.91292, 0.92427, 0.92858],
    "第 5 折": [0.93113, 0.94274, 0.94942, 0.95279, 0.95492, 0.95670],
    "第 6 折": [0.92111, 0.93705, 0.94357, 0.94776, 0.95126, 0.95329, 0.95487],
}
CAT_ITERS = [500, 1000, 1500, 2000, 2500, 3000, 3500]
CAT_MAX_ITER = 3500
BEST_ITER = pd.DataFrame({
    "折": [f"第 {i} 折" for i in range(1, 7)],
    "XGBoost 最佳迭代": [488, 615, 799, 518, 603, 775],
    "CatBoost 最佳迭代": [3478, 3494, 3496, 1800, 3104, 3496],
})
BLEND_WEIGHTS = {"XGBoost": 0.45, "CatBoost": 0.30, "LightGBM": 0.25}
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
df, HIGH_CUT, MID_CUT = load_data(metrics["fraud_rate"])


# ---------------------------------------------------------
# 小工具函式
# ---------------------------------------------------------
def level_badge(level: str) -> str:
    """回傳帶顏色、圖示、文字的風險等級標籤（HTML）"""
    s = LEVEL_STYLE[level]
    return (
        f"<span style='background:{s['color']};color:white;padding:4px 12px;"
        f"border-radius:999px;font-weight:600'>{level}</span>"
    )


def style_fig(fig, height=340):
    """統一所有圖表的外觀：白底、淡格線、精簡邊界"""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        font=dict(size=13),
        hoverlabel=dict(bgcolor="white", font_size=13),
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#eeeeee")
    return fig


def high_rate_by(col: str, min_count: int = 1000, top: int | None = None):
    """計算某個欄位每個類別的「高風險比例」"""
    g = (
        df.groupby(col)
        .agg(交易數=("TransactionID", "size"), 高風險數=("level", lambda s: (s == "高風險").sum()))
        .query("交易數 >= @min_count")
        .reset_index()
    )
    g["高風險比例"] = g["高風險數"] / g["交易數"]
    g = g.sort_values("高風險比例", ascending=False)
    return g.head(top) if top else g


def show_table(data: pd.DataFrame):
    """把欄位換成中文名稱後顯示表格"""
    cols = ["TransactionID", "Date", "TransactionAmt", "ProductCD", "card4", "card6",
            "P_emaildomain", "DeviceType", "risk_score", "level"]
    st.dataframe(
        data[cols].rename(columns=COL_NAMES),
        hide_index=True,
        width="stretch",
        column_config={
            "推估交易時間": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
            "金額 (USD)": st.column_config.NumberColumn(format="$%.2f"),
            "風險分數": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
        },
    )


# =========================================================
# 共用：顧客回報的存放區
# ---------------------------------------------------------
# @st.cache_resource 讓這個清單「所有人共用」：
#   顧客在前台送出 → 員工在後台就看得到。
# 注意：資料存在網站記憶體裡，網站休眠或重新部署後會清空（Demo 用途足夠）。
# =========================================================
REPORT_STATUS = ["待覆核", "覆核中", "已確認詐欺", "已確認正常"]
KIND_NOT_ME = "非本人交易申報"
KIND_IS_ME = "本人交易確認"
DISPUTE_TYPES = ["金額有誤", "重複扣款", "未收到商品或服務", "其他"]


@st.cache_resource
def get_report_store():
    return []          # 每一筆回報是一個 dict


def add_report(customer: str, txn_id: int, kind: str, detail: str, contact: str,
               status: str = "待覆核", handler: str = ""):
    """新增一筆顧客回報（前台會呼叫這個函式）"""
    store = get_report_store()
    match = df.loc[df["TransactionID"] == txn_id]
    store.append({
        "回報編號": f"R{len(store) + 1:04d}",
        "回報時間": datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M"),
        "顧客": customer,
        "交易編號": int(txn_id),
        "金額 (USD)": float(match["TransactionAmt"].iloc[0]) if not match.empty else None,
        "模型風險等級": match["level"].iloc[0] if not match.empty else "查無交易",
        "回報類型": kind,
        "顧客說明": detail,
        "聯絡方式": contact,
        "處理狀態": status,
        "處理人員": handler,
        "覆核備註": "",
    })


def pending_count() -> int:
    return sum(r["處理狀態"] in ("待覆核", "覆核中") for r in get_report_store())


# =========================================================
# 共用：後台帳號密碼
# ---------------------------------------------------------
# 正式做法：在 Streamlit Cloud 的 App settings → Secrets 設定帳密，
#           這樣密碼不會出現在 GitHub 上公開的程式碼裡。
# 若沒有設定，使用下面的示範帳密（admin / ncu2026）。
# =========================================================
def get_credentials():
    try:
        return st.secrets["auth"]["username"], st.secrets["auth"]["password"]
    except Exception:
        return "admin", "ncu2026"


# ---------------------------------------------------------
def render_backend():
    # 2. 後台（員工工作台）
    # ---------------------------------------------------------
    top_l, top_r = st.columns([5, 1])
    with top_l:
        st.title("交易預警與覆核工作台")
        st.caption(
            f"{BANK_NAME} 風控部門內部系統｜以機器學習模型分析 {len(df):,} 筆線上交易。"
            "資料來源：Kaggle IEEE-CIS Fraud Detection。"
        )
    with top_r:
        st.write("")
        st.caption(f"已登入：{st.session_state.user}｜待處理回報：{pending_count()} 筆")
        if st.button("登出", width="stretch"):
            st.session_state.page = "front"
            st.session_state.user = None
            st.rerun()

    tab_overview, tab_search, tab_list, tab_model, tab_reports = st.tabs(
        ["風險總覽", "交易查詢", "高風險清單", "模型說明", "顧客回報"]
    )


    # =========================================================
    # 分頁一：風險總覽
    # =========================================================
    with tab_overview:
        n_high = int((df["level"] == "高風險").sum())
        amt_high = df.loc[df["level"] == "高風險", "TransactionAmt"].sum()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("分析交易筆數", f"{len(df):,}")
        c2.metric(f"高風險交易（占 {n_high / len(df):.1%}）", f"{n_high:,}")
        c3.metric("高風險交易總金額", f"${amt_high:,.0f}")
        c4.metric("模型 AUC", f"{metrics['Blend']:.4f}", help="AUC 越接近 1，模型越能把詐欺交易排在前面")

        st.divider()

        # --- 每週高風險比例趨勢 ---
        st.subheader("每週高風險交易比例")
        weekly = (
            df.set_index("Date")
            .resample("W")["level"]
            .agg(lambda s: (s == "高風險").mean())
            .reset_index(name="高風險比例")
        )
        fig = px.line(weekly, x="Date", y="高風險比例", markers=True)
        fig.update_traces(line=dict(color=BLUE, width=2), marker=dict(size=8),
                          hovertemplate="%{x|%Y-%m-%d} 當週<br>高風險比例：%{y:.2%}<extra></extra>")
        fig.update_yaxes(tickformat=".1%", rangemode="tozero", title=None)
        fig.update_xaxes(title=None)
        st.plotly_chart(style_fig(fig), width="stretch")

        # --- 依類別比較 ---
        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("各產品類別的高風險比例")
            g = high_rate_by("ProductCD", min_count=1)
            fig = px.bar(g, x="ProductCD", y="高風險比例", custom_data=["交易數", "高風險數"])
            fig.update_traces(marker_color=BLUE, marker_cornerradius=4,
                              hovertemplate="產品 %{x}<br>高風險比例：%{y:.2%}<br>"
                                            "高風險 %{customdata[1]:,} / 共 %{customdata[0]:,} 筆<extra></extra>")
            fig.update_yaxes(tickformat=".0%", title=None)
            fig.update_xaxes(title=None)
            st.plotly_chart(style_fig(fig), width="stretch")

        with col_b:
            st.subheader("Email 網域高風險比例（前 10 名）")
            g = high_rate_by("P_emaildomain", min_count=1000, top=10).iloc[::-1]
            fig = px.bar(g, x="高風險比例", y="P_emaildomain", orientation="h",
                         custom_data=["交易數", "高風險數"])
            fig.update_traces(marker_color=BLUE, marker_cornerradius=4,
                              hovertemplate="%{y}<br>高風險比例：%{x:.2%}<br>"
                                            "高風險 %{customdata[1]:,} / 共 %{customdata[0]:,} 筆<extra></extra>")
            fig.update_xaxes(tickformat=".0%", title=None)
            fig.update_yaxes(title=None)
            st.plotly_chart(style_fig(fig), width="stretch")
            st.caption("只列出交易數 ≥ 1,000 筆的網域，避免樣本太少造成誤判。")

        with st.expander("風險等級怎麼定義？"):
            st.markdown(
                f"""
    - 模型給每筆交易一個 **風險分數（0～1）**。它是**排名百分位**，不是「詐欺機率」。
    - 訓練資料中約有 **{metrics['fraud_rate']:.1%}** 的交易是詐欺，因此我們把分數最高的
      **{metrics['fraud_rate']:.1%}** 定為 **高風險**（分數 ≥ {HIGH_CUT:.3f}）。
    - 接下來到前 10% 為 **中風險**（分數 ≥ {MID_CUT:.3f}），其餘為 **低風險**。
    """
            )


    # =========================================================
    # 分頁二：交易查詢
    # =========================================================
    with tab_search:
        st.subheader("查詢單筆交易的風險")

        # session_state 用來「記住」目前查詢的是哪一筆
        if "query_id" not in st.session_state:
            st.session_state.query_id = int(df["TransactionID"].iloc[0])

        b1, b2, b3 = st.columns([2, 1, 1])
        with b2:
            st.write("")
            if st.button("隨機抽一筆", width="stretch"):
                st.session_state.query_id = int(df["TransactionID"].sample(1).iloc[0])
        with b3:
            st.write("")
            if st.button("抽一筆高風險", width="stretch"):
                st.session_state.query_id = int(
                    df.loc[df["level"] == "高風險", "TransactionID"].sample(1).iloc[0]
                )
        with b1:
            tid = st.number_input(
                "輸入交易編號（TransactionID）",
                min_value=int(df["TransactionID"].min()),
                max_value=int(df["TransactionID"].max()),
                step=1,
                key="query_id",
            )

        row = df.loc[df["TransactionID"] == tid]
        if row.empty:
            st.warning("找不到這筆交易，請確認編號是否正確。")
        else:
            r = row.iloc[0]
            st.divider()
            left, right = st.columns([1, 1.3])

            with left:
                st.markdown(f"#### 交易 #{int(r['TransactionID'])}")
                st.markdown(level_badge(r["level"]), unsafe_allow_html=True)
                st.write("")
                st.metric("風險分數", f"{r['risk_score']:.3f}")
                st.markdown(f"這筆交易比 **{r['percentile']:.1f}%** 的交易更可疑。")

                # 風險量表：在 0～1 的刻度上標出這筆交易的位置
                gauge = go.Figure(go.Indicator(
                    mode="gauge",
                    value=float(r["risk_score"]),
                    gauge=dict(
                        shape="bullet",
                        axis=dict(range=[0, 1]),
                        bar=dict(color="#191919", thickness=0.35),
                        steps=[
                            dict(range=[0, MID_CUT], color="#d8f3dc"),
                            dict(range=[MID_CUT, HIGH_CUT], color="#fde2d4"),
                            dict(range=[HIGH_CUT, 1], color="#f8d0d0"),
                        ],
                    ),
                ))
                gauge.update_layout(height=90, margin=dict(l=10, r=20, t=10, b=25))
                st.plotly_chart(gauge, width="stretch")
                st.caption("綠：低風險　橘：中風險　紅：高風險")

            with right:
                st.markdown("#### 交易資訊")
                info = {
                    "推估交易時間": r["Date"].strftime("%Y-%m-%d %H:%M"),
                    "金額 (USD)": f"${r['TransactionAmt']:,.2f}",
                    "產品類別": r["ProductCD"],
                    "卡片": f"{r['card4']} / {r['card6']}",
                    "Email 網域": r["P_emaildomain"],
                    "地區代碼": "未知" if pd.isna(r["addr1"]) else str(int(r["addr1"])),
                    "裝置": r["DeviceType"] if r["DeviceInfo"] == "未知" else f"{r['DeviceType']}（{r['DeviceInfo']}）",
                }
                st.table(pd.DataFrame(info.items(), columns=["項目", "內容"]).set_index("項目"))

                # 與同類交易比較，幫助理解
                same_prod = df[df["ProductCD"] == r["ProductCD"]]
                median_amt = same_prod["TransactionAmt"].median()
                dom_rate = (df.loc[df["P_emaildomain"] == r["P_emaildomain"], "level"] == "高風險").mean()
                st.markdown("#### 與同類交易比較")
                st.markdown(
                    f"- 產品 **{r['ProductCD']}** 的交易金額中位數為 **${median_amt:,.2f}**，"
                    f"這筆是它的 **{r['TransactionAmt'] / median_amt:.1f} 倍**。\n"
                    f"- 使用 **{r['P_emaildomain']}** 的交易中，有 **{dom_rate:.1%}** 被列為高風險"
                    f"（全體平均 {(df['level'] == '高風險').mean():.1%}）。"
                )


    # =========================================================
    # 分頁三：高風險清單（可篩選、可下載）
    # =========================================================
    with tab_list:
        st.subheader("篩選交易")

        f1, f2, f3 = st.columns(3)
        levels = f1.multiselect("風險等級", ["高風險", "中風險", "低風險"], default=["高風險"])
        prods = f2.multiselect("產品類別", sorted(df["ProductCD"].unique()))
        cards = f3.multiselect("卡片品牌", sorted(df["card4"].unique()))
        amt_max = float(np.ceil(df["TransactionAmt"].max()))
        amt_range = st.slider("金額範圍 (USD)", 0.0, amt_max, (0.0, amt_max), step=1.0)

        view = df[df["level"].isin(levels) if levels else slice(None)]
        if prods:
            view = view[view["ProductCD"].isin(prods)]
        if cards:
            view = view[view["card4"].isin(cards)]
        view = view[view["TransactionAmt"].between(*amt_range)]
        view = view.sort_values("risk_score", ascending=False)

        st.markdown(f"符合條件：**{len(view):,}** 筆，以下依風險分數由高到低列出前 500 筆。")
        show_table(view.head(500))

        st.download_button(
            "下載篩選結果（CSV）",
            view.drop(columns=["percentile"]).to_csv(index=False).encode("utf-8-sig"),
            file_name="fraud_risk_list.csv",
            mime="text/csv",
        )


    # =========================================================
    # 分頁四：模型說明
    # =========================================================
    with tab_model:
        st.subheader("模型表現")

        m = pd.DataFrame({
            "模型": ["XGBoost", "CatBoost", "LightGBM", "三模型融合"],
            "AUC": [metrics["XGBoost"], metrics["CatBoost"], metrics["LightGBM"], metrics["Blend"]],
        })
        # 用「點」而不是長條：AUC 差距很小，點圖不會誇大差異
        fig = px.scatter(m, x="AUC", y="模型", text="AUC")
        fig.update_traces(marker=dict(color=BLUE, size=14), texttemplate="%{x:.4f}",
                          textposition="middle right", hovertemplate="%{y}：AUC %{x:.4f}<extra></extra>")
        fig.update_xaxes(range=[0.93, 0.965], title=None, showgrid=True, gridcolor="#eeeeee")
        fig.update_yaxes(title=None, categoryorder="array", categoryarray=m["模型"][::-1])
        st.plotly_chart(style_fig(fig, height=260), width="stretch")
        st.caption("AUC 為 6 折交叉驗證（Out-of-Fold）結果；四個模型差距很小，LightGBM 單獨表現最好。")

        c1, c2, c3 = st.columns(3)
        c1.metric("訓練交易數", f"{metrics['n_train']:,}")
        c2.metric("詐欺比例", f"{metrics['fraud_rate']:.2%}")
        c3.metric("使用特徵數", f"{metrics['n_features']}")

        st.divider()
        render_training_analysis()

        st.divider()
        st.subheader("方法說明")
        st.markdown(
            """
    **1. 資料**
    Kaggle IEEE-CIS Fraud Detection 競賽資料，包含交易資訊（金額、產品、卡片、地址、Email）
    與身分資訊（裝置、瀏覽器等），以 `TransactionID` 合併。

    **2. 特徵工程**
    - **持卡人識別（UID）**：資料沒有直接標示「是誰刷的卡」，我們以卡號特徵、地址與首次交易日推估出同一位持卡人，
      再計算他的交易習慣（平均金額、標準差、交易間隔）。詐欺者常在短時間內密集刷卡測試，這些特徵能抓出異常。
    - **D 欄位時間校正**：部分時間欄位會隨日期線性增加，先扣除日期，讓它們代表「真正的時間差」。
    - **頻率編碼**：計算每個卡號、地址、Email 網域出現的頻率。

    **3. 驗證方式**
    以「月份」分組進行 6 折交叉驗證（GroupKFold），確保驗證時不會用到同月份的資料，更接近真實情境。

    **4. 模型與融合**
    訓練 XGBoost、CatBoost、LightGBM 三種梯度提升樹模型，再以 **Rank 排序融合**（權重 0.45 / 0.30 / 0.25）。

    **5. 評估指標：AUC**
    AUC 衡量模型「把詐欺交易排在正常交易前面」的能力：0.5 等於亂猜，1 代表完美。
    """
        )

        st.info(
            "**限制與說明**：風險分數是排名百分位，不是詐欺機率。"
            "測試資料沒有公開答案，因此網站上的風險等級是模型預測，並非真實結果。"
            "交易時間由秒數推估，起點為 2017-11-30。"
        )

    with tab_reports:
        render_reports_tab()


# ---------------------------------------------------------
# 模型說明分頁：訓練過程分析
# ---------------------------------------------------------
def finding_card(col, label, value, text):
    with col, st.container(border=True, height="stretch"):
        st.caption(label)
        st.markdown(f"### {value}")
        st.write(text)


def render_training_analysis():
    st.subheader("訓練過程分析")

    # ---- 四個重點發現（數字由上面的紀錄即時計算）----
    gap_blend = metrics["Blend"] - metrics["LightGBM"]
    gap_model = metrics["LightGBM"] - metrics["CatBoost"]
    fold_mean = FOLD_AUC[["XGBoost", "CatBoost", "LightGBM"]].mean(axis=1)
    hard, easy = fold_mean.idxmin(), fold_mean.idxmax()
    near_cap = int((BEST_ITER["CatBoost 最佳迭代"] >= CAT_MAX_ITER - 150).sum())
    xgb_lo, xgb_hi = BEST_ITER["XGBoost 最佳迭代"].min(), BEST_ITER["XGBoost 最佳迭代"].max()

    c1, c2, c3, c4 = st.columns(4)
    finding_card(c1, "融合 vs. 最佳單一模型", f"{gap_blend:+.4f}",
                 f"Rank 融合（{metrics['Blend']:.4f}）比 LightGBM 單獨使用還低 {abs(gap_blend):.4f}。"
                 f"表現最好的 LightGBM 只占 {BLEND_WEIGHTS['LightGBM']:.0%} 權重，"
                 f"最弱的 CatBoost 卻占 {BLEND_WEIGHTS['CatBoost']:.0%}。")
    finding_card(c2, "最佳單一模型", f"LightGBM {metrics['LightGBM']:.4f}",
                 f"三個模型中 LightGBM 最好，CatBoost 最弱（{metrics['CatBoost']:.4f}），"
                 f"兩者相差 {gap_model:.4f}。")
    finding_card(c3, "各折之間的落差", f"{fold_mean.max() - fold_mean.min():.3f}",
                 f"{FOLD_AUC['折'][hard]}最難，三模型平均 AUC {fold_mean[hard]:.4f}；"
                 f"{FOLD_AUC['折'][easy]}最好，平均 {fold_mean[easy]:.4f}。")
    finding_card(c4, "CatBoost 還沒訓練完", f"{near_cap} / 6 折",
                 f"有 {near_cap} 折的最佳迭代落在 {CAT_MAX_ITER:,} 次上限的最後 150 次內，"
                 f"分數仍在上升；相較之下 XGBoost 在第 {xgb_lo}–{xgb_hi} 次就收斂。")

    st.write("")
    left, right = st.columns(2)

    # ---- 圖一：各折驗證 AUC ----
    with left, st.container(border=True):
        st.markdown("#### 各折驗證 AUC")
        st.caption("每一折以不同月份的資料做驗證。三個模型在各折的高低趨勢一致，代表難易度主要來自資料本身。")
        long = FOLD_AUC.melt(id_vars="折", var_name="模型", value_name="AUC")
        fig = px.line(long, x="折", y="AUC", color="模型", markers=True,
                      color_discrete_sequence=SERIES_COLORS[:3])
        fig.update_traces(line=dict(width=2), marker=dict(size=8),
                          hovertemplate="%{y:.4f}<extra>%{fullData.name}</extra>")
        fig = style_fig(fig, height=340)
        fig.update_layout(showlegend=True, hovermode="x unified",
                          legend=dict(orientation="h", y=1.1, x=0, title=None))
        fig.update_yaxes(title="AUC", tickformat=".3f")
        fig.update_xaxes(title=None)
        st.plotly_chart(fig, width="stretch")
        with st.expander("查看數據表"):
            st.dataframe(FOLD_AUC.assign(三模型平均=fold_mean.round(4)), hide_index=True, width="stretch")

    # ---- 圖二：CatBoost 學習曲線 ----
    with right, st.container(border=True):
        st.markdown("#### CatBoost 學習曲線")
        st.caption(f"各折驗證 AUC 隨迭代次數的變化。虛線是 {CAT_MAX_ITER:,} 次上限：多數折碰到上限時曲線仍在上升。")
        curve = pd.DataFrame([
            {"折": k, "迭代次數": CAT_ITERS[i], "AUC": v}
            for k, vals in CAT_CURVE.items() for i, v in enumerate(vals)
        ])
        fig = px.line(curve, x="迭代次數", y="AUC", color="折", markers=True,
                      color_discrete_sequence=SERIES_COLORS)
        fig.update_traces(line=dict(width=2), marker=dict(size=8),
                          hovertemplate="%{y:.4f}<extra>%{fullData.name}</extra>")
        fig.add_vline(x=CAT_MAX_ITER, line_dash="dash", line_color="#999999")
        fig = style_fig(fig, height=340)
        fig.update_layout(showlegend=True, hovermode="x unified",
                          legend=dict(orientation="h", y=1.1, x=0, title=None))
        fig.update_yaxes(title="驗證 AUC", tickformat=".2f")
        fig.update_xaxes(title="迭代次數", tickformat=",")
        st.plotly_chart(fig, width="stretch")
        with st.expander("查看各模型最佳迭代次數"):
            st.dataframe(BEST_ITER, hide_index=True, width="stretch")
            st.caption("LightGBM 的最佳迭代次數在訓練時沒有輸出，因此未列出。")

    st.markdown("#### 後續改進方向")
    st.markdown(
        """
1. **調整融合權重**：提高 LightGBM 的比重，或直接改用 LightGBM 單一模型，部署也更簡單。
2. **讓 CatBoost 訓練完整**：提高迭代上限或學習率，它的分數還有上升空間。
3. **檢查最難的那一折**：該月份的詐欺樣態可能與其他月份不同，值得進一步分析。
"""
    )


# ---------------------------------------------------------
# 後台第五個分頁：顧客回報（覆核佇列）
# ---------------------------------------------------------
def render_reports_tab():
    store = get_report_store()
    st.subheader("顧客回報覆核佇列")
    st.caption("顧客在前台送出的回報會即時出現在這裡。資料暫存於網站記憶體，網站重新啟動後會清空。")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("全部回報", len(store))
    c2.metric("待處理", pending_count())
    c3.metric("非本人交易申報", sum(r["回報類型"] == KIND_NOT_ME for r in store))
    c4.metric("已確認詐欺", sum(r["處理狀態"] == "已確認詐欺" for r in store))

    if not store:
        st.info("目前沒有顧客回報。顧客在前台送出回報後，會出現在這裡。")
    else:
        reports = pd.DataFrame(store)
        st.markdown("修改 **處理狀態** 或 **覆核備註** 後，按下方「儲存覆核結果」。")
        edited = st.data_editor(
            reports,
            hide_index=True,
            width="stretch",
            disabled=[c for c in reports.columns if c not in ("處理狀態", "覆核備註")],
            column_config={
                "處理狀態": st.column_config.SelectboxColumn(options=REPORT_STATUS, required=True),
                "金額 (USD)": st.column_config.NumberColumn(format="$%.2f"),
                "顧客說明": st.column_config.TextColumn(width="medium"),
                "覆核備註": st.column_config.TextColumn(width="medium"),
            },
            key="report_editor",
        )
        b1, b2 = st.columns([1, 1])
        if b1.button("儲存覆核結果", type="primary", width="stretch"):
            for rec, (_, row) in zip(store, edited.iterrows()):
                if rec["處理狀態"] != row["處理狀態"] or rec["覆核備註"] != row["覆核備註"]:
                    rec["處理狀態"] = row["處理狀態"]
                    rec["覆核備註"] = row["覆核備註"]
                    rec["處理人員"] = st.session_state.user
            st.success("已儲存！")
            st.rerun()
        b2.download_button(
            "下載回報紀錄（CSV）",
            reports.to_csv(index=False).encode("utf-8-sig"),
            file_name="customer_reports.csv",
            mime="text/csv",
            width="stretch",
        )

    # 前台完成前，先用這個按鈕產生測試資料
    with st.expander("測試用：新增一筆示範回報"):
        if st.button("隨機產生一筆「非本人交易申報」"):
            t = df.loc[df["level"] == "高風險"].sample(1).iloc[0]
            add_report("示範顧客", int(t["TransactionID"]), KIND_NOT_ME,
                       "我沒有在這個時間刷卡，也不認得這筆消費。", "0912-345-678")
            st.rerun()


# =========================================================
# 3. 登入頁
# =========================================================
def render_login():
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        st.write("")
        st.markdown("## 內部人員登入")
        st.caption(f"{BANK_NAME} 風控部門專用，僅限授權員工使用。")
        with st.form("login_form"):
            username = st.text_input("帳號")
            password = st.text_input("密碼", type="password")
            submitted = st.form_submit_button("登入", type="primary", width="stretch")
        if submitted:
            real_user, real_pw = get_credentials()
            if hmac.compare_digest(username, real_user) and hmac.compare_digest(password, real_pw):
                st.session_state.user = username
                st.session_state.page = "back"
                st.rerun()
            else:
                st.error("帳號或密碼錯誤，請再試一次。")
        if st.button("返回顧客首頁"):
            st.session_state.page = "front"
            st.rerun()


# =========================================================
# 4. 前台（顧客端網路銀行）
# =========================================================
# 模擬顧客：帳號 → 預設密碼（可在 Streamlit Secrets 的 [customers] 覆蓋）
DEFAULT_CUSTOMERS = {"SamChuang": "sam2026", "DentonLin": "denton2026", "FredLin": "fred2026"}

# 每位模擬顧客的「消費習慣」：從真實資料中挑出符合條件的交易分配給他
CUSTOMER_PROFILES = {
    "SamChuang": {"card4": "visa", "card6": "debit", "email": "gmail.com", "last4": "4821", "n_high": 2, "seed": 11},
    "DentonLin": {"card4": "mastercard", "card6": "credit", "email": "yahoo.com", "last4": "7390", "n_high": 2, "seed": 22},
    "FredLin":   {"card4": "visa", "card6": "credit", "email": "hotmail.com", "last4": "1156", "n_high": 1, "seed": 33},
}
N_NORMAL_TXNS = 12        # 每位顧客的一般交易筆數
SHIFT_TO_RECENT = True    # True：把交易日期平移到最近 30 天，看起來像「近期交易」
CARD6_ZH = {"debit": "簽帳金融卡", "credit": "信用卡"}


def get_customer_accounts():
    try:
        return dict(st.secrets["customers"])
    except Exception:
        return DEFAULT_CUSTOMERS


@st.cache_data
def build_customer_txns(name: str) -> pd.DataFrame:
    """依顧客的消費習慣，從真實交易中挑出他的交易紀錄（固定亂數種子，每次結果相同）"""
    p = CUSTOMER_PROFILES[name]
    same_card = (df["card4"] == p["card4"]) & (df["card6"] == p["card6"])

    normal_pool = df[same_card & (df["level"] == "低風險") & (df["P_emaildomain"] == p["email"])]
    if len(normal_pool) < N_NORMAL_TXNS:
        normal_pool = df[same_card & (df["level"] == "低風險")]
    high_pool = df[same_card & (df["level"] == "高風險")]
    if len(high_pool) < p["n_high"]:
        high_pool = df[df["level"] == "高風險"]

    normal = normal_pool.sample(N_NORMAL_TXNS, random_state=p["seed"])
    high = high_pool.sample(p["n_high"], random_state=p["seed"])
    txns = pd.concat([normal, high])

    if SHIFT_TO_RECENT:
        rng = np.random.default_rng(p["seed"])
        days_ago = np.concatenate([rng.integers(3, 31, len(normal)),   # 一般交易：3～30 天前
                                   rng.integers(0, 3, len(high))])     # 可疑交易：最近 0～2 天
        today = pd.Timestamp(datetime.now(ZoneInfo("Asia/Taipei")).date())
        time_of_day = (txns["Date"] - txns["Date"].dt.normalize()).values
        txns["交易時間"] = today - pd.to_timedelta(days_ago, unit="D") + time_of_day
    else:
        txns["交易時間"] = txns["Date"]
    return txns.sort_values("交易時間", ascending=False)


def latest_report(customer: str, txn_id: int):
    reports = [r for r in get_report_store() if r["顧客"] == customer and r["交易編號"] == txn_id]
    return reports[-1] if reports else None


def customer_status(rep) -> str:
    """把後台的處理狀態，轉成顧客端顯示的狀態"""
    if rep["回報類型"] == KIND_IS_ME:
        return "已確認為本人交易"
    return {
        "待覆核": "已受理，待覆核",
        "覆核中": "覆核中",
        "已確認詐欺": "覆核完成：確認為非本人交易",
        "已確認正常": "覆核完成：確認為本人交易",
    }[rep["處理狀態"]]


def fmt_txn_time(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M")


# ---------------------------------------------------------
# 4-1. 前台首頁（未登入）
# ---------------------------------------------------------
def render_customer_landing():
    top_l, top_r = st.columns([5, 1])
    with top_l:
        st.title(f"{BANK_NAME} 網路銀行")
        st.caption("個人網路銀行｜交易安全中心")
    with top_r:
        st.write("")
        if st.button("內部人員入口", width="stretch"):
            st.session_state.page = "login"
            st.rerun()

    left, right = st.columns([1, 1.3], gap="large")
    with left, st.container(border=True):
        st.markdown("#### 會員登入")
        with st.form("customer_login"):
            username = st.text_input("使用者代號")
            password = st.text_input("密碼", type="password")
            submitted = st.form_submit_button("登入", type="primary", width="stretch")
        if submitted:
            accounts = get_customer_accounts()
            if username in accounts and username in CUSTOMER_PROFILES and \
                    hmac.compare_digest(password, str(accounts[username])):
                st.session_state.customer = username
                st.rerun()
            else:
                st.error("使用者代號或密碼錯誤，請重新輸入。")

    with right:
        st.markdown("#### 交易安全服務")
        st.markdown(
            """
**交易異常通知**
系統以機器學習模型即時監控每一筆交易，偵測到異常時通知您進行確認。

**非本人交易申報**
如發現非本人授權之交易，可線上提出申報，由風控人員進行覆核。

**交易爭議處理**
對交易金額、重複扣款等有疑義時，可線上提出爭議申請並查詢處理進度。
"""
        )
        st.caption("本網站為課程專題之模擬系統，所有顧客與交易資料均為模擬，不涉及真實個人資料。")


# ---------------------------------------------------------
# 4-2. 顧客專區（登入後）
# ---------------------------------------------------------
def render_customer_portal():
    name = st.session_state.customer
    p = CUSTOMER_PROFILES[name]
    txns = build_customer_txns(name)
    card_label = f"{p['card4'].upper()} {CARD6_ZH.get(p['card6'], '')} **** {p['last4']}"

    top_l, top_r = st.columns([5, 1])
    with top_l:
        st.title(f"{BANK_NAME} 網路銀行")
        st.caption(f"{name} 您好｜{card_label}")
    with top_r:
        st.write("")
        if st.button("登出", width="stretch"):
            st.session_state.customer = None
            st.session_state.reporting = None
            st.rerun()

    # 待確認：模型判定為高風險、且顧客尚未回覆的交易
    flagged = txns[txns["level"] == "高風險"]
    pending = flagged[[latest_report(name, int(t)) is None for t in flagged["TransactionID"]]]
    if len(pending):
        st.warning(f"您有 {len(pending)} 筆交易待確認，請儘速確認是否為本人交易。")
    else:
        st.success("目前沒有待確認的交易。")

    tab_alert, tab_hist, tab_progress, tab_dispute = st.tabs(
        ["待確認交易", "交易明細", "申報與覆核進度", "交易爭議申請"]
    )

    # ---- 待確認交易 ----
    with tab_alert:
        if pending.empty:
            st.info("目前沒有需要您確認的交易。")
        for _, t in pending.iterrows():
            tid = int(t["TransactionID"])
            with st.container(border=True):
                info, act = st.columns([2, 1])
                with info:
                    st.markdown(f"**交易異常通知**｜交易編號 {tid}")
                    st.markdown(
                        f"交易時間：{fmt_txn_time(t['交易時間'])}　　"
                        f"交易金額：**USD {t['TransactionAmt']:,.2f}**  \n"
                        f"交易卡片：{card_label}　　"
                        f"交易裝置：{'未提供' if t['DeviceType'] == '未知' else t['DeviceType']}"
                    )
                    st.caption("系統偵測到此筆交易與您的消費模式不符，請確認是否為本人交易。")
                with act:
                    if st.button("確認為本人交易", key=f"me_{tid}", width="stretch"):
                        add_report(name, tid, KIND_IS_ME, "顧客確認為本人交易。", "",
                                   status="已確認正常", handler="系統（顧客確認）")
                        st.toast("已確認為本人交易，感謝您的配合。")
                        st.rerun()
                    if st.button("申報非本人交易", key=f"notme_{tid}", type="primary", width="stretch"):
                        st.session_state.reporting = tid
                        st.rerun()

                if st.session_state.get("reporting") == tid:
                    with st.form(f"report_form_{tid}"):
                        st.markdown("**非本人交易申報**")
                        detail = st.text_area("情況說明（選填）", placeholder="例：本人未於該時間進行任何網路消費。")
                        contact = st.text_input("聯絡電話（必填）")
                        freeze = st.checkbox("同意暫停此卡片交易，以避免損失擴大")
                        c1, c2 = st.columns(2)
                        send = c1.form_submit_button("送出申報", type="primary", width="stretch")
                        cancel = c2.form_submit_button("取消", width="stretch")
                    if cancel:
                        st.session_state.reporting = None
                        st.rerun()
                    if send:
                        if not contact.strip():
                            st.error("請填寫聯絡電話。")
                        else:
                            note = detail.strip() or "（未填寫）"
                            if freeze:
                                note += "【顧客同意暫停卡片】"
                            add_report(name, tid, KIND_NOT_ME, note, contact.strip())
                            st.session_state.reporting = None
                            st.toast("申報已受理，風控人員將儘速進行覆核。")
                            st.rerun()

    # ---- 交易明細 ----
    with tab_hist:
        def status_of(row):
            rep = latest_report(name, int(row["TransactionID"]))
            if rep:
                return customer_status(rep)
            return "待確認" if row["level"] == "高風險" else "正常"

        hist = pd.DataFrame({
            "交易時間": txns["交易時間"].map(fmt_txn_time),
            "交易編號": txns["TransactionID"].astype(int),
            "金額 (USD)": txns["TransactionAmt"],
            "產品類別": txns["ProductCD"],
            "交易裝置": txns["DeviceType"].replace("未知", "未提供"),
            "狀態": txns.apply(status_of, axis=1),
        })
        st.dataframe(hist, hide_index=True, width="stretch",
                     column_config={"金額 (USD)": st.column_config.NumberColumn(format="$%.2f")})
        if SHIFT_TO_RECENT:
            st.caption("交易時間為模擬顯示日期。")

    # ---- 申報與覆核進度 ----
    with tab_progress:
        mine = [r for r in get_report_store() if r["顧客"] == name]
        if not mine:
            st.info("目前沒有申報或爭議案件。")
        step = {"待覆核": 1, "覆核中": 2, "已確認詐欺": 3, "已確認正常": 3}
        for r in reversed(mine):
            with st.container(border=True):
                a, b = st.columns([2, 1])
                a.markdown(f"**案件編號 {r['回報編號']}**｜{r['回報類型']}")
                a.caption(f"交易編號 {r['交易編號']}｜提交時間 {r['回報時間']}")
                b.markdown(f"**{customer_status(r)}**")
                st.progress(step[r["處理狀態"]] / 3, text="已受理 → 覆核中 → 覆核完成")

    # ---- 交易爭議申請 ----
    with tab_dispute:
        st.markdown("對交易金額、重複扣款等有疑義時，請填寫以下申請，我們將於受理後進行覆核。")
        options = {
            int(t["TransactionID"]): f"{fmt_txn_time(t['交易時間'])}｜USD {t['TransactionAmt']:,.2f}｜交易編號 {int(t['TransactionID'])}"
            for _, t in txns.iterrows()
        }
        with st.form("dispute_form", clear_on_submit=True):
            tid = st.selectbox("爭議交易", list(options), format_func=options.get)
            dtype = st.selectbox("爭議類型", DISPUTE_TYPES)
            detail = st.text_area("爭議說明（必填）")
            contact = st.text_input("聯絡電話（必填）")
            send = st.form_submit_button("提交申請", type="primary")
        if send:
            if not detail.strip() or not contact.strip():
                st.error("請填寫爭議說明與聯絡電話。")
            else:
                add_report(name, int(tid), f"交易爭議：{dtype}", detail.strip(), contact.strip())
                st.success("爭議申請已受理，可至「申報與覆核進度」查詢處理狀態。")


def render_front():
    if st.session_state.get("customer"):
        render_customer_portal()
    else:
        render_customer_landing()


# =========================================================
# 5. 決定要顯示哪一頁（前台／登入頁／後台）
# =========================================================
if "page" not in st.session_state:
    st.session_state.page = "front"
    st.session_state.user = None
    st.session_state.customer = None
    st.session_state.reporting = None

if st.session_state.page == "back" and st.session_state.user:
    render_backend()
elif st.session_state.page == "login":
    render_login()
else:
    render_front()
