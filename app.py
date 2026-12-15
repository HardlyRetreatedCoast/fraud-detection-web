# =========================================================
# Transaction Alert & Review Platform  (Streamlit 網站主程式)
# 前台：顧客網路銀行　後台：風控人員工作台（需登入）
# 資料來源：Kaggle IEEE-CIS Fraud Detection
# 模型：XGBoost + CatBoost + LightGBM 三模型 Rank 融合
# ---------------------------------------------------------
# 本機執行方式：在終端機輸入  streamlit run app.py
# 網站介面全部為英文；程式註解保留中文，方便組員閱讀。
# =========================================================

import base64
import hmac
import html
import json
import re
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
SYSTEM_NAME = "Aegis"                     # 防詐系統名稱
st.set_page_config(page_title="Aegis | Logan Cox", page_icon=":material/shield:", layout="wide")

BANK_NAME = "Logan Cox"                   # 銀行名稱（虛構）
TIMEZONE = ZoneInfo("Asia/Taipei")

DATA_DIR = Path(__file__).parent          # 資料檔和 app.py 放在同一個資料夾
START_DATE = pd.Timestamp("2017-11-30")   # TransactionDT 的推估起點（與模型程式相同）

# 風險等級（系統內部與畫面都用這三個英文值）
HIGH, MEDIUM, LOW = "High", "Medium", "Low"
LEVEL_COLOR = {HIGH: "#dc3c3d", MEDIUM: "#f18a59", LOW: "#0aac23"}
UNKNOWN = "Unknown"                       # 原始資料的缺值
NOT_PROVIDED = "Not provided"             # 顧客沒有提供的欄位

# 圖表配色：以品牌藍為首，已用色盲模擬檢查，相鄰顏色在各種色覺下都分得出來
BLUE = "#2F6DB5"
SERIES_COLORS = ["#2F6DB5", "#D08C2C", "#1F9E89", "#8A6FC7", "#7A8B22", "#D2689A"]

# Product code 的顯示名稱
# 原始資料的 ProductCD 是匿名代碼（W/C/R/H/S），以下名稱是依資料特徵推估的交易性質：
#   W：固定價格點、多以 .95/.99 結尾、無裝置資訊 → 線上零售
#   C：金額多為匯率換算後的三位小數、94% 無美國地區代碼、時區不同 → 跨境交易
#   R/H/S：幾乎全為整數面額（$10/$25/$50/$100…）→ 儲值類，依面額大小區分
PRODUCT_LABEL = {
    "W": "Online retail purchase",
    "C": "International purchase",
    "R": "Prepaid / top-up – high value",
    "H": "Prepaid / top-up – standard",
    "S": "Prepaid / top-up – small",
}
PRODUCT_ORDER = ["W", "C", "R", "H", "S"]


def product_label(code, with_code=False) -> str:
    """把代碼換成名稱；後台加上原始代碼方便對照，例如 International purchase (C)"""
    name = PRODUCT_LABEL.get(code, code)
    return f"{name} ({code})" if with_code and code in PRODUCT_LABEL else name


# =========================================================
# 品牌與版面樣式（Logan Cox）
# ---------------------------------------------------------
# 顏色、字型的主設定在 .streamlit/config.toml；這裡補上 Logo、標題列、卡片等細節樣式。
# =========================================================
NAVY = "#14284B"      # 品牌主色：深海軍藍
NAVY_2 = "#1D3F72"
GOLD = "#C59D45"      # 點綴色：金色
INK = "#1A2433"       # 內文
MUTED = "#5B6676"     # 次要文字
LINE = "#DCE2EA"      # 邊框
SOFT = "#F4F6F9"      # 淺底色

ICONS = {   # 簡單線條圖示（原創，SVG path）
    "bell": "M12 3a6 6 0 0 0-6 6v4l-2 3h16l-2-3V9a6 6 0 0 0-6-6z M10 19a2 2 0 0 0 4 0",
    "shield": "M12 3l7 3v5c0 5-3.5 8.5-7 10-3.5-1.5-7-5-7-10V6l7-3z M9 12l2 2 4-4",
    "scale": "M12 4v16 M6 20h12 M5 7h14 M5 7l-3 6a3 3 0 0 0 6 0z M19 7l-3 6a3 3 0 0 0 6 0z",
    "upload": "M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z M14 3v5h5 M12 17v-6 M9 14l3-3 3 3",
}


def icon_svg(name: str, size: int = 22, color: str = NAVY) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            f'<path d="{ICONS[name]}"/></svg>')


LOGO_PATH = "M24 4.2 L4.2 24 L24 43.8 L39.84 27.96 L24 12.12 L12.12 24 L24 35.88 L31.92 27.96 L27.96 24"


def logo_svg(size: int = 44, color: str = GOLD) -> str:
    """Logan Cox 標誌：旋轉 45° 的方形螺旋（與總行招牌上的標誌一致）"""
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 48 48" xmlns="http://www.w3.org/2000/svg" '
            f'role="img" aria-label="{BANK_NAME} logo"><path d="{LOGO_PATH}" fill="none" stroke="{color}" '
            f'stroke-width="3.2" stroke-linejoin="miter" stroke-linecap="square"/></svg>')


def inject_css():
    st.markdown(f"""
<style>
/* 隱藏 Streamlit 預設的選單與部署按鈕，讓頁面更像正式網站 */
#MainMenu, [data-testid="stAppDeployButton"], footer {{ visibility: hidden; }}
[data-testid="stHeader"], [data-testid="stHeader"] * {{ pointer-events: none !important; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stHeader"] :is(button, a, button *, a *) {{ pointer-events: auto !important; }}   /* 頂端透明區不擋住下方品牌列的按鈕 */
[data-testid="stMainBlockContainer"] {{ padding-top: 1.6rem; max-width: 1200px; }}
[data-testid="stHeading"] :is(h1, h2, h3, h4), [data-testid="stMarkdownContainer"] :is(h1, h2, h3, h4) {{
    color: {NAVY} !important; font-family: 'Source Serif 4', Georgia, serif !important; letter-spacing: -0.01em; }}

/* 指標卡片 */
[data-testid="stMetric"] {{ background: #fff; border: 1px solid {LINE}; border-radius: 12px;
    padding: 14px 18px; box-shadow: 0 1px 3px rgba(20,40,75,.06); }}
[data-testid="stMetricValue"] {{ color: {NAVY}; }}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-weight: 600; }}

/* 分頁標籤 */
.stTabs [data-baseweb="tab"] p {{ font-weight: 600; }}

/* 頂部品牌列 */
/* 滿版：從畫面最上緣開始，左右延伸到整個視窗；內容維持與主內容同寬並上下置中 */
[class*="st-key-brandbar"] {{ background: linear-gradient(120deg, {NAVY} 0%, {NAVY_2} 100%);
    border-radius: 0; width: 100vw !important; max-width: 100vw !important; margin: -1.6rem 0 18px calc(50% - 50vw);
    padding: 0 calc(50vw - 50% + 4px); min-height: 140px; justify-content: center; }}
[data-testid="stMain"] {{ overflow-x: hidden; }}
[class*="st-key-brandbar"] [data-testid="stMarkdownContainer"], [class*="st-key-brandbar"] [data-testid="stMarkdownContainer"] > div {{
    margin: 0 !important; padding: 0 !important; }}
/* 只放樣式設定的元件不佔版面（避免頁面頂端多出空白） */
[data-testid="stElementContainer"]:has(style):not(:has(p, img, div[class^="lc-"])) {{ display: none; }}
[class*="st-key-brandbar"] button {{ background: transparent; border: 1px solid rgba(255,255,255,.55); }}
[class*="st-key-brandbar"] button p {{ color: #fff; font-weight: 600; }}
[class*="st-key-brandbar"] button:hover {{ border-color: {GOLD}; }}
[class*="st-key-brandbar"] button:hover p {{ color: {GOLD}; }}
.lc-brand {{ display: flex; align-items: center; gap: 14px; }}
.lc-name {{ font-family: 'Source Serif 4', Georgia, serif; color: #fff; font-size: 1.6rem; font-weight: 700;
    letter-spacing: .02em; line-height: 1; }}
.lc-context {{ color: #C9D3E3; font-size: .8rem; letter-spacing: .1em; text-transform: uppercase; text-align: center; }}
.st-key-brandbar_landing .lc-name {{ font-size: 2.5rem; }}
.st-key-brandbar_landing .lc-context {{ font-size: 1.05rem; letter-spacing: .16em; color: #DCE4F0; }}
.st-key-brandbar_landing button p {{ font-size: 1rem; }}
.lc-note {{ color: #C9D3E3; font-size: .8rem; text-align: right; margin-bottom: 6px; }}

/* 前台首頁：主視覺區 */
.st-key-hero {{ background: linear-gradient(135deg, {NAVY} 0%, {NAVY_2} 70%, #24508C 100%);
    border-radius: 18px; padding: 44px 40px; margin: 6px 0 26px 0; }}
.lc-hero-kicker {{ color: {GOLD}; font-size: .8rem; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; }}
.lc-hero-title {{ font-family: 'Source Serif 4', Georgia, serif; color: #fff; font-size: 2.6rem; font-weight: 700;
    line-height: 1.15; margin: 10px 0 14px 0; }}
.lc-hero-text {{ color: #D5DDEA; font-size: 1.05rem; line-height: 1.6; max-width: 34rem; }}
.lc-hero-points {{ margin-top: 22px; display: grid; gap: 10px; }}
.lc-hero-points div {{ color: #fff; font-size: .95rem; display: flex; gap: 10px; align-items: center; }}
.lc-dot {{ width: 8px; height: 8px; border-radius: 50%; background: {GOLD}; flex: none; }}
.st-key-logincard {{ background: #fff; border-radius: 14px; padding: 26px 26px 18px 26px;
    box-shadow: 0 14px 40px rgba(5,15,35,.35); }}
.lc-login-title {{ font-family: 'Source Serif 4', Georgia, serif; color: {NAVY}; font-size: 1.35rem; font-weight: 700; }}
.lc-login-sub {{ color: {MUTED}; font-size: .88rem; margin-bottom: 6px; }}

/* 服務卡片、流程、頁尾 */
.lc-section-title {{ font-family: 'Source Serif 4', Georgia, serif; color: {NAVY}; font-size: 1.6rem;
    font-weight: 700; margin: 8px 0 4px 0; }}
.lc-section-sub {{ color: {MUTED}; margin-bottom: 16px; }}
.lc-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }}
.lc-card {{ background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: 20px;
    box-shadow: 0 1px 3px rgba(20,40,75,.05); }}
.lc-icon {{ width: 42px; height: 42px; border-radius: 10px; background: #EAF0F8; display: flex;
    align-items: center; justify-content: center; margin-bottom: 12px; }}
.lc-card-title {{ color: {NAVY}; font-weight: 700; margin-bottom: 6px; }}
.lc-card-text {{ color: {MUTED}; font-size: .92rem; line-height: 1.5; }}
.lc-steps {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-top: 6px; }}
.lc-step {{ background: {SOFT}; border-radius: 14px; padding: 20px; }}
.lc-step-num {{ width: 30px; height: 30px; border-radius: 50%; background: {NAVY}; color: {GOLD};
    font-weight: 700; display: flex; align-items: center; justify-content: center; margin-bottom: 10px; }}
.lc-footer {{ margin-top: 36px; padding: 18px 4px; border-top: 1px solid {LINE}; color: {MUTED};
    font-size: .82rem; display: flex; justify-content: space-between; gap: 16px; flex-wrap: wrap; }}
@media (max-width: 900px) {{ .lc-grid {{ grid-template-columns: repeat(2, 1fr); }}
    .lc-steps {{ grid-template-columns: 1fr; }} .lc-hero-title {{ font-size: 2rem; }} }}

/* 左側選單 */
section[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid {LINE}; }}
section[data-testid="stSidebar"] button {{ justify-content: flex-start; padding: 8px 14px; border-radius: 8px; }}
section[data-testid="stSidebar"] button > div {{ justify-content: flex-start; }}
section[data-testid="stSidebar"] {{ min-width: 330px !important; }}
section[data-testid="stSidebar"] button p {{ text-align: left; white-space: nowrap; }}
section[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] p {{ color: {INK}; font-weight: 500; }}
section[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"]:hover {{ background: {SOFT}; }}
section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {{ background: {NAVY}; border-color: {NAVY}; }}
section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p {{ color: #fff; font-weight: 600; }}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap: 0.25rem; }}
.lc-side-logo {{ display: block; width: 100%; max-width: 230px; height: auto; margin: 0 0 12px 0; }}
.lc-side-sys {{ color: {GOLD}; font-size: .72rem; font-weight: 700; letter-spacing: .22em; text-transform: uppercase; margin-bottom: 14px; }}
.lc-side-user {{ color: {MUTED}; font-size: .85rem; line-height: 1.5; padding: 10px 12px; background: {SOFT};
    border-radius: 8px; margin-bottom: 12px; }}
.lc-side-user b {{ color: {NAVY}; }}
.lc-side-legal {{ color: #98A2B3; font-size: .7rem; margin-top: 10px; }}

/* 案件狀態標籤與往來訊息 */
.lc-badge {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 600;
    white-space: nowrap; margin-left: 4px; }}
.lc-badge-pending {{ background: #FBF3E1; color: #8A6514; }}
.lc-badge-review {{ background: #E6EEF8; color: #1D4E89; }}
.lc-badge-fraud {{ background: #FBE7E7; color: #A32323; }}
.lc-badge-legit {{ background: #E4F4EA; color: #1E6B3A; }}
.lc-msg {{ border-radius: 10px; padding: 10px 14px; margin: 8px 0; font-size: .92rem; line-height: 1.5; }}
.lc-msg-client {{ background: {SOFT}; border-left: 3px solid #B8C2D1; }}
.lc-msg-bank {{ background: #FFFFFF; border: 1px solid {LINE}; border-left: 3px solid {GOLD}; }}
.lc-msg-head {{ color: {MUTED}; font-size: .78rem; margin-bottom: 4px; }}
.lc-new {{ color: #FFFFFF; background: {GOLD}; border-radius: 4px; padding: 0 6px; font-size: .7rem; margin-left: 6px; }}

/* 快速跳頁輸入框與頁面代碼 */
[class*="st-key-goto_"] input {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .8rem;
    padding: 6px 10px; }}
[class*="st-key-goto_"] [data-baseweb="input"] {{ min-height: 34px; height: 34px; }}
section[data-testid="stSidebar"] [class*="st-key-goto_"] {{ margin-bottom: 14px; }}
.lc-page-code {{ color: {GOLD}; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .8rem;
    font-weight: 700; letter-spacing: .12em; margin-bottom: -6px; }}

/* 細項頁面上方的返回列 */
.st-key-topnav {{ border-bottom: 1px solid {LINE}; padding-bottom: 6px; margin: 2.4rem 0 4px 0; }}
.st-key-topnav [data-testid="stBaseButton-tertiary"] p {{ color: {NAVY}; font-weight: 600; }}
.lc-topnav-user {{ color: {MUTED}; font-size: .85rem; }}
.st-key-topnav [data-testid="stMarkdownContainer"], .st-key-topnav [data-testid="stMarkdownContainer"] > div {{ margin: 0 !important; padding: 0 !important; }}
.lc-topnav-user b {{ color: {GOLD}; letter-spacing: .18em; font-size: .72rem; margin-right: 8px; }}

/* 登入卡片上的系統名稱、登入頁頁尾 */
.lc-sys-name {{ font-family: 'Source Serif 4', Georgia, serif; color: {GOLD}; font-size: 2.1rem; font-weight: 700; line-height: 1; letter-spacing: .06em; }}
.lc-sys-sub {{ color: {GOLD}; font-size: .72rem; font-weight: 700; letter-spacing: .2em; text-transform: uppercase; margin: 6px 0 14px 0; }}
.lc-login-legal {{ width: fit-content; margin: 0 auto; color: #E6ECF5; font-size: .72rem; padding: 5px 14px;
    background: rgba(20,40,75,.62); border-radius: 999px; }}

/* 顧客專區：虛擬卡片與帳戶摘要 */
.lc-cardviz {{ background: linear-gradient(135deg, {NAVY} 0%, #2A5A9B 100%); border-radius: 16px; padding: 20px 22px;
    color: #fff; height: 100%; min-height: 170px; display: flex; flex-direction: column; justify-content: space-between;
    box-shadow: 0 8px 22px rgba(20,40,75,.25); }}
.lc-cardviz-top {{ display: flex; justify-content: space-between; align-items: center; }}
.lc-chip {{ width: 38px; height: 28px; border-radius: 6px; background: linear-gradient(135deg, #E9CF8A, {GOLD}); }}
.lc-cardviz-num {{ font-size: 1.2rem; letter-spacing: .18em; }}
.lc-cardviz-bottom {{ display: flex; justify-content: space-between; font-size: .8rem; color: #D5DDEA;
    text-transform: uppercase; letter-spacing: .08em; }}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def background_uri():
    """把背景圖（background.jpg，與 app.py 放在同一資料夾）轉成網頁可直接使用的格式"""
    p = DATA_DIR / "background.jpg"
    return "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode() if p.exists() else None


def page_background_css():
    """登入前的頁面：總行照片當整頁固定背景，捲動時背景不動；登入後的頁面不呼叫這個函式"""
    uri = background_uri()
    page_bg = (f"[data-testid='stApp'] {{ background: url('{uri}') left bottom / cover no-repeat fixed; }}"
               if uri else "")
    hero_bg = "transparent" if uri else f"linear-gradient(135deg, {NAVY} 0%, {NAVY_2} 70%, #24508C 100%)"
    st.markdown(f"""<style>
{page_bg}
[class*="st-key-photohero"] {{ background: {hero_bg}; border-radius: 18px; padding: 28px 8px;
    margin: 6px 0 18px 0; min-height: 74vh; }}
.lc-photo-kicker {{ color: {NAVY_2}; font-size: .8rem; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; }}
.lc-photo-title {{ font-family: 'Source Serif 4', Georgia, serif; color: {NAVY}; font-size: 2.15rem; font-weight: 700;
    line-height: 1.15; margin: 8px 0 18px 0; text-shadow: 0 1px 14px rgba(255,255,255,.55); }}
/* 往下捲時，內容放在半透明白色面板上，背景照片在後面不動 */
.st-key-contentpanel {{ background: rgba(255,255,255,.94); border-radius: 18px; padding: 30px 34px 10px 34px;
    box-shadow: 0 10px 40px rgba(10,25,50,.18); backdrop-filter: blur(6px); margin-bottom: 30px; }}
.st-key-contentpanel .lc-footer {{ margin-top: 26px; }}
</style>""", unsafe_allow_html=True)


def brand_bar(subtitle: str, note: str = "", button: str | None = None, key: str = "main") -> bool:
    """頁面頂部的深藍品牌列；回傳右側按鈕是否被按下"""
    clicked = False
    with st.container(key=f"brandbar_{key}"):
        # 左：Logo＋名稱　中：所在區域（置中）　右：按鈕；左右欄寬度相同，中間文字才會在正中央
        left, mid, right = st.columns([1.3, 2, 1.3], vertical_alignment="center")
        left.markdown(f'<div class="lc-brand"><div class="lc-name">{BANK_NAME}</div></div>', unsafe_allow_html=True)
        mid.markdown(f'<div class="lc-context">{subtitle}</div>', unsafe_allow_html=True)
        with right:
            if note:
                st.markdown(f'<div class="lc-note">{note}</div>', unsafe_allow_html=True)
            if button:
                clicked = st.button(button, key=f"brandbtn_{key}", width="stretch")
    return clicked


def site_footer():
    st.markdown(f'<div class="lc-footer"><div>© 2026 {BANK_NAME}. All rights reserved.</div>'
                f'<div>Simulated banking system for a course project. Not a real financial institution; '
                f'all customer and transaction data is simulated.</div></div>', unsafe_allow_html=True)


# 欄位顯示名稱
COL_NAMES = {
    "TransactionID": "Transaction ID",
    "Date": "Est. Transaction Time",
    "TransactionAmt": "Amount (USD)",
    "ProductCD": "Transaction Type",
    "card4": "Card Brand",
    "card6": "Card Type",
    "P_emaildomain": "Email Domain",
    "addr1": "Region Code",
    "DeviceType": "Device Type",
    "DeviceInfo": "Device Info",
    "risk_score": "Risk Score",
    "level": "Risk Level",
    "merchant": "Merchant",
}


# ---------------------------------------------------------
# 1. 讀取資料（@st.cache_data 讓資料只讀一次，網站才會快）
# ---------------------------------------------------------
# ---------------------------------------------------------
# 合作商家（收單商家，皆為虛構）
# ---------------------------------------------------------
# Kaggle 資料沒有「商家」欄位，因此把真實交易依「交易類型」與「客單價區間」分配給 10 家虛構商家：
#   例如線上零售（W）依金額由低到高分給書店、服飾、生鮮、家居、3C，各商家的風險樣貌因此自然不同。
# 格式：（登入代號, 商家名稱, 產業, 交易類型代碼, 該類型內的金額百分位區間）
MERCHANTS = [
    ("brightleaf", "Brightleaf Books", "Books & media", "W", (0.00, 0.15)),
    ("velora", "Velora Fashion", "Apparel", "W", (0.15, 0.40)),
    ("greenline", "Greenline Market", "Online grocery & household", "W", (0.40, 0.65)),
    ("harborpine", "Harbor & Pine Home", "Home furnishings", "W", (0.65, 0.85)),
    ("cobalt", "Cobalt Electronics", "Consumer electronics", "W", (0.85, 1.00)),
    ("atlas", "Atlas Global Marketplace", "Cross-border marketplace", "C", (0.00, 0.60)),
    ("meridian", "Meridian Travel", "International travel booking", "C", (0.60, 1.00)),
    ("summit", "Summit Prepaid", "Prepaid gift cards", "R", (0.00, 1.00)),
    ("pulse", "Pulse Mobile", "Mobile top-up", "H", (0.00, 1.00)),
    ("quickplay", "QuickPlay Games", "Game credits", "S", (0.00, 1.00)),
]
MERCHANT_BY_ID = {m[0]: {"id": m[0], "name": m[1], "category": m[2], "code": m[3]} for m in MERCHANTS}
MERCHANT_BY_NAME = {m[1]: MERCHANT_BY_ID[m[0]] for m in MERCHANTS}
MERCHANT_NAMES = [m[1] for m in MERCHANTS]


@st.cache_data
def load_metrics():
    with open(DATA_DIR / "metrics.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_data(fraud_rate: float):
    df = pd.read_parquet(DATA_DIR / "web_data.parquet")
    df["Date"] = START_DATE + pd.to_timedelta(df["TransactionDT"], unit="s")   # 秒數 → 推估日期（2018 年）
    # 平移時間：整份資料一起往後推「整數天」，讓最後一天的交易落在昨天（台灣時間），避免出現未來的時間。
    # 全站共用這個日期，後台、商家、個人顧客看到的時間都一致；星期幾的分布也不會被打亂。
    yesterday = pd.Timestamp(datetime.now(TIMEZONE).date()) - pd.Timedelta(days=1)
    df["Date"] = df["Date"] + pd.Timedelta(days=(yesterday - df["Date"].max().normalize()).days)
    for col in ["card4", "card6", "P_emaildomain", "DeviceType", "DeviceInfo"]:
        df[col] = df[col].fillna(UNKNOWN)

    # 風險分數是「排名」不是機率 → 用百分位切等級
    #   High：分數最高的那一群，比例 = 訓練資料的詐欺率（約 3.5%）
    #   Medium：接下來到前 10%
    high_cut = df["risk_score"].quantile(1 - fraud_rate)
    mid_cut = df["risk_score"].quantile(0.90)
    df["level"] = np.select([df["risk_score"] >= high_cut, df["risk_score"] >= mid_cut],
                            [HIGH, MEDIUM], default=LOW)
    df["percentile"] = df["risk_score"].rank(pct=True) * 100   # 比多少 % 的交易更可疑

    # 分配商家：在同一交易類型中，依金額百分位落在哪個區間決定屬於哪家商家
    amt_pct = df.groupby("ProductCD")["TransactionAmt"].rank(pct=True, method="first")
    df["merchant"] = "Other"
    for _, name, _, code, (lo, hi) in MERCHANTS:
        df.loc[(df["ProductCD"] == code) & (amt_pct > lo) & (amt_pct <= hi), "merchant"] = name
    return df, high_cut, mid_cut


# ---------------------------------------------------------
# 暫存（快取）版本檢查
# ---------------------------------------------------------
# Streamlit 只在「函式本身的程式碼」改變時才重算暫存。若只改了別處（例如資料讀取方式），
# 有些函式會繼續用舊結果。因此每次更新程式就改一下 APP_VERSION；日期換到新的一天時也會自動清除，
# 讓「時間平移到昨天」每天都會更新。
APP_VERSION = "2026-12-15c"


@st.cache_resource
def _cache_guard():
    return {"key": None}


_guard = _cache_guard()
_cache_key = f"{APP_VERSION}|{datetime.now(TIMEZONE).date()}"
if _guard["key"] != _cache_key:
    st.cache_data.clear()
    _guard["key"] = _cache_key

metrics = load_metrics()
df, HIGH_CUT, MID_CUT = load_data(metrics["fraud_rate"])

# ---------------------------------------------------------
# 訓練過程紀錄（數字抄自 Kaggle 筆記本的訓練輸出）
# ---------------------------------------------------------
FOLD_AUC = pd.DataFrame({
    "Fold": [f"Fold {i}" for i in range(1, 7)],
    "XGBoost":  [0.92605, 0.96232, 0.96186, 0.95355, 0.96663, 0.96925],
    "CatBoost": [0.92627, 0.94959, 0.94893, 0.93052, 0.95695, 0.95487],
    "LightGBM": [0.92836, 0.96346, 0.96357, 0.95252, 0.97064, 0.97024],
})
# CatBoost 每 500 次迭代的驗證 AUC（第 4、5 折提早停止，所以點比較少）
CAT_CURVE = {
    "Fold 1": [0.90172, 0.91358, 0.91878, 0.92149, 0.92383, 0.92513, 0.92622],
    "Fold 2": [0.91979, 0.93314, 0.93976, 0.94397, 0.94602, 0.94833, 0.94958],
    "Fold 3": [0.92188, 0.93260, 0.93892, 0.94290, 0.94548, 0.94726, 0.94891],
    "Fold 4": [0.91292, 0.92427, 0.92858],
    "Fold 5": [0.93113, 0.94274, 0.94942, 0.95279, 0.95492, 0.95670],
    "Fold 6": [0.92111, 0.93705, 0.94357, 0.94776, 0.95126, 0.95329, 0.95487],
}
CAT_ITERS = [500, 1000, 1500, 2000, 2500, 3000, 3500]
CAT_MAX_ITER = 3500
BEST_ITER = pd.DataFrame({
    "Fold": [f"Fold {i}" for i in range(1, 7)],
    "XGBoost best iteration": [488, 615, 799, 518, 603, 775],
    "CatBoost best iteration": [3478, 3494, 3496, 1800, 3104, 3496],
})
BLEND_WEIGHTS = {"XGBoost": 0.45, "CatBoost": 0.30, "LightGBM": 0.25}


# ---------------------------------------------------------
# 小工具函式
# ---------------------------------------------------------
def level_badge(level: str) -> str:
    """回傳帶顏色與文字的風險等級標籤（HTML）"""
    return (f"<span style='background:{LEVEL_COLOR[level]};color:white;padding:4px 12px;"
            f"border-radius:999px;font-weight:600'>{level} risk</span>")


def style_fig(fig, height=340):
    """統一所有圖表的外觀：白底、淡格線、精簡邊界"""
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=10, b=10),
                      font=dict(size=13, family="Inter, sans-serif", color=INK),
                      hoverlabel=dict(bgcolor="white", font_size=13), showlegend=False, bargap=0.45)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#eeeeee")
    return fig


def high_rate_by(col: str, min_count: int = 1000, top: int | None = None):
    """計算某個欄位每個類別的高風險比例"""
    g = (df.assign(is_high=df["level"] == HIGH)
         .groupby(col).agg(n=("TransactionID", "size"), n_high=("is_high", "sum"))
         .query("n >= @min_count").reset_index())
    g["high_rate"] = g["n_high"] / g["n"]
    g = g.sort_values("high_rate", ascending=False)
    return g.head(top) if top else g


@st.cache_data
def product_profile() -> pd.DataFrame:
    """各交易類型的資料特徵（用來說明名稱是怎麼推估的）"""
    a = df["TransactionAmt"]
    cents = (a * 100).round(6)
    t = df.assign(
        whole=(a.round(2) % 1 == 0),
        gt2=(cents % 1).abs() > 1e-6,                       # 超過兩位小數 → 可能經過匯率換算
        end95=(cents.round() % 100).isin([95, 99]),
        has_dev=df["DeviceType"] != UNKNOWN,
        no_region=df["addr1"].isna(),
        credit=df["card6"] == "credit",
        high=df["level"] == HIGH,
    )
    g = t.groupby("ProductCD").agg(
        share=("TransactionID", "size"), median_amt=("TransactionAmt", "median"),
        whole=("whole", "mean"), gt2=("gt2", "mean"), end95=("end95", "mean"), has_dev=("has_dev", "mean"),
        no_region=("no_region", "mean"), credit=("credit", "mean"), high=("high", "mean"),
    ).reindex([c for c in PRODUCT_ORDER if c in set(df["ProductCD"])])
    g["share"] = g["share"] / len(df)
    g.index = [product_label(c, with_code=True) for c in g.index]
    return g.rename(columns={
        "share": "Share of volume", "median_amt": "Median amount", "whole": "Whole-dollar amounts",
        "gt2": "More than 2 decimals", "end95": "Ends in .95/.99", "has_dev": "Has device info",
        "no_region": "No region code", "credit": "Credit card", "high": "High-risk rate",
    })


def show_table(data: pd.DataFrame):
    cols = ["TransactionID", "Date", "merchant", "TransactionAmt", "ProductCD", "card4", "card6",
            "P_emaildomain", "DeviceType", "risk_score", "level"]
    data = data[cols].assign(ProductCD=data["ProductCD"].map(lambda c: product_label(c, with_code=True)))
    st.dataframe(
        data.rename(columns=COL_NAMES), hide_index=True, width="stretch",
        column_config={
            "Est. Transaction Time": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
            "Amount (USD)": st.column_config.NumberColumn(format="dollar"),
            "Risk Score": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
        },
    )


def money_short(x: float) -> str:
    """大金額用精簡格式，避免指標卡片被截斷：$30.4M、$845.2K"""
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(x) >= div:
            return f"${x / div:,.1f}{unit}"
    return f"${x:,.0f}"


def now_str() -> str:
    return datetime.now(TIMEZONE).strftime("%Y-%m-%d %H:%M")


# =========================================================
# 共用：顧客回報（案件）的存放區
# ---------------------------------------------------------
# @st.cache_resource 讓這個清單「所有人共用」：顧客在前台送出 → 員工在後台就看得到。
# 注意：資料存在網站記憶體裡，網站休眠或重新部署後會清空（Demo 用途足夠）。
# =========================================================
ST_PENDING, ST_REVIEW, ST_FRAUD, ST_LEGIT = "Pending review", "Under review", "Confirmed fraud", "Confirmed legitimate"
REPORT_STATUS = [ST_PENDING, ST_REVIEW, ST_FRAUD, ST_LEGIT]
KIND_NOT_ME = "Unauthorized transaction report"
KIND_IS_ME = "Cardholder confirmation"
KIND_ESCALATE = "Merchant escalation"
DISPUTE_TYPES = ["Incorrect amount", "Duplicate charge", "Goods or services not received", "Other"]


@st.cache_resource
def _report_store():
    return []          # 每一筆回報是一個 dict（存在伺服器記憶體，網站重啟才會清空）


def get_report_store():
    """取得案件清單；網站更新前就建立的舊案件缺少新欄位，在這裡補齊，避免讀取時出錯"""
    store = _report_store()
    for r in store:
        if "Replies" not in r:
            r.setdefault("Internal Note", r.pop("Review Note", "") or "")
            r.setdefault("Last Update", r.get("Submitted", now_str()))
            r["Replies"] = []
            r["Seen"] = 0
    return store


def add_report(customer: str, txn_id, kind: str, detail: str, contact: str,
               status: str = ST_PENDING, handler: str = "", amount=None, level=None, client_type: str = "Personal"):
    """新增一筆顧客回報。txn_id：本行交易編號（整數）；上傳帳單的交易則為文字，此時用 amount / level 提供金額與風險"""
    store = get_report_store()
    match = df.loc[df["TransactionID"] == txn_id] if isinstance(txn_id, (int, np.integer)) else df.iloc[0:0]
    store.append({
        "Case ID": f"R{len(store) + 1:04d}",
        "Submitted": now_str(),
        "Client": customer,
        "Client Type": client_type,
        "Transaction ID": str(txn_id),
        "Amount (USD)": float(match["TransactionAmt"].iloc[0]) if not match.empty else amount,
        "Model Risk Level": match["level"].iloc[0] if not match.empty else (level or "Not found"),
        "Report Type": kind,
        "Client Note": detail,
        "Contact": contact,
        "Status": status,
        "Handled By": handler,
        "Last Update": now_str(),
        "Internal Note": "",
        "Replies": [],      # 銀行給客戶的正式回覆：[{"Time", "Status", "Message", "By"}]
        "Seen": 0,          # 客戶已讀到第幾則回覆（用來顯示「新回覆」）
    })


def add_reply(rec: dict, status: str, message: str, internal: str, by: str):
    """風控人員完成一次覆核：更新狀態、留下給客戶的回覆與內部備註"""
    rec["Status"] = status
    rec["Handled By"] = by
    rec["Last Update"] = now_str()
    if message.strip():
        rec["Replies"].append({"Time": now_str(), "Status": status, "Message": message.strip(), "By": by})
    if rec.get("Client Type") == "Merchant":
        log_event(rec["Client"], f"{BANK_NAME} Risk Team", "Case update", f"Case {rec['Case ID']}", status)
    if internal.strip():
        rec["Internal Note"] = (rec["Internal Note"] + "\n" if rec["Internal Note"] else "") + f"[{now_str()} {by}] {internal.strip()}"


def unread_replies(client: str) -> int:
    return sum(len(r["Replies"]) - r["Seen"] for r in get_report_store() if r["Client"] == client)


# 覆核回覆範本（依客戶類型與決定預先帶入，人員可再修改）
REPLY_TEMPLATES = {
    "Personal": {
        ST_REVIEW: "We have received your report and our fraud team is reviewing this transaction. "
                   "We will update you within 2 business days.",
        ST_FRAUD: "Our review confirms this transaction was not authorized by you. The charge will be reversed to your "
                  "account and your card has been blocked. A replacement card will be issued.",
        ST_LEGIT: "Our review found this transaction consistent with your usual card activity, including the device and "
                  "billing details used. The charge stands. If you still do not recognize it, please contact us with further details.",
    },
    "Merchant": {
        ST_REVIEW: "Escalation received. Our risk team is reviewing this transaction. Please hold fulfillment until we respond.",
        ST_FRAUD: "Confirmed fraudulent. Please decline or cancel this order. The transaction has been added to our fraud records.",
        ST_LEGIT: "Reviewed and cleared as legitimate. You may proceed with fulfillment.",
    },
}
STATUS_TONE = {ST_PENDING: "pending", ST_REVIEW: "review", ST_FRAUD: "fraud", ST_LEGIT: "legit"}


def status_badge(status: str, text: str = None) -> str:
    return f'<span class="lc-badge lc-badge-{STATUS_TONE.get(status, "pending")}">{text or status}</span>'


def render_thread(rec: dict, staff: bool):
    """案件往來紀錄：客戶的說明 → 銀行的每一則回覆（客戶端與後台共用）"""
    blocks = [f'<div class="lc-msg lc-msg-client"><div class="lc-msg-head">{rec["Client"]} · {rec["Submitted"]}</div>'
              f'{html.escape(rec["Client Note"])}</div>']
    for i, r in enumerate(rec["Replies"]):
        new = (not staff) and i >= rec["Seen"]
        blocks.append(
            f'<div class="lc-msg lc-msg-bank"><div class="lc-msg-head">{BANK_NAME} Risk Team · {r["Time"]} '
            f'{status_badge(r["Status"], customer_status({**rec, "Status": r["Status"]}) if not staff else None)}'
            f'{" <b class=lc-new>NEW</b>" if new else ""}</div>{html.escape(r["Message"])}</div>')
    st.markdown("".join(blocks), unsafe_allow_html=True)


def pending_count() -> int:
    return sum(r["Status"] in (ST_PENDING, ST_REVIEW) for r in get_report_store())


# =========================================================
# 共用：後台帳號密碼
# ---------------------------------------------------------
# 正式做法：在 Streamlit Cloud 的 App settings → Secrets 設定帳密，密碼就不會出現在 GitHub 上。
# 若沒有設定，使用示範帳密（admin / ncu2026）。
# =========================================================
def get_credentials():
    try:
        return st.secrets["auth"]["username"], st.secrets["auth"]["password"]
    except Exception:
        return "admin", "ncu2026"


# =========================================================
# 2. 後台（風控人員工作台）
# =========================================================
def render_backend():
    if brand_bar("Risk Management · Internal", note=f"Signed in as {st.session_state.user} · Open cases: {pending_count()}",
                 button="Sign out", key="staff"):
        st.session_state.page = "front"
        st.session_state.user = None
        st.rerun()
    st.markdown("## Transaction Alert & Review Workbench")
    st.caption(f"Machine-learning analysis of {len(df):,} online transactions. "
               "Data source: Kaggle IEEE-CIS Fraud Detection.")

    tab_portfolio, tab_overview, tab_search, tab_list, tab_model, tab_reports = st.tabs(
        ["Merchant Portfolio", "Risk Overview", "Transaction Lookup", "High-Risk List", "Model", "Case Queue"]
    )

    # ---------------- 分頁零：Merchant Portfolio（合作商家總覽）----------------
    with tab_portfolio:
        render_portfolio_tab()

    # ---------------- 分頁一：Risk Overview ----------------
    with tab_overview:
        n_high = int((df["level"] == HIGH).sum())
        amt_high = df.loc[df["level"] == HIGH, "TransactionAmt"].sum()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Transactions analyzed", f"{len(df):,}")
        c2.metric(f"High-risk transactions ({n_high / len(df):.1%})", f"{n_high:,}")
        c3.metric("High-risk amount", f"${amt_high:,.0f}")
        c4.metric("Model AUC", f"{metrics['Blend']:.4f}",
                  help="The closer AUC is to 1, the better the model ranks fraud above legitimate transactions.")
        st.divider()

        st.subheader("Weekly high-risk rate")
        weekly = (df.set_index("Date").resample("W")["level"]
                  .agg(lambda s: (s == HIGH).mean()).reset_index(name="high_rate"))
        fig = px.line(weekly, x="Date", y="high_rate", markers=True)
        fig.update_traces(line=dict(color=BLUE, width=2), marker=dict(size=8),
                          hovertemplate="Week of %{x|%Y-%m-%d}<br>High-risk rate: %{y:.2%}<extra></extra>")
        fig.update_yaxes(tickformat=".1%", rangemode="tozero", title=None)
        fig.update_xaxes(title=None)
        st.plotly_chart(style_fig(fig), width="stretch")

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("High-risk rate by transaction type")
            g = high_rate_by("ProductCD", min_count=1).iloc[::-1]
            g["type"] = g["ProductCD"].map(lambda c: product_label(c, with_code=True))
            fig = px.bar(g, x="high_rate", y="type", orientation="h", custom_data=["n", "n_high"])
            fig.update_traces(marker_color=BLUE, marker_cornerradius=4,
                              hovertemplate="%{y}<br>High-risk rate: %{x:.2%}<br>"
                                            "%{customdata[1]:,} high-risk of %{customdata[0]:,}<extra></extra>")
            fig.update_xaxes(tickformat=".0%", title=None)
            fig.update_yaxes(title=None)
            st.plotly_chart(style_fig(fig), width="stretch")
        with col_b:
            st.subheader("Email domains with the highest high-risk rate (top 10)")
            g = high_rate_by("P_emaildomain", min_count=1000, top=10).iloc[::-1]
            fig = px.bar(g, x="high_rate", y="P_emaildomain", orientation="h", custom_data=["n", "n_high"])
            fig.update_traces(marker_color=BLUE, marker_cornerradius=4,
                              hovertemplate="%{y}<br>High-risk rate: %{x:.2%}<br>"
                                            "%{customdata[1]:,} high-risk of %{customdata[0]:,}<extra></extra>")
            fig.update_xaxes(tickformat=".0%", title=None)
            fig.update_yaxes(title=None)
            st.plotly_chart(style_fig(fig), width="stretch")
            st.caption("Only domains with at least 1,000 transactions are shown, to avoid small-sample noise.")

        with st.expander("How were the transaction types named?"):
            st.markdown("The original data labels transaction types only with anonymized codes (W, C, R, H, S). "
                        "The names on this site are **inferred from data patterns**, not provided by the data source:")
            prof = product_profile()
            pct = [c for c in prof.columns if c != "Median amount"]
            st.dataframe(prof.style.format("{:.1%}", subset=pct).format("${:,.2f}", subset=["Median amount"]),
                         width="stretch")
            st.markdown("""
- **International purchase (C)**: most amounts have more than two decimals (a sign of currency conversion), and almost
  none have a U.S. region code.
- **Online retail purchase (W)**: recurring fixed price points, many ending in .95/.99, and no device information.
- **Prepaid / top-up (R, H, S)**: almost entirely whole-dollar denominations such as $10, $25, $50, $100;
  split by typical amount into high value (R), standard (H), and small (S).
""")

        with st.expander("How are risk levels defined?"):
            st.markdown(f"""
- The model assigns each transaction a **risk score (0–1)**. It is a **rank percentile**, not a fraud probability.
- About **{metrics['fraud_rate']:.1%}** of training transactions are fraudulent, so the top
  **{metrics['fraud_rate']:.1%}** of scores are classified as **High** risk (score ≥ {HIGH_CUT:.3f}).
- The next tier, up to the top 10%, is **Medium** risk (score ≥ {MID_CUT:.3f}); the rest are **Low** risk.
""")

    # ---------------- 分頁二：Transaction Lookup ----------------
    with tab_search:
        st.subheader("Look up a transaction")
        if "query_id" not in st.session_state:      # 記住目前查詢的是哪一筆
            st.session_state.query_id = int(df["TransactionID"].iloc[0])

        b1, b2, b3 = st.columns([2, 1, 1])
        with b2:
            st.write("")
            if st.button("Random transaction", width="stretch"):
                st.session_state.query_id = int(df["TransactionID"].sample(1).iloc[0])
        with b3:
            st.write("")
            if st.button("Random high-risk", width="stretch"):
                st.session_state.query_id = int(df.loc[df["level"] == HIGH, "TransactionID"].sample(1).iloc[0])
        with b1:
            tid = st.number_input("Transaction ID", min_value=int(df["TransactionID"].min()),
                                  max_value=int(df["TransactionID"].max()), step=1, key="query_id")

        row = df.loc[df["TransactionID"] == tid]
        if row.empty:
            st.warning("Transaction not found. Please check the ID.")
        else:
            r = row.iloc[0]
            st.divider()
            left, right = st.columns([1, 1.3])
            with left:
                st.markdown(f"#### Transaction #{int(r['TransactionID'])}")
                st.markdown(level_badge(r["level"]), unsafe_allow_html=True)
                st.write("")
                st.metric("Risk score", f"{r['risk_score']:.3f}")
                st.markdown(f"This transaction is riskier than **{r['percentile']:.1f}%** of all transactions.")
                gauge = go.Figure(go.Indicator(
                    mode="gauge", value=float(r["risk_score"]),
                    gauge=dict(shape="bullet", axis=dict(range=[0, 1]),
                               bar=dict(color="#191919", thickness=0.35),
                               steps=[dict(range=[0, MID_CUT], color="#d8f3dc"),
                                      dict(range=[MID_CUT, HIGH_CUT], color="#fde2d4"),
                                      dict(range=[HIGH_CUT, 1], color="#f8d0d0")]),
                ))
                gauge.update_layout(height=90, margin=dict(l=10, r=20, t=10, b=25))
                st.plotly_chart(gauge, width="stretch")
                st.caption("Green: Low · Orange: Medium · Red: High")
            with right:
                st.markdown("#### Transaction details")
                info = {
                    "Est. transaction time": r["Date"].strftime("%Y-%m-%d %H:%M"),
                    "Amount (USD)": f"${r['TransactionAmt']:,.2f}",
                    "Transaction type": product_label(r["ProductCD"], with_code=True),
                    "Card": f"{r['card4']} / {r['card6']}",
                    "Email domain": r["P_emaildomain"],
                    "Merchant": r["merchant"],
                    "Region code": UNKNOWN if pd.isna(r["addr1"]) else str(int(r["addr1"])),
                    "Device": r["DeviceType"] if r["DeviceInfo"] == UNKNOWN else f"{r['DeviceType']} ({r['DeviceInfo']})",
                }
                st.table(pd.DataFrame(info.items(), columns=["Field", "Value"]).set_index("Field"))

                median_amt = df.loc[df["ProductCD"] == r["ProductCD"], "TransactionAmt"].median()
                dom_rate = (df.loc[df["P_emaildomain"] == r["P_emaildomain"], "level"] == HIGH).mean()
                st.markdown("#### Compared with similar transactions")
                st.markdown(
                    f"- The median amount for **{product_label(r['ProductCD'])}** transactions is **${median_amt:,.2f}**; "
                    f"this transaction is **{r['TransactionAmt'] / median_amt:.1f}×** that amount.\n"
                    f"- **{dom_rate:.1%}** of transactions from **{r['P_emaildomain']}** are high-risk "
                    f"(overall average {(df['level'] == HIGH).mean():.1%})."
                )

    # ---------------- 分頁三：High-Risk List ----------------
    with tab_list:
        st.subheader("Filter transactions")
        f0, f1, f2, f3 = st.columns(4)
        merchants = f0.multiselect("Merchant", MERCHANT_NAMES)
        levels = f1.multiselect("Risk level", [HIGH, MEDIUM, LOW], default=[HIGH])
        prods = f2.multiselect("Transaction type", [c for c in PRODUCT_ORDER if c in set(df["ProductCD"])],
                               format_func=lambda c: product_label(c, with_code=True))
        cards = f3.multiselect("Card brand", sorted(df["card4"].unique()))
        amt_max = float(np.ceil(df["TransactionAmt"].max()))
        amt_range = st.slider("Amount range (USD)", 0.0, amt_max, (0.0, amt_max), step=1.0)

        view = df[df["level"].isin(levels)] if levels else df
        if merchants:
            view = view[view["merchant"].isin(merchants)]
        if prods:
            view = view[view["ProductCD"].isin(prods)]
        if cards:
            view = view[view["card4"].isin(cards)]
        view = view[view["TransactionAmt"].between(*amt_range)].sort_values("risk_score", ascending=False)

        st.markdown(f"**{len(view):,}** matching transactions. Showing the top 500 by risk score.")
        show_table(view.head(500))
        st.download_button("Download results (CSV)", view.drop(columns=["percentile"]).to_csv(index=False).encode("utf-8-sig"),
                           file_name="fraud_risk_list.csv", mime="text/csv")

    # ---------------- 分頁四：Model ----------------
    with tab_model:
        st.subheader("Model performance")
        m = pd.DataFrame({
            "Model": ["XGBoost", "CatBoost", "LightGBM", "Rank blend"],
            "AUC": [metrics["XGBoost"], metrics["CatBoost"], metrics["LightGBM"], metrics["Blend"]],
        })
        # 用「點」而不是長條：AUC 差距很小，點圖不會誇大差異
        fig = px.scatter(m, x="AUC", y="Model", text="AUC")
        fig.update_traces(marker=dict(color=BLUE, size=14), texttemplate="%{x:.4f}",
                          textposition="middle right", hovertemplate="%{y}: AUC %{x:.4f}<extra></extra>")
        fig.update_xaxes(range=[0.93, 0.965], title=None, showgrid=True, gridcolor="#eeeeee")
        fig.update_yaxes(title=None, categoryorder="array", categoryarray=m["Model"][::-1])
        st.plotly_chart(style_fig(fig, height=260), width="stretch")
        st.caption("AUC from 6-fold out-of-fold cross-validation. Differences are small; LightGBM alone performs best.")

        c1, c2, c3 = st.columns(3)
        c1.metric("Training transactions", f"{metrics['n_train']:,}")
        c2.metric("Fraud rate", f"{metrics['fraud_rate']:.2%}")
        c3.metric("Features used", f"{metrics['n_features']}")

        st.divider()
        render_training_analysis()
        st.divider()
        render_knn_check()
        st.divider()

        st.subheader("Methodology")
        st.markdown("""
**1. Data**
Kaggle IEEE-CIS Fraud Detection competition data: transaction information (amount, product, card, address, email)
and identity information (device, browser, etc.), joined on `TransactionID`.

**2. Feature engineering**
- **Cardholder identification (UID)**: The data does not label who made each transaction. We infer the same cardholder
  from card features, address, and first-transaction date, then compute spending habits (mean amount, standard deviation,
  time between transactions). Fraudsters often test cards with rapid bursts of transactions, which these features capture.
- **D-column time correction**: Some time columns increase linearly with the date; subtracting the date turns them into true time gaps.
- **Frequency encoding**: How often each card, address, and email domain appears.

**3. Validation**
6-fold cross-validation grouped by month (GroupKFold), so validation never uses data from the same month as training.

**4. Models and blending**
Three gradient-boosted tree models (XGBoost, CatBoost, LightGBM), combined with a **rank blend** (weights 0.45 / 0.30 / 0.25).

**5. Evaluation metric: AUC**
AUC measures how well the model ranks fraudulent transactions above legitimate ones: 0.5 is random guessing, 1 is perfect.
""")
        st.info("**Limitations**: Risk scores are rank percentiles, not fraud probabilities. The test set has no public labels, "
                "so risk levels shown on this site are model predictions, not confirmed outcomes. "
                "Dates are simulated: the source data only records elapsed seconds, so the whole timeline is shifted "
                "so that the most recent transactions are from yesterday.")

    with tab_reports:
        render_reports_tab()


# =========================================================
# 合作商家分析（後台 Merchant Portfolio 分頁、商家專區共用）
# =========================================================
@st.cache_data
def merchant_summary() -> pd.DataFrame:
    """每家合作商家的交易量、金額與風險"""
    t = df.assign(is_high=df["level"] == HIGH,
                  high_amt=np.where(df["level"] == HIGH, df["TransactionAmt"], 0.0))
    g = t[t["merchant"] != "Other"].groupby("merchant").agg(
        txns=("TransactionID", "size"), volume=("TransactionAmt", "sum"), avg_ticket=("TransactionAmt", "mean"),
        high=("is_high", "sum"), high_amt=("high_amt", "sum"),
    ).reindex(MERCHANT_NAMES)
    g["high_rate"] = g["high"] / g["txns"]
    g.insert(0, "category", [MERCHANT_BY_NAME[n]["category"] for n in g.index])
    return g


@st.cache_data
def weekly_high_rate(merchant: str | None = None) -> pd.DataFrame:
    """每週高風險比例與交易量（merchant=None 表示全體合作商家）"""
    t = df[df["merchant"] != "Other"] if merchant is None else df[df["merchant"] == merchant]
    w = t.set_index("Date").resample("W").agg(
        txns=("TransactionID", "size"), volume=("TransactionAmt", "sum"),
        high_rate=("level", lambda s: (s == HIGH).mean()))
    return w.reset_index()


@st.cache_data
def merchant_risk_mix(name: str) -> pd.DataFrame:
    """某商家 High／Medium／Low 的筆數與金額占比"""
    t = df[df["merchant"] == name]
    g = t.groupby("level").agg(txns=("TransactionID", "size"), amount=("TransactionAmt", "sum")).reindex([HIGH, MEDIUM, LOW]).fillna(0)
    g["txn_share"] = g["txns"] / g["txns"].sum()
    g["amt_share"] = g["amount"] / g["amount"].sum()
    return g.reset_index()


@st.cache_data
def weekly_flagged_amount(name: str) -> pd.DataFrame:
    """某商家每週被標記為高風險的金額與筆數"""
    t = df[df["merchant"] == name].assign(
        high_amt=lambda x: np.where(x["level"] == HIGH, x["TransactionAmt"], 0.0),
        is_high=lambda x: x["level"] == HIGH)
    return t.set_index("Date").resample("W").agg(high_amt=("high_amt", "sum"), n_high=("is_high", "sum")).reset_index()


@st.cache_data
def merchant_segment_rates(name: str, by: str, top: int = 8) -> pd.DataFrame:
    """某商家依客群（Email 網域或卡別）的高風險比例；取交易量最大的幾組，樣本太少的不列"""
    t = df[df["merchant"] == name]
    key = t["P_emaildomain"] if by == "email" else (t["card4"].str.title() + " " + t["card6"])
    g = (t.assign(seg=key, is_high=t["level"] == HIGH).groupby("seg")
         .agg(n=("TransactionID", "size"), n_high=("is_high", "sum")).reset_index())
    g = g[g["n"] >= max(200, int(len(t) * 0.005))].nlargest(top, "n")
    g["high_rate"] = g["n_high"] / g["n"]
    g["label"] = g["seg"].replace({UNKNOWN: "Not provided"}).str.replace("Unknown Unknown", "Not provided")
    return g.sort_values("high_rate")


def _usd(x: float) -> str:
    return f"${x:,.0f}" if x >= 100 else f"${x:,.2f}"


@st.cache_data
def merchant_ticket_rates(name: str, bands: int = 5) -> pd.DataFrame:
    """某商家依交易金額分成五等分（每組筆數相同）的高風險比例"""
    t = df[df["merchant"] == name]
    b = pd.qcut(t["TransactionAmt"].rank(method="first"), bands, labels=False)
    g = (t.assign(band=b, is_high=t["level"] == HIGH).groupby("band")
         .agg(lo=("TransactionAmt", "min"), hi=("TransactionAmt", "max"), n=("TransactionID", "size"), n_high=("is_high", "sum"))
         .reset_index())
    g["high_rate"] = g["n_high"] / g["n"]
    g["label"] = [f"{_usd(a)}–<br>{_usd(z)}" for a, z in zip(g["lo"], g["hi"])]
    g["range"] = [f"{_usd(a)}–{_usd(z)}" for a, z in zip(g["lo"], g["hi"])]
    return g


def render_merchant_analytics(name: str, avg_rate: float):
    """商家 Overview 的風險結構與客群／金額分析"""
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown("#### Risk mix")
        mix = merchant_risk_mix(name)
        tbl = pd.DataFrame({
            "Level": mix["level"], "Txns": mix["txns"].astype(int), "% of txns": mix["txn_share"],
            "Amount": mix["amount"], "% of amount": mix["amt_share"],
        })
        st.dataframe(tbl, hide_index=True, width="stretch", column_config={
            "Txns": st.column_config.NumberColumn(format="localized"),
            "% of txns": st.column_config.NumberColumn(format="percent"),
            "Amount": st.column_config.NumberColumn(format="dollar"),
            "% of amount": st.column_config.NumberColumn(format="percent"),
        })
        hm = mix.set_index("level")
        c1, c2 = st.columns(2)
        c1.metric("Elevated-risk txns", f"{int(hm.loc[HIGH, 'txns'] + hm.loc[MEDIUM, 'txns']):,}")
        c2.metric("Elevated-risk amount", money_short(hm.loc[HIGH, "amount"] + hm.loc[MEDIUM, "amount"]))
    with right:
        st.markdown("#### Weekly flagged amount")
        w = weekly_flagged_amount(name)
        fig = px.bar(w, x="Date", y="high_amt", custom_data=["n_high"])
        fig.update_traces(marker_color=LEVEL_COLOR[HIGH], marker_cornerradius=4,
                          hovertemplate="Week of %{x|%Y-%m-%d}<br>$%{y:,.0f} · %{customdata[0]:,} flagged<extra></extra>")
        fig.update_yaxes(tickprefix="$", tickformat="~s", title=None)
        fig.update_xaxes(title=None)
        st.plotly_chart(style_fig(fig, height=330), width="stretch")

    left, right = st.columns(2, gap="large")
    with left:
        e = merchant_segment_rates(name, "email")
        by_card = len(e) < 2                                    # 沒有 Email 資料的商家改看卡別
        if by_card:
            e = merchant_segment_rates(name, "card")
        st.markdown("#### High-risk rate by " + ("card" if by_card else "email domain"))
        if True:
            fig = px.bar(e, x="high_rate", y="label", orientation="h", custom_data=["n", "n_high"])
            fig.update_traces(marker_color=BLUE, marker_cornerradius=4,
                              hovertemplate="%{y}<br>%{x:.2%} · %{customdata[1]:,} of %{customdata[0]:,}<extra></extra>")
            fig.add_vline(x=avg_rate, line_dash="dash", line_color="#8A94A6", line_width=1.5)
            fig = style_fig(fig, height=60 + 38 * len(e))
            fig.update_xaxes(tickformat=".1%", rangemode="tozero", title=None, showgrid=True, gridcolor="#eeeeee")
            fig.update_yaxes(title=None, showgrid=False)
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Dashed line: merchant average {avg_rate:.2%}")
    with right:
        st.markdown("#### High-risk rate by ticket size")
        b = merchant_ticket_rates(name)
        fig = px.bar(b, x="label", y="high_rate", custom_data=["n", "n_high", "range"])
        fig.update_traces(marker_color=BLUE, marker_cornerradius=4,
                          hovertemplate="%{customdata[2]}<br>%{y:.2%} · %{customdata[1]:,} of %{customdata[0]:,}<extra></extra>")
        fig.add_hline(y=avg_rate, line_dash="dash", line_color="#8A94A6", line_width=1.5)
        fig = style_fig(fig, height=360)
        fig.update_yaxes(tickformat=".1%", rangemode="tozero", title=None)
        fig.update_xaxes(title=None, type="category", tickangle=0)
        st.plotly_chart(fig, width="stretch")
        st.caption("Five equal-count bands · dashed line: merchant average")


def open_cases_for(name: str) -> int:
    return sum(r["Client"] == name and r["Status"] in (ST_PENDING, ST_REVIEW) for r in get_report_store())


def render_portfolio_tab():
    summ = merchant_summary()
    port_rate = summ["high"].sum() / summ["txns"].sum()
    st.subheader("Merchant portfolio")
    st.caption(f"{len(MERCHANTS)} partner merchants that accept card payments through {BANK_NAME}. "
               "Merchants are simulated; their transactions are real data, assigned by transaction type and ticket size.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Partner merchants", len(MERCHANTS))
    c2.metric("Processed volume", money_short(summ['volume'].sum()))
    c3.metric(f"High-risk transactions ({port_rate:.1%})", f"{int(summ['high'].sum()):,}")
    c4.metric("High-risk amount", money_short(summ['high_amt'].sum()))

    left, right = st.columns(2)
    order = summ.sort_values("high_rate")
    with left:
        st.markdown("#### High-risk rate by merchant")
        fig = px.bar(order.reset_index(), x="high_rate", y="merchant", orientation="h", custom_data=["high", "txns"])
        fig.update_traces(marker_color=BLUE, marker_cornerradius=4,
                          hovertemplate="%{y}<br>High-risk rate: %{x:.2%}<br>"
                                        "%{customdata[0]:,} of %{customdata[1]:,} transactions<extra></extra>")
        fig.add_vline(x=port_rate, line_dash="dash", line_color="#8A94A6")
        fig.update_xaxes(tickformat=".0%", title=None)
        fig.update_yaxes(title=None)
        st.plotly_chart(style_fig(fig, height=400), width="stretch")
        st.caption(f"Dashed line: partner-merchant average ({port_rate:.1%}).")
    with right:
        st.markdown("#### Processed volume by merchant")
        fig = px.bar(order.reset_index(), x="volume", y="merchant", orientation="h", custom_data=["txns"])
        fig.update_traces(marker_color=BLUE, marker_cornerradius=4,
                          hovertemplate="%{y}<br>Volume: $%{x:,.0f}<br>%{customdata[0]:,} transactions<extra></extra>")
        fig.update_xaxes(tickprefix="$", tickformat="~s", title=None)
        fig.update_yaxes(title=None)
        st.plotly_chart(style_fig(fig, height=400), width="stretch")

    st.markdown("#### Merchant overview")
    table = summ.reset_index().rename(columns={"merchant": "Merchant"})
    table["Open cases"] = table["Merchant"].map(open_cases_for)
    table = table.rename(columns={"category": "Category", "txns": "Transactions", "volume": "Volume (USD)",
                                  "avg_ticket": "Avg. ticket (USD)", "high": "High-risk txns",
                                  "high_rate": "High-risk rate", "high_amt": "High-risk amount (USD)"})
    table = table[["Merchant", "Category", "Transactions", "High-risk txns", "High-risk rate", "Volume (USD)",
                   "High-risk amount (USD)", "Avg. ticket (USD)", "Open cases"]]
    st.dataframe(
        table.sort_values("High-risk rate", ascending=False), hide_index=True, width="stretch",
        column_config={
            "Transactions": st.column_config.NumberColumn(format="localized"),
            "High-risk txns": st.column_config.NumberColumn(format="localized"),
            "Volume (USD)": st.column_config.NumberColumn(format="dollar"),
            "Avg. ticket (USD)": st.column_config.NumberColumn(format="dollar"),
            "High-risk amount (USD)": st.column_config.NumberColumn(format="dollar"),
            "High-risk rate": st.column_config.ProgressColumn(format="percent", min_value=0,
                                                              max_value=float(summ["high_rate"].max())),
        },
    )

    # ---- 單一商家明細 ----
    st.divider()
    st.markdown("#### Merchant detail")
    name = st.selectbox("Select a merchant", MERCHANT_NAMES,
                        format_func=lambda n: f"{n} · {MERCHANT_BY_NAME[n]['category']}")
    row = summ.loc[name]
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Transactions", f"{int(row['txns']):,}")
    d2.metric("Processed volume", money_short(row['volume']))
    d3.metric("High-risk rate", f"{row['high_rate']:.2%}",
              delta=f"{(row['high_rate'] - port_rate) * 100:+.2f} pts vs. portfolio", delta_color="inverse")
    d4.metric("Open cases", open_cases_for(name))
    render_weekly_compare(name)
    mt = df[df["merchant"] == name]
    st.markdown(f"**Highest-risk transactions at {name}** (top 200 by risk score)")
    show_table(mt.sort_values("risk_score", ascending=False).head(200))


def render_weekly_compare(name: str):
    """某商家與全體合作商家的每週高風險比例比較（同一單位，畫在同一張圖）"""
    w = weekly_high_rate(name).assign(series=name)
    p = weekly_high_rate(None).assign(series="All partner merchants")
    both = pd.concat([w, p])
    fig = px.line(both, x="Date", y="high_rate", color="series", markers=True,
                  color_discrete_map={name: BLUE, "All partner merchants": "#8A94A6"})
    fig.update_traces(line=dict(width=2), marker=dict(size=7),
                      hovertemplate="%{y:.2%}<extra>%{fullData.name}</extra>")
    fig = style_fig(fig, height=320)
    fig.update_layout(showlegend=True, hovermode="x unified", legend=dict(orientation="h", y=1.12, x=0, title=None))
    fig.update_yaxes(tickformat=".1%", rangemode="tozero", title="Weekly high-risk rate")
    fig.update_xaxes(title=None)
    st.plotly_chart(fig, width="stretch")


# =========================================================
# 共用：顧客上傳帳單的風險估計（最近鄰居法 kNN）
# ---------------------------------------------------------
# 做法：在 50 萬筆已評分的交易中，找出與上傳交易「條件最相似」的 50 筆，以它們的平均風險分數作為估計值。
# 相似的定義：先要求產品、卡片、Email、裝置、地區都相同，再找金額最接近的；
#             若條件太嚴格找不到 50 筆，就逐步放寬條件。
# =========================================================
KNN_K = 50
KNN_KEYS = ["ProductCD", "card4", "card6", "P_emaildomain", "DeviceType", "addr1"]
KNN_LEVELS = [KNN_KEYS[:n] for n in (6, 5, 4, 3, 1, 0)]
KNN_LEVEL_DESC = {
    6: "Type, card brand, card type, email, device, region",
    5: "Type, card brand, card type, email, device",
    4: "Type, card brand, card type, email",
    3: "Type, card brand, card type",
    1: "Transaction type only",
    0: "Amount only",
}


def addr_key(v) -> str:
    return "-1" if pd.isna(v) else str(int(float(v)))


@st.cache_resource
def build_knn_index():
    """把參考交易依金額排序，並依各層比對條件分組（只建一次）"""
    ref = df[KNN_KEYS + ["TransactionAmt", "risk_score", "level", "TransactionID"]].copy()
    ref["addr1"] = ref["addr1"].map(addr_key)
    ref["logamt"] = np.log1p(ref["TransactionAmt"]).astype(np.float32)
    ref = ref.sort_values("logamt", kind="mergesort").reset_index(drop=True)
    arrays = {
        "amt": ref["logamt"].to_numpy(),
        "score": ref["risk_score"].to_numpy(np.float32),
        "high": (ref["level"] == HIGH).to_numpy(),
        "tid": ref["TransactionID"].to_numpy(),
    }
    groups = {}
    for keys in KNN_LEVELS:
        if not keys:
            groups[0] = {(): np.arange(len(ref), dtype=np.int32)}
            continue
        idx = ref.groupby(keys, sort=False).indices
        groups[len(keys)] = {(k if isinstance(k, tuple) else (k,)): v.astype(np.int32) for k, v in idx.items()}
    return arrays, groups


def knn_estimate(row: dict, exclude_tid=None):
    """回傳（平均風險分數, 相似交易中高風險的比例, 使用的比對層級）"""
    arrays, groups = build_knn_index()
    la = np.log1p(row["TransactionAmt"])
    need = KNN_K + (1 if exclude_tid is not None else 0)
    for keys in KNN_LEVELS:
        if any(row.get(k) is None for k in keys):       # 顧客沒提供的欄位，不拿來比對
            continue
        pos = groups[len(keys)].get(tuple(row[k] for k in keys))
        if pos is None or len(pos) < need:              # 符合條件的交易太少 → 放寬
            continue
        c = int(np.searchsorted(arrays["amt"][pos], la))
        cand = pos[max(0, c - need): min(len(pos), c + need)]
        cand = cand[np.argsort(np.abs(arrays["amt"][cand] - la), kind="stable")]
        if exclude_tid is not None:
            cand = cand[arrays["tid"][cand] != exclude_tid]
        cand = cand[:KNN_K]
        return float(arrays["score"][cand].mean()), float(arrays["high"][cand].mean()), len(keys)


def ref_row(r) -> dict:
    return {"TransactionAmt": r.TransactionAmt, "ProductCD": r.ProductCD, "card4": r.card4,
            "card6": r.card6, "P_emaildomain": r.P_emaildomain, "DeviceType": r.DeviceType,
            "addr1": addr_key(r.addr1)}


def rank_auc(score, label) -> float:
    """AUC：隨機一個正例分數高於隨機一個負例的機率"""
    r = pd.Series(score).rank().to_numpy()
    n1 = int(label.sum()); n0 = len(label) - n1
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@st.cache_data
def knn_calibration(n: int = 20000):
    """拿已評分的交易「假裝成顧客上傳」，檢查 kNN 估計與原模型的一致程度，並決定風險等級門檻"""
    sample = df.sample(n, random_state=0)
    est = np.array([knn_estimate(ref_row(r), exclude_tid=r.TransactionID)[0]
                    for r in sample.itertuples(index=False)])
    orig = sample["risk_score"].to_numpy()
    orig_high = (sample["level"] == HIGH).to_numpy()
    high_cut = float(np.quantile(est, 1 - metrics["fraud_rate"]))
    mid_cut = float(np.quantile(est, 0.90))
    est_high = est >= high_cut
    return {
        "n": n,
        # Spearman = 兩組「排名」的相關係數（自己算排名，不需要額外安裝 scipy）
        "spearman": float(pd.Series(est).rank().corr(pd.Series(orig).rank())),
        "auc": rank_auc(est, orig_high),
        "recall": float((est_high & orig_high).sum() / orig_high.sum()),
        "precision": float((est_high & orig_high).sum() / max(est_high.sum(), 1)),
        "high_cut": high_cut,
        "mid_cut": mid_cut,
    }


# ---- 上傳檔案的欄位與數值整理（英文、Kaggle 原始欄位、中文欄位都認得）----
COLUMN_ALIASES = {
    "TransactionAmt": ["transactionamt", "amount", "金額", "交易金額"],
    "ProductCD": ["productcd", "transactiontype", "type", "productcode", "product", "交易類型", "產品類別", "產品代碼"],
    "card4": ["card4", "cardbrand", "卡片品牌", "卡別"],
    "card6": ["card6", "cardtype", "卡片種類", "卡種"],
    "P_emaildomain": ["p_emaildomain", "emaildomain", "email", "email網域", "電子郵件網域"],
    "addr1": ["addr1", "regioncode", "region", "地區代碼"],
    "DeviceType": ["devicetype", "device", "裝置類型", "交易裝置"],
    "TransactionID": ["transactionid", "交易編號"],
    "TxnTime": ["transactiontime", "date", "time", "交易時間", "日期", "交易日期"],
}
COLUMN_LABEL = {"TransactionAmt": "Amount", "ProductCD": "Transaction Type", "card4": "Card Brand", "card6": "Card Type",
                "P_emaildomain": "Email Domain", "addr1": "Region Code", "DeviceType": "Device Type",
                "TransactionID": "Transaction ID", "TxnTime": "Transaction Time"}
CARD6_IN = {"credit": "credit", "credit card": "credit", "debit": "debit", "debit card": "debit",
            "信用卡": "credit", "簽帳金融卡": "debit", "金融卡": "debit", "簽帳卡": "debit"}
DEVICE_IN = {"desktop": "desktop", "computer": "desktop", "mobile": "mobile", "phone": "mobile",
             "電腦": "desktop", "桌機": "desktop", "手機": "mobile"}
CARD6_LABEL = {"debit": "Debit", "credit": "Credit"}


PRODUCT_IN = {name.lower(): code for code, name in PRODUCT_LABEL.items()}


def product_code_in(v) -> str:
    """上傳的交易類型可以填名稱（International purchase）或原始代碼（C）"""
    t = str(v).strip()
    t_norm = t.lower().replace("-", "–")
    for name, code in PRODUCT_IN.items():
        if t_norm == name or t.lower() == name.replace("–", "-"):
            return code
    return t.upper()


def read_bill_file(uploaded) -> pd.DataFrame:
    if uploaded.name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded)
    for enc in ("utf-8-sig", "cp950"):          # cp950：台灣 Excel 另存 CSV 常見的編碼
        try:
            uploaded.seek(0)
            return pd.read_csv(uploaded, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Unsupported file encoding")


def normalize_bill(raw: pd.DataFrame):
    """把顧客上傳的表格整理成系統格式；回傳（整理後資料, 找到的欄位, 缺少的欄位, 無效筆數）"""
    lookup = {str(c).strip().lower().replace(" ", "").replace("_", ""): c for c in raw.columns}
    found = {}
    for std, aliases in COLUMN_ALIASES.items():
        for a in aliases:
            key = a.replace(" ", "").replace("_", "")
            if key in lookup:
                found[std] = lookup[key]
                break
    out = pd.DataFrame(index=raw.index)

    def clean(col, fn):
        if col not in found:
            return pd.Series([None] * len(raw), index=raw.index)
        return raw[found[col]].map(lambda v: None if pd.isna(v) or str(v).strip() == "" else fn(v))

    out["TransactionAmt"] = (pd.to_numeric(raw[found["TransactionAmt"]], errors="coerce")
                             if "TransactionAmt" in found else np.nan)
    out["ProductCD"] = clean("ProductCD", product_code_in)
    out["card4"] = clean("card4", lambda v: "american express" if str(v).strip().lower() in ("amex", "american express")
                         else str(v).strip().lower())
    out["card6"] = clean("card6", lambda v: CARD6_IN.get(str(v).strip().lower(), str(v).strip().lower()))
    out["P_emaildomain"] = clean("P_emaildomain", lambda v: str(v).strip().lower())
    out["DeviceType"] = clean("DeviceType", lambda v: DEVICE_IN.get(str(v).strip().lower(), str(v).strip().lower()))
    out["addr1"] = clean("addr1", addr_key)
    out["TxnID"] = clean("TransactionID", lambda v: str(v).strip())
    out["TxnTime"] = clean("TxnTime", lambda v: str(v).strip())

    # 空白一律視為「未提供」（None），比對時不使用該條件
    for c in out.columns.drop("TransactionAmt"):
        out[c] = out[c].astype(object).where(out[c].notna(), None)
    valid = out["TransactionAmt"].notna() & (out["TransactionAmt"] > 0)
    missing = [COLUMN_LABEL[c] for c in KNN_KEYS + ["TransactionAmt"] if c not in found]
    return out[valid].reset_index(drop=True), [COLUMN_LABEL[c] for c in found], missing, int((~valid).sum())


def score_bill(bill: pd.DataFrame) -> pd.DataFrame:
    """逐筆估計風險，回傳檢測結果表"""
    cal = knn_calibration()

    def v(x, default=None):
        return default if x is None or (isinstance(x, float) and np.isnan(x)) else x

    rows = []
    for i, r in bill.iterrows():
        row = {k: v(r[k]) for k in KNN_KEYS + ["TransactionAmt"]}
        score, high_share, lvl = knn_estimate(row)
        level = HIGH if score >= cal["high_cut"] else (MEDIUM if score >= cal["mid_cut"] else LOW)
        rows.append({
            "No.": i + 1,
            "Transaction Time": v(r["TxnTime"], ""),
            "Transaction ID": v(r["TxnID"], ""),
            "Amount (USD)": float(r["TransactionAmt"]),
            "Transaction Type": product_label(v(r["ProductCD"], NOT_PROVIDED)),
            "Card": f"{v(r['card4'], NOT_PROVIDED)} / {CARD6_LABEL.get(v(r['card6']), v(r['card6'], NOT_PROVIDED))}",
            "Email Domain": v(r["P_emaildomain"], NOT_PROVIDED),
            "Device": v(r["DeviceType"], NOT_PROVIDED),
            "Risk Level": level,
            "High-Risk Share of Similar Txns": high_share,
            "Matched On": KNN_LEVEL_DESC[lvl],
            "_score": score,
        })
    return pd.DataFrame(rows)


def bill_template() -> bytes:
    t = pd.DataFrame({
        "Transaction Time": ["2026-12-01 10:15", "2026-12-03 21:40", "2026-12-05 02:13"],
        "Amount": [35.5, 50.0, 980.0],
        "Transaction Type": ["Online retail purchase", "Prepaid / top-up – standard", "International purchase"],
        "Card Brand": ["visa", "mastercard", "visa"],
        "Card Type": ["Debit", "Credit", "Credit"],
        "Email Domain": ["gmail.com", "yahoo.com", "anonymous.com"],
        "Region Code": [299, 204, ""],
        "Device Type": ["", "desktop", "mobile"],
    })
    return t.to_csv(index=False).encode("utf-8-sig")


@st.cache_data
def sample_bill() -> pd.DataFrame:
    """範例帳單：從資料中抽 20 筆真實交易，轉成顧客常見的帳單格式"""
    pick = pd.concat([
        df[df["level"] == LOW].sample(16, random_state=7),
        df[df["level"] == MEDIUM].sample(1, random_state=7),
        df[df["level"] == HIGH].sample(3, random_state=7),
    ]).sample(frac=1, random_state=7)
    days = np.random.default_rng(7).integers(1, 30, len(pick))
    today = pd.Timestamp(datetime.now(TIMEZONE).date())
    return pd.DataFrame({
        "Transaction Time": [(today - pd.Timedelta(days=int(d)) + (t - t.normalize())).strftime("%Y-%m-%d %H:%M")
                             for d, t in zip(days, pick["Date"])],
        "Amount": pick["TransactionAmt"].round(2).to_numpy(),
        "Transaction Type": pick["ProductCD"].map(product_label).to_numpy(),
        "Card Brand": pick["card4"].replace(UNKNOWN, "").to_numpy(),
        "Card Type": pick["card6"].map(CARD6_LABEL).fillna("").to_numpy(),
        "Email Domain": pick["P_emaildomain"].replace(UNKNOWN, "").to_numpy(),
        "Region Code": pick["addr1"].map(lambda v: "" if pd.isna(v) else str(int(v))).to_numpy(),
        "Device Type": pick["DeviceType"].replace(UNKNOWN, "").to_numpy(),
    })


# ---------------------------------------------------------
# Model 分頁：帳單風險檢測（最近鄰居法）的準確度檢查
# ---------------------------------------------------------
def render_knn_check():
    st.subheader("Statement Risk Check: similar-transaction matching")
    st.markdown(f"""
Statements uploaded by customers are not in the bank's records, so no model score is available for them.
The system estimates risk with **k-nearest neighbors (kNN)**: among {len(df):,} scored transactions, it finds the
**{KNN_K} most similar** and uses their average risk score. Matching first requires the same transaction type, card, email,
device, and region, then picks the closest amounts; if too few matches exist, conditions are relaxed step by step.
""")
    with st.spinner("Calculating…"):
        cal = knn_calibration()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rank agreement (Spearman)", f"{cal['spearman']:.3f}",
              help="Rank correlation between estimated scores and original model scores; 1 means identical ordering.")
    c2.metric("AUC vs. model high-risk", f"{cal['auc']:.3f}",
              help="How well the estimate ranks transactions the original model flagged as high-risk.")
    c3.metric("High-risk recall", f"{cal['recall']:.1%}",
              help="Share of model-flagged high-risk transactions that the estimate also flags as high-risk.")
    c4.metric("High-risk precision", f"{cal['precision']:.1%}",
              help="Share of estimate-flagged high-risk transactions that the original model also flagged.")
    st.caption(f"Method: {cal['n']:,} scored transactions were randomly sampled and treated as customer uploads "
               "(each excluded from its own matches), then compared with the original model. "
               "The benchmark is the original model's judgment, not confirmed fraud labels.")
    st.info("**Limitation**: This method can only match on fields visible in a statement. It has no access to the cardholder "
            "behavior and anonymized features the original model uses, so it is less accurate. Results are for customer "
            "reference only and are subject to manual review.")


# ---------------------------------------------------------
# Model 分頁：訓練過程分析
# ---------------------------------------------------------
def finding_card(col, label, value, text):
    with col, st.container(border=True, height="stretch"):
        st.caption(label)
        st.markdown(f"### {value}")
        st.write(text)


def render_training_analysis():
    st.subheader("Training analysis")

    gap_blend = metrics["Blend"] - metrics["LightGBM"]
    gap_model = metrics["LightGBM"] - metrics["CatBoost"]
    fold_mean = FOLD_AUC[["XGBoost", "CatBoost", "LightGBM"]].mean(axis=1)
    hard, easy = fold_mean.idxmin(), fold_mean.idxmax()
    near_cap = int((BEST_ITER["CatBoost best iteration"] >= CAT_MAX_ITER - 150).sum())
    xgb_lo, xgb_hi = BEST_ITER["XGBoost best iteration"].min(), BEST_ITER["XGBoost best iteration"].max()

    c1, c2, c3, c4 = st.columns(4)
    finding_card(c1, "Blend vs. best single model", f"{gap_blend:+.4f}",
                 f"The rank blend ({metrics['Blend']:.4f}) scores {abs(gap_blend):.4f} lower than LightGBM alone. "
                 f"The best model, LightGBM, gets only {BLEND_WEIGHTS['LightGBM']:.0%} of the weight, "
                 f"while the weakest, CatBoost, gets {BLEND_WEIGHTS['CatBoost']:.0%}.")
    finding_card(c2, "Best single model", f"LightGBM {metrics['LightGBM']:.4f}",
                 f"LightGBM performs best of the three; CatBoost is weakest ({metrics['CatBoost']:.4f}), "
                 f"a gap of {gap_model:.4f}.")
    finding_card(c3, "Spread across folds", f"{fold_mean.max() - fold_mean.min():.3f}",
                 f"{FOLD_AUC['Fold'][hard]} is hardest (mean AUC {fold_mean[hard]:.4f}); "
                 f"{FOLD_AUC['Fold'][easy]} is easiest (mean {fold_mean[easy]:.4f}).")
    finding_card(c4, "CatBoost is undertrained", f"{near_cap} / 6 folds",
                 f"In {near_cap} folds, the best iteration falls within the last 150 of the {CAT_MAX_ITER:,}-iteration cap "
                 f"and the score is still rising; XGBoost, by contrast, converges by iteration {xgb_lo}–{xgb_hi}.")

    st.write("")
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("#### Validation AUC by fold")
        st.caption("Each fold validates on a different month. All three models rise and fall together, "
                   "so difficulty comes mainly from the data itself.")
        long = FOLD_AUC.melt(id_vars="Fold", var_name="Model", value_name="AUC")
        fig = px.line(long, x="Fold", y="AUC", color="Model", markers=True, color_discrete_sequence=SERIES_COLORS[:3])
        fig.update_traces(line=dict(width=2), marker=dict(size=8), hovertemplate="%{y:.4f}<extra>%{fullData.name}</extra>")
        fig = style_fig(fig, height=340)
        fig.update_layout(showlegend=True, hovermode="x unified", legend=dict(orientation="h", y=1.1, x=0, title=None))
        fig.update_yaxes(title="AUC", tickformat=".3f")
        fig.update_xaxes(title=None)
        st.plotly_chart(fig, width="stretch")
        with st.expander("View data table"):
            st.dataframe(FOLD_AUC.assign(**{"3-model mean": fold_mean.round(4)}), hide_index=True, width="stretch")

    with right, st.container(border=True):
        st.markdown("#### CatBoost learning curves")
        st.caption(f"Validation AUC by iteration for each fold. The dashed line is the {CAT_MAX_ITER:,}-iteration cap: "
                   "most folds are still improving when they hit it.")
        curve = pd.DataFrame([{"Fold": k, "Iteration": CAT_ITERS[i], "AUC": v}
                              for k, vals in CAT_CURVE.items() for i, v in enumerate(vals)])
        fig = px.line(curve, x="Iteration", y="AUC", color="Fold", markers=True, color_discrete_sequence=SERIES_COLORS)
        fig.update_traces(line=dict(width=2), marker=dict(size=8), hovertemplate="%{y:.4f}<extra>%{fullData.name}</extra>")
        fig.add_vline(x=CAT_MAX_ITER, line_dash="dash", line_color="#999999")
        fig = style_fig(fig, height=340)
        fig.update_layout(showlegend=True, hovermode="x unified", legend=dict(orientation="h", y=1.1, x=0, title=None))
        fig.update_yaxes(title="Validation AUC", tickformat=".2f")
        fig.update_xaxes(title="Iteration", tickformat=",")
        st.plotly_chart(fig, width="stretch")
        with st.expander("View best iterations by model"):
            st.dataframe(BEST_ITER, hide_index=True, width="stretch")
            st.caption("LightGBM's best iterations were not logged during training, so they are not listed.")

    st.markdown("#### Next steps")
    st.markdown("""
1. **Rebalance the blend weights**: give LightGBM more weight, or use LightGBM alone, which also simplifies deployment.
2. **Let CatBoost finish training**: raise the iteration cap or learning rate; its score still has room to improve.
3. **Investigate the hardest fold**: fraud patterns in that month may differ from the others.
""")


# ---------------------------------------------------------
# 後台第五個分頁：Customer Reports（覆核佇列）
# ---------------------------------------------------------
def render_reports_tab():
    store = get_report_store()
    st.subheader("Case review queue")
    st.caption("Every case submitted by a client lands here: unauthorized-transaction reports and disputes from personal "
               "customers, and escalations from partner merchants. A reviewer opens a case, checks the transaction against "
               "the model's risk assessment, decides the outcome, and sends a written reply. The reply and the new status "
               "appear immediately on the client's Case Status page. Internal notes stay within the bank. "
               "Data is held in memory and is cleared when the site restarts.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("All cases", len(store))
    c2.metric("Open", pending_count())
    c3.metric("Awaiting first reply", sum(r["Status"] == ST_PENDING for r in store))
    c4.metric("Confirmed fraud", sum(r["Status"] == ST_FRAUD for r in store))

    with st.expander("Testing: add a sample case"):
        if st.button("Generate a sample unauthorized transaction report"):
            t = df.loc[df["level"] == HIGH].sample(1).iloc[0]
            add_report("Sample customer", int(t["TransactionID"]), KIND_NOT_ME,
                       "I did not make a purchase at this time and do not recognize this charge.", "0912-345-678")
            st.rerun()

    if not store:
        st.info("No cases yet. Merchant escalations and customer reports will appear here.")
        return

    view = st.segmented_control("Show", ["Open", "Closed", "All"], default="Open", key="case_filter")
    open_set = (ST_PENDING, ST_REVIEW)
    shown = [r for r in reversed(store)
             if view == "All" or (view == "Open") == (r["Status"] in open_set)]
    if not shown:
        st.info(f"No {(view or 'open').lower()} cases.")
        render_focused_case(store)
        return

    table = pd.DataFrame([{
        "Case ID": r["Case ID"], "Status": r["Status"], "Submitted": r["Submitted"], "Client": r["Client"], "Client Type": r["Client Type"],
        "Report Type": r["Report Type"], "Transaction ID": r["Transaction ID"], "Amount (USD)": r["Amount (USD)"],
        "Model Risk Level": r["Model Risk Level"], "Replies": len(r["Replies"]),
        "Last Update": r["Last Update"], "Handled By": r["Handled By"],
    } for r in shown])
    st.caption("Select a row to open the case.")
    sel = st.dataframe(table, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                       key=f"case_table_{view}_{st.session_state.get('case_ver', 0)}", column_config={
                           "Amount (USD)": st.column_config.NumberColumn(format="dollar"),
                           "Replies": st.column_config.NumberColumn(width="small"),
                       })
    full = pd.DataFrame([{k: v for k, v in r.items() if k not in ("Replies", "Seen")} |
                         {"Latest Reply": r["Replies"][-1]["Message"] if r["Replies"] else ""} for r in store])
    st.download_button("Download cases (CSV)", full.to_csv(index=False).encode("utf-8-sig"),
                       file_name="case_queue.csv", mime="text/csv")

    rows = sel.selection.rows if sel and sel.selection else []
    if rows:
        st.session_state.case_focus = shown[rows[0]]["Case ID"]
    render_focused_case(store)


def render_focused_case(store: list):
    """顯示目前開啟的案件（送出覆核後，案件可能已移到 Closed，但面板仍停留在該案件）"""
    focus = next((r for r in store if r["Case ID"] == st.session_state.get("case_focus")), None)
    if focus:
        render_case_review(focus)


def render_case_review(rec: dict):
    """單一案件的覆核面板"""
    st.divider()
    head, badge = st.columns([3, 1])
    head.markdown(f"### Case {rec['Case ID']} · {rec['Report Type']}")
    badge.markdown(f'<div style="text-align:right;padding-top:14px">{status_badge(rec["Status"])}</div>',
                   unsafe_allow_html=True)

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.markdown("#### Case details")
        info = {"Client": f"{rec['Client']} ({rec['Client Type']})", "Submitted": rec["Submitted"],
                "Contact": rec["Contact"] or "—", "Transaction ID": rec["Transaction ID"],
                "Amount": f"${rec['Amount (USD)']:,.2f}" if rec["Amount (USD)"] is not None else "—",
                "Model risk level": rec["Model Risk Level"]}
        ref = rec["Transaction ID"]
        match = df[df["TransactionID"] == int(ref)] if ref.isdigit() else df.iloc[0:0]
        if not match.empty:
            t = match.iloc[0]
            info.update({
                "Risk percentile": f"Riskier than {t['percentile']:.1f}% of transactions",
                "Transaction time": fmt_time(t["Date"]), "Merchant": t["merchant"],
                "Transaction type": product_label(t["ProductCD"]),
                "Card": f"{t['card4']} / {t['card6']}", "Email domain": t["P_emaildomain"],
                "Device": device_label(t["DeviceType"]),
            })
        st.dataframe(pd.DataFrame({"Field": list(info), "Value": [str(v) for v in info.values()]}),
                     hide_index=True, width="stretch", height=35 * (len(info) + 1) + 3)
        if rec["Internal Note"]:
            st.markdown("#### Internal notes")
            st.code(rec["Internal Note"], language=None, wrap_lines=True)

    with right:
        st.markdown("#### Correspondence")
        render_thread(rec, staff=True)

        st.markdown("#### Review decision")
        options = [ST_REVIEW, ST_FRAUD, ST_LEGIT]
        current = rec["Status"] if rec["Status"] in options else ST_REVIEW
        decision = st.radio("Decision", options, index=options.index(current), horizontal=True,
                            key=f"dec_{rec['Case ID']}")
        template = REPLY_TEMPLATES.get(rec["Client Type"], REPLY_TEMPLATES["Personal"])[decision]
        message = st.text_area("Reply to client (visible on the client's Case Status page)", value=template,
                               height=120, key=f"reply_{rec['Case ID']}_{decision}")
        internal = st.text_area("Internal note (bank staff only, optional)", height=80,
                                key=f"internal_{rec['Case ID']}_{len(rec['Replies'])}")
        if st.button("Send decision", type="primary", key=f"send_{rec['Case ID']}"):
            if not message.strip():
                st.error("A reply to the client is required.")
            else:
                add_reply(rec, decision, message, internal, st.session_state.user)
                st.session_state.case_ver = st.session_state.get("case_ver", 0) + 1   # 清除表格選取，面板仍停在此案件
                st.toast(f"Case {rec['Case ID']} updated: {decision}. The client can now see your reply.")
                st.rerun()


# =========================================================
# 3. 後台登入頁
# =========================================================
def render_login():
    if brand_bar("Risk Management · Internal", button="Back to customer site", key="stafflogin"):
        st.session_state.page = "front"
        st.rerun()
    page_background_css()
    with st.container(key="photohero_staff"):
        _, right = st.columns([1.25, 1], gap="large")
        with right:
            st.markdown('<div class="lc-photo-kicker">Risk Management</div>'
                        '<div class="lc-photo-title">Transaction Alert &amp; Review Workbench</div>',
                        unsafe_allow_html=True)
            render_staff_login_form()


def render_staff_login_form():
    with st.container(key="logincard"):
        st.markdown('<div class="lc-login-title">Staff sign-in</div>'
                    '<div class="lc-login-sub">Authorized risk management personnel only.</div>', unsafe_allow_html=True)
        with st.form("login_form", border=False):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
        if submitted:
            real_user, real_pw = get_credentials()
            if hmac.compare_digest(username, real_user) and hmac.compare_digest(password, real_pw):
                st.session_state.user = username
                st.session_state.page = "back"
                st.rerun()
            else:
                st.error("Incorrect username or password. Please try again.")


# =========================================================
# 4. 前台（顧客網路銀行）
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
    # 一般交易取自最近 30 天、可疑交易取自最近 3 天（日期已在 load_data 統一平移到今天）
    last_day = df["Date"].max().normalize()
    recent = df["Date"] >= last_day - pd.Timedelta(days=29)
    very_recent = df["Date"] >= last_day - pd.Timedelta(days=2)
    normal_pool = df[recent & same_card & (df["level"] == LOW) & (df["P_emaildomain"] == p["email"])]
    if len(normal_pool) < N_NORMAL_TXNS:
        normal_pool = df[recent & same_card & (df["level"] == LOW)]
    high_pool = df[very_recent & same_card & (df["level"] == HIGH)]
    if len(high_pool) < p["n_high"]:
        high_pool = df[recent & (df["level"] == HIGH)]

    normal = normal_pool.sample(N_NORMAL_TXNS, random_state=p["seed"])
    high = high_pool.sample(p["n_high"], random_state=p["seed"])
    txns = pd.concat([normal, high])
    txns["DisplayTime"] = txns["Date"]
    return txns.sort_values("DisplayTime", ascending=False)


def latest_report(customer: str, txn_id):
    reports = [r for r in get_report_store() if r["Client"] == customer and r["Transaction ID"] == str(txn_id)]
    return reports[-1] if reports else None


def customer_status(rep) -> str:
    """把後台的處理狀態，轉成顧客端顯示的狀態"""
    if rep["Report Type"] == KIND_IS_ME:
        return "Confirmed by cardholder"
    if rep.get("Client Type") == "Merchant":
        return {ST_PENDING: "Escalated, pending bank review", ST_REVIEW: "Under bank review",
                ST_FRAUD: "Closed: confirmed fraud", ST_LEGIT: "Closed: confirmed legitimate"}[rep["Status"]]
    return {
        ST_PENDING: "Received, pending review",
        ST_REVIEW: "Under review",
        ST_FRAUD: "Closed: confirmed unauthorized",
        ST_LEGIT: "Closed: confirmed authorized",
    }[rep["Status"]]


def fmt_time(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M")


def device_label(v) -> str:
    return NOT_PROVIDED if v == UNKNOWN else v


# =========================================================
# 前台系統版面：左側選單＋Logo 首頁（商家與個人共用）
# =========================================================
LOGO_FILE = DATA_DIR / "logo.png"   # 品牌 Logo 圖檔（與 app.py 放在同一資料夾）


@st.cache_data
def logo_home_uri():
    """登入後首頁的整頁 Logo 圖"""
    return ("data:image/png;base64," + base64.b64encode(LOGO_FILE.read_bytes()).decode()) if LOGO_FILE.exists() else None


@st.cache_data
def logo_cut_uri(max_size: tuple = (480, 200)):
    """從 Logo 圖裁出標誌與字樣、去掉白底（左側選單與首頁共用）"""
    if not LOGO_FILE.exists():
        return None
    from io import BytesIO
    from PIL import Image
    im = Image.open(LOGO_FILE).convert("RGBA")
    a = np.asarray(im).astype(np.int16)
    ink = (765 - a[..., :3].sum(axis=2)) > 40                     # 非白色的部分就是 Logo
    ys, xs = np.where(ink)
    im = im.crop((max(xs.min() - 8, 0), max(ys.min() - 8, 0), xs.max() + 8, ys.max() + 8))
    arr = np.asarray(im).copy()
    darkness = 765 - arr[..., :3].astype(np.int16).sum(axis=2)      # 越接近白色越透明，邊緣保持平滑
    arr[..., 3] = np.clip(darkness * 2.2, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr)
    im.thumbnail(max_size)
    buf = BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def logo_side_uri():
    return logo_cut_uri((480, 200))


def home_splash_css():
    uri = logo_cut_uri((1400, 600))
    if uri:
        st.markdown(f"<style>[data-testid='stApp'] {{ background: #FEFEFE; }}"
                    f"[data-testid='stMain'] {{ background: url('{uri}') center 46% / min(64%, 820px) auto no-repeat; }}</style>",
                    unsafe_allow_html=True)


GOTO_PATTERN = re.compile(r"/?\s*(?:to)?\s*([A-Za-z]\d{2})", re.IGNORECASE)


def _goto(state_key: str, codes: dict, input_key: str):
    """快速跳頁：輸入 /to A02、/toA02 或 A02 都可以"""
    raw = st.session_state.get(input_key, "").strip()
    st.session_state[input_key] = ""
    m = GOTO_PATTERN.fullmatch(raw)
    if m and m.group(1).upper() in codes:
        st.session_state[state_key] = codes[m.group(1).upper()]
    elif raw:
        st.session_state["_goto_error"] = raw


def goto_box(state_key: str, codes: dict):
    input_key = f"goto_{state_key}"
    st.text_input("Go to page", key=input_key, placeholder=f"/to {next(iter(codes))}", label_visibility="collapsed", width=150,
                  on_change=_goto, args=(state_key, codes, input_key))
    bad = st.session_state.pop("_goto_error", None)
    if bad:
        st.toast(f"Unknown page code: {bad}")


def portal_sidebar(user: str, detail: str, items: list, state_key: str, prefix: str):
    """左側條列式選單只在 Home 顯示；進入細項頁面後收起選單，改在上方顯示返回列，讓使用者專心處理該頁。
    每一頁有固定代碼（商家 A01、A02…；個人 B01、B02…），可在左上角輸入 /to 代碼直接跳頁。
    items：[(代號, 顯示名稱), ...]；回傳（目前頁面代號, 是否按了登出）"""
    if state_key not in st.session_state:
        st.session_state[state_key] = "home"
    codes = {f"{prefix}{i:02d}": key for i, (key, _) in enumerate(items, start=1)}
    code_of = {v: k for k, v in codes.items()}
    page = st.session_state[state_key]
    st.session_state["_page_code"] = code_of.get(page, "")

    if page != "home":
        with st.container(key="topnav", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            with st.container(horizontal=True, vertical_alignment="center", width="content", gap="medium"):
                goto_box(state_key, codes)
                if st.button("Menu", icon=":material/arrow_back:", type="tertiary", key=f"back_{state_key}"):
                    st.session_state[state_key] = "home"
                    st.rerun()
            st.markdown(f'<div class="lc-topnav-user"><b>{SYSTEM_NAME.upper()}</b>{user}</div>', unsafe_allow_html=True)
            signed_out = st.button("Sign out", type="tertiary", key=f"signout_top_{state_key}")
        return page, signed_out

    with st.sidebar:
        goto_box(state_key, codes)
        logo = logo_side_uri()
        logo_html = f'<img src="{logo}" class="lc-side-logo" alt="{BANK_NAME}">' if logo else ""
        st.markdown(f'{logo_html}<div class="lc-side-sys">{SYSTEM_NAME} · Fraud Defense</div>'
                    f'<div class="lc-side-user"><b>{user}</b><br>{detail}</div>', unsafe_allow_html=True)
        for code, (key, label) in zip(codes, items):
            active = page == key
            if st.button(f"{code}\u00a0\u00a0\u00a0{label}", key=f"nav_{state_key}_{key}",
                         type="primary" if active else "tertiary", width="stretch"):
                st.session_state[state_key] = key
                st.rerun()
        st.divider()
        signed_out = st.button("Sign out", key=f"signout_{state_key}", width="stretch")
        st.markdown('<div class="lc-side-legal">Simulated system for a course project.</div>', unsafe_allow_html=True)
    return page, signed_out


def page_title(title: str, sub: str = ""):
    code = st.session_state.get("_page_code", "")
    if code:
        st.markdown(f'<div class="lc-page-code">{code}</div>', unsafe_allow_html=True)
    st.markdown(f"## {title}")
    if sub:
        st.caption(sub)


# ---------------------------------------------------------
# 4-1. 前台首頁（未登入）
# ---------------------------------------------------------
def render_customer_landing():
    if brand_bar(f"{SYSTEM_NAME} Fraud Defense", button="Staff portal", key="landing"):
        st.session_state.page = "login"
        st.rerun()

    page_background_css()
    with st.container(key="photohero"):
        _, right = st.columns([1.35, 1], gap="large")
        with right:
            st.write("")
            with st.container(key="logincard"):
                st.markdown(f'<div class="lc-sys-name">{SYSTEM_NAME.upper()}</div>'
                            f'<div class="lc-sys-sub">Fraud Defense · {BANK_NAME}</div>', unsafe_allow_html=True)
                kind = st.segmented_control("Account type", ["Business", "Personal"], default="Business",
                                            label_visibility="collapsed", key="login_kind") or "Business"
                if kind == "Business":
                    render_merchant_login()
                else:
                    render_personal_login()
    st.markdown(f'<div class="lc-login-legal">© 2026 {BANK_NAME} · Simulated system for a course project. '
                f'Not a real financial institution.</div>', unsafe_allow_html=True)


def render_merchant_login():
    with st.form("merchant_login", border=False):
        username = st.text_input("Merchant ID")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
    if submitted:
        mid = username.strip().lower()
        accounts = get_merchant_accounts()
        if mid in accounts and mid in MERCHANT_BY_ID and hmac.compare_digest(password, str(accounts[mid])):
            st.session_state.merchant = mid
            st.session_state.nav_merchant = "home"
            log_event(MERCHANT_BY_ID[mid]["name"], mid.upper(), "Sign in", "Merchant portal", "Successful sign-in")
            st.rerun()
        else:
            if mid in MERCHANT_BY_ID:
                log_event(MERCHANT_BY_ID[mid]["name"], mid.upper(), "Sign-in failed", "Merchant portal", "Incorrect password")
            st.error("Invalid Merchant ID or password.")


def render_personal_login():
    with st.form("customer_login", border=False):
        username = st.text_input("User ID")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
    if submitted:
        accounts = get_customer_accounts()
        if username in accounts and username in CUSTOMER_PROFILES and \
                hmac.compare_digest(password, str(accounts[username])):
            st.session_state.customer = username
            st.session_state.nav_personal = "home"
            st.rerun()
        else:
            st.error("Invalid User ID or password.")


# ---------------------------------------------------------
# 4-2. 顧客專區（登入後）
# ---------------------------------------------------------
def render_customer_portal():
    name = st.session_state.customer
    p = CUSTOMER_PROFILES[name]
    txns = build_customer_txns(name)
    card_label = f"{p['card4'].upper()} {CARD6_LABEL.get(p['card6'], '')} •••• {p['last4']}"

    # 待確認：模型判定為高風險、且顧客尚未回覆的交易
    flagged_all = txns[txns["level"] == HIGH]
    pending = flagged_all[[latest_report(name, int(t)) is None for t in flagged_all["TransactionID"]]]

    page, signed_out = portal_sidebar(
        name, card_label,
        [("home", "Home"), ("account", "Account Summary"),
         ("pending", f"Pending Confirmation ({len(pending)})" if len(pending) else "Pending Confirmation"),
         ("history", "Transaction History"), ("statement", "Statement Risk Check"),
         ("cases", f"Case Status ({unread_replies(name)} new)" if unread_replies(name) else "Case Status"),
         ("dispute", "Dispute a Transaction")],
        "nav_personal", "B")
    if signed_out:
        st.session_state.customer = None
        st.session_state.reporting = None
        st.session_state["bill_result_Personal"] = None
        st.session_state.nav_personal = "home"
        st.rerun()

    if page == "home":
        home_splash_css()
        return

    # ---- Account Summary：虛擬卡片＋近 30 天統計 ----
    if page == "account":
        page_title("Account Summary")
        render_account_summary(name, p, txns, flagged_all)

    # ---- Pending Confirmation ----
    if page == "pending":
        page_title("Pending Confirmation")
        render_pending(name, pending, card_label)

    # ---- Transaction History ----
    if page == "history":
        page_title("Transaction History", "Last 30 days")
        render_history(name, txns)

    # ---- Statement Risk Check（顧客上傳，最近鄰居法估計）----
    if page == "statement":
        page_title("Statement Risk Check")
        render_bill_check(name)

    # ---- Case Status ----
    if page == "cases":
        page_title("Case Status")
        render_case_list(name, "No reports or disputes.")

    # ---- Dispute a Transaction ----
    if page == "dispute":
        page_title("Dispute a Transaction")
        render_dispute(name, txns)


def render_account_summary(name, p, txns, flagged_all):
    card_col, s1, s2, s3 = st.columns([1.5, 1, 1, 1], vertical_alignment="center")
    card_col.markdown(f"""
<div class="lc-cardviz">
  <div class="lc-cardviz-top"><span class="lc-chip"></span><span style="font-weight:700;letter-spacing:.1em">{p['card4'].upper()}</span></div>
  <div class="lc-cardviz-num">•••• •••• •••• {p['last4']}</div>
  <div class="lc-cardviz-bottom"><span>{name}</span><span>{CARD6_LABEL.get(p['card6'], '')}</span></div>
</div>""", unsafe_allow_html=True)
    s1.metric("Transactions (30 days)", f"{len(txns)}")
    s2.metric("Total spend (30 days)", f"${txns['TransactionAmt'].sum():,.2f}")
    s3.metric("Security alerts", f"{len(flagged_all)}")


def render_pending(name, pending, card_label):
    if True:
        if pending.empty:
            st.info("No transactions awaiting confirmation.")
        for _, t in pending.iterrows():
            tid = int(t["TransactionID"])
            with st.container(border=True):
                info, act = st.columns([2, 1])
                with info:
                    st.markdown(f"**Suspicious transaction alert** · Transaction ID {tid}")
                    st.markdown(
                        f"Type: {product_label(t['ProductCD'])}  \n"
                        f"Time: {fmt_time(t['DisplayTime'])} · Amount: **USD {t['TransactionAmt']:,.2f}**  \n"
                        f"Card: {card_label} · Device: {device_label(t['DeviceType'])}"
                    )
                with act:
                    if st.button("Yes, this was me", key=f"me_{tid}", width="stretch"):
                        add_report(name, tid, KIND_IS_ME, "Cardholder confirmed the transaction.", "",
                                   status=ST_LEGIT, handler="System (cardholder confirmation)")
                        st.toast("Thank you. The transaction has been confirmed.")
                        st.rerun()
                    if st.button("No, report unauthorized", key=f"notme_{tid}", type="primary", width="stretch"):
                        st.session_state.reporting = tid
                        st.rerun()

                if st.session_state.get("reporting") == tid:
                    with st.form(f"report_form_{tid}"):
                        st.markdown("**Unauthorized transaction report**")
                        detail = st.text_area("Details (optional)",
                                              placeholder="e.g., I did not make any online purchase at this time.")
                        contact = st.text_input("Contact phone (required)")
                        freeze = st.checkbox("I agree to temporarily block this card to prevent further losses")
                        c1, c2 = st.columns(2)
                        send = c1.form_submit_button("Submit report", type="primary", width="stretch")
                        cancel = c2.form_submit_button("Cancel", width="stretch")
                    if cancel:
                        st.session_state.reporting = None
                        st.rerun()
                    if send:
                        if not contact.strip():
                            st.error("Please enter a contact phone number.")
                        else:
                            note = detail.strip() or "(none provided)"
                            if freeze:
                                note += " [Customer consents to card block]"
                            add_report(name, tid, KIND_NOT_ME, note, contact.strip())
                            st.session_state.reporting = None
                            st.toast("Your report has been received and will be reviewed shortly.")
                            st.rerun()



def render_history(name, txns):
    if True:
        def status_of(row):
            rep = latest_report(name, int(row["TransactionID"]))
            if rep:
                return customer_status(rep)
            return "Awaiting confirmation" if row["level"] == HIGH else "Normal"

        hist = pd.DataFrame({
            "Transaction Time": txns["DisplayTime"].map(fmt_time),
            "Transaction ID": txns["TransactionID"].astype(int),
            "Amount (USD)": txns["TransactionAmt"],
            "Transaction Type": txns["ProductCD"].map(product_label),
            "Device": txns["DeviceType"].map(device_label),
            "Status": txns.apply(status_of, axis=1),
        })
        st.dataframe(hist, hide_index=True, width="stretch",
                     column_config={"Amount (USD)": st.column_config.NumberColumn(format="dollar")})


def render_dispute(name, txns):
    if True:
        options = {int(t["TransactionID"]): f"{fmt_time(t['DisplayTime'])} · USD {t['TransactionAmt']:,.2f} · "
                                            f"Transaction ID {int(t['TransactionID'])}"
                   for _, t in txns.iterrows()}
        with st.form("dispute_form", clear_on_submit=True):
            tid = st.selectbox("Transaction", list(options), format_func=options.get)
            dtype = st.selectbox("Dispute type", DISPUTE_TYPES)
            detail = st.text_area("Description (required)")
            contact = st.text_input("Contact phone (required)")
            send = st.form_submit_button("Submit dispute", type="primary")
        if send:
            if not detail.strip() or not contact.strip():
                st.error("Please enter a description and a contact phone number.")
            else:
                add_report(name, int(tid), f"Dispute: {dtype}", detail.strip(), contact.strip())
                st.success("Dispute submitted.")


# ---------------------------------------------------------
# 4-3. Statement Risk Check（顧客自行上傳其他卡片或平台的帳單）
# ---------------------------------------------------------
def set_bill_result(result_key: str, bill: pd.DataFrame, name: str, client_type: str):
    st.session_state[result_key] = score_bill(bill)
    if client_type == "Merchant":
        log_event(name, st.session_state.merchant.upper(), "Batch risk check", "Uploaded transactions",
                  f"{len(bill):,} transaction(s) checked")


def render_bill_check(name: str, client_type: str = "Personal"):
    result_key = f"bill_result_{client_type}"      # 個人與商家的檢測結果分開存
    mode = st.radio("Input", ["Upload a statement", "Enter one transaction", "Use a sample statement"],
                    horizontal=True, label_visibility="collapsed")

    if mode == "Upload a statement":
        st.download_button("Download statement template (CSV)", bill_template(),
                           file_name="statement_template.csv", mime="text/csv")
        uploaded = st.file_uploader("Upload statement (CSV or Excel)", type=["csv", "xlsx"])
        if uploaded is not None:
            try:
                raw = read_bill_file(uploaded)
            except Exception:
                st.error("This file could not be read. Please upload a CSV or Excel file.")
                return
            bill, found, missing, invalid = normalize_bill(raw)
            if "Amount" not in found:
                st.error("No Amount column found. Please refer to the statement template.")
                return
            with st.container(border=True):
                st.markdown("**File check**")
                st.write(f"{len(raw)} rows found, {len(bill)} can be checked"
                         + (f" ({invalid} rows with an invalid amount were skipped)" if invalid else "") + ".")
                st.write("Recognized columns: " + ", ".join(found))
                if missing:
                    st.caption("Missing columns: " + ", ".join(missing))
                st.dataframe(raw.head(5), hide_index=True, width="stretch")
            if st.button("Run check", type="primary", disabled=bill.empty):
                set_bill_result(result_key, bill, name, client_type)

    elif mode == "Enter one transaction":
        domains = [d for d in df["P_emaildomain"].value_counts().index if d != UNKNOWN][:30]
        with st.form("manual_bill"):
            c1, c2, c3 = st.columns(3)
            amt = c1.number_input("Amount (USD)", min_value=0.01, value=50.0, step=10.0)
            prod = c2.selectbox("Transaction type", [c for c in PRODUCT_ORDER if c in set(df["ProductCD"])],
                                format_func=product_label)
            card4 = c3.selectbox("Card brand", ["visa", "mastercard", "american express", "discover"])
            c4, c5, c6 = st.columns(3)
            card6 = c4.selectbox("Card type", ["Credit", "Debit"])
            email = c5.selectbox("Email domain", [NOT_PROVIDED] + domains)
            device = c6.selectbox("Device type", [NOT_PROVIDED, "desktop", "mobile"])
            go_ = st.form_submit_button("Run check", type="primary")
        if go_:
            bill = pd.DataFrame([{
                "TransactionAmt": amt, "ProductCD": prod, "card4": card4, "card6": card6.lower(),
                "P_emaildomain": None if email == NOT_PROVIDED else email,
                "DeviceType": None if device == NOT_PROVIDED else device,
                "addr1": None, "TxnID": None, "TxnTime": None,
            }])
            set_bill_result(result_key, bill, name, client_type)

    else:
        sample = sample_bill()
        st.dataframe(sample, hide_index=True, width="stretch")
        if st.button("Run check", type="primary"):
            bill, *_ = normalize_bill(sample)
            set_bill_result(result_key, bill, name, client_type)

    res = st.session_state.get(result_key)
    if res is None or res.empty:
        return

    # ---- 檢測結果 ----
    st.divider()
    st.markdown("#### Results")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions checked", len(res))
    c2.metric("High risk", int((res["Risk Level"] == HIGH).sum()))
    c3.metric("Medium risk", int((res["Risk Level"] == MEDIUM).sum()))
    c4.metric("High-risk amount", f"${res.loc[res['Risk Level'] == HIGH, 'Amount (USD)'].sum():,.2f}")

    order = {HIGH: 0, MEDIUM: 1, LOW: 2}
    view = res.sort_values(["Risk Level", "_score"], key=lambda s: s.map(order) if s.name == "Risk Level" else -s)
    st.dataframe(view.drop(columns=["_score"]), hide_index=True, width="stretch",
                 column_config={
                     "Amount (USD)": st.column_config.NumberColumn(format="dollar"),
                     "High-Risk Share of Similar Txns": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                 })
    st.caption(f"kNN estimate · k = {KNN_K}")
    st.download_button("Download report (CSV)", view.drop(columns=["_score"]).to_csv(index=False).encode("utf-8-sig"),
                       file_name="statement_risk_report.csv", mime="text/csv")

    flagged = view[view["Risk Level"] != LOW]
    if flagged.empty:
        st.success("No high- or medium-risk transactions were found.")
        return
    with st.container(border=True):
        st.markdown("**Report unauthorized transactions**")
        labels = {int(r["No."]): f"Item {int(r['No.'])} · {r['Transaction Time'] or 'time not provided'} · "
                                 f"USD {r['Amount (USD)']:,.2f} · {r['Risk Level']}"
                  for _, r in flagged.iterrows()}
        with st.form("bill_report", clear_on_submit=True):
            picks = st.multiselect("Select transactions", list(labels), format_func=labels.get)
            detail = st.text_area("Details (optional)")
            contact = st.text_input("Contact phone (required)")
            send = st.form_submit_button("Submit report", type="primary")
        if send:
            if not picks or not contact.strip():
                st.error("Please select at least one transaction and enter a contact phone number.")
            else:
                for k in picks:
                    r = res[res["No."] == k].iloc[0]
                    ref = r["Transaction ID"] or f"Uploaded statement, item {k}"
                    add_report(name, ref, f"Statement check: {KIND_NOT_ME}",
                               (detail.strip() or "(none provided)") + f" · Transaction time {r['Transaction Time'] or 'not provided'}",
                               contact.strip(), amount=float(r["Amount (USD)"]), level=f"{r['Risk Level']} (kNN estimate)",
                               client_type=client_type)
                st.success(f"{len(picks)} report(s) submitted. Track progress under Case Status.")


# =========================================================
# 4-B. 商家專區（Business Banking，合作商家登入後）
# =========================================================
DEFAULT_MERCHANT_ACCOUNTS = {m[0]: f"{m[0]}2026" for m in MERCHANTS}   # 商家代號 → 預設密碼（可用 Secrets 的 [merchants] 覆蓋）
DECISIONS = ["Pending", "Accept", "Decline", "Escalate to bank"]


def get_merchant_accounts():
    try:
        return dict(st.secrets["merchants"])
    except Exception:
        return DEFAULT_MERCHANT_ACCOUNTS


@st.cache_resource
@st.cache_resource
def get_audit_store():
    """商家操作稽核紀錄（所有人共用；網站重啟後清空）"""
    return []


def log_event(merchant: str, user: str, action: str, target: str = "", detail: str = ""):
    get_audit_store().append({"Time": datetime.now(TIMEZONE).strftime("%Y-%m-%d %H:%M:%S"), "Merchant": merchant,
                              "User": user, "Action": action, "Target": target, "Detail": detail})


@st.cache_resource
def get_list_store():
    """商家的黑白名單：{商家: {"Block": [...], "Allow": [...]}}"""
    return {}


def merchant_lists(name: str) -> dict:
    return get_list_store().setdefault(name, {"Block": [], "Allow": []})


# 黑白名單可設定的欄位：名稱 → 從交易資料取出比對值的方法
def _region(v) -> str:
    return NOT_PROVIDED if pd.isna(v) else f"Region {int(v)}"


LIST_DIMENSIONS = {
    "Email domain": lambda t: t["P_emaildomain"].replace({UNKNOWN: NOT_PROVIDED}),
    "Card": lambda t: t["card4"] + " / " + t["card6"],
    "Billing region": lambda t: t["addr1"].map(_region),
    "Device": lambda t: t["DeviceInfo"].replace({UNKNOWN: NOT_PROVIDED}),
}


def list_status(name: str, t: pd.DataFrame) -> pd.Series:
    """每筆交易是否命中黑名單（Blocked）或白名單（Allowed）"""
    out = pd.Series("", index=t.index)
    lists = merchant_lists(name)
    for kind, label in (("Allow", "Allowed"), ("Block", "Blocked")):     # 黑名單優先
        for e in lists[kind]:
            out[LIST_DIMENSIONS[e["Type"]](t) == e["Value"]] = label
    return out


def get_decision_store():
    """商家對被標記交易的處理決定（所有人共用；網站重啟後清空）：{(商家, 交易編號): {...}}"""
    return {}


@st.cache_data
def merchant_txns(name: str) -> pd.DataFrame:
    return df[df["merchant"] == name].sort_values("Date", ascending=False)


@st.cache_data
def merchant_csv(name: str, levels: tuple) -> bytes:
    t = merchant_txns(name)
    t = t[t["level"].isin(levels)] if levels else t
    cols = ["TransactionID", "Date", "TransactionAmt", "card4", "card6", "P_emaildomain", "DeviceType", "risk_score", "level"]
    return t[cols].rename(columns=COL_NAMES).to_csv(index=False).encode("utf-8-sig")


def render_case_list(name: str, empty_msg: str):
    """列出某位顧客／商家的案件與進度（個人與商家共用）"""
    mine = [r for r in get_report_store() if r["Client"] == name]
    if not mine:
        st.info(empty_msg)
    step = {ST_PENDING: 1, ST_REVIEW: 2, ST_FRAUD: 3, ST_LEGIT: 3}
    for r in reversed(mine):
        with st.container(border=True):
            a, b = st.columns([2, 1])
            a.markdown(f"**Case {r['Case ID']}** · {r['Report Type']}")
            ref = r["Transaction ID"]
            a.caption(f"{'Transaction ' + ref if ref.isdigit() else ref} · Submitted {r['Submitted']}")
            b.markdown(f'<div style="text-align:right">{status_badge(r["Status"], customer_status(r))}</div>',
                       unsafe_allow_html=True)
            st.progress(step[r["Status"]] / 3, text="Received → Under review → Closed")
            if r["Replies"]:
                render_thread(r, staff=False)
        r["Seen"] = len(r["Replies"])          # 看過後，新回覆提示消失


def render_merchant_portal():
    mid = st.session_state.merchant
    m = MERCHANT_BY_ID[mid]
    name = m["name"]
    txns = merchant_txns(name)
    summ = merchant_summary()
    row = summ.loc[name]
    port_rate = summ["high"].sum() / summ["txns"].sum()
    decisions = get_decision_store()
    flagged = txns[txns["level"] == HIGH]
    n_pending = sum(decisions.get((name, int(t)), {}).get("Decision", "Pending") == "Pending"
                    for t in flagged["TransactionID"])

    page, signed_out = portal_sidebar(
        name, f"Merchant ID {mid.upper()}<br>{m['category']}",
        [("home", "Home"), ("overview", "Overview"),
         ("flagged", f"Flagged Transactions ({n_pending:,})" if n_pending else "Flagged Transactions"),
         ("all", "All Transactions"), ("batch", "Batch Risk Check"),
         ("cases", f"Case Status ({unread_replies(name)} new)" if unread_replies(name) else "Case Status"),
         ("velocity", "Velocity Monitor"), ("lists", "Block & Allow Lists"), ("audit", "Audit Log")],
        "nav_merchant", "A")
    if signed_out:
        log_event(name, mid.upper(), "Sign out", "Merchant portal")
        st.session_state.merchant = None
        st.session_state["bill_result_Merchant"] = None
        st.session_state.nav_merchant = "home"
        st.rerun()

    # ---- Home：品牌 Logo 首頁 ----
    if page == "home":
        home_splash_css()
        return

    # ---- Overview ----
    if page == "overview":
        page_title("Overview", f"{name} · {m['category']}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Transactions", f"{int(row['txns']):,}")
        c2.metric("Processed volume", money_short(row['volume']))
        c3.metric("High-risk rate", f"{row['high_rate']:.2%}",
                  delta=f"{(row['high_rate'] - port_rate) * 100:+.2f} pts vs. partner avg.", delta_color="inverse")
        c4.metric("Flagged amount", money_short(row['high_amt']))
        st.markdown("#### High-risk rate vs. partner average")
        render_weekly_compare(name)
        render_merchant_analytics(name, row["high_rate"])
        st.markdown("#### Weekly processed volume")
        w = weekly_high_rate(name)
        fig = px.bar(w, x="Date", y="volume", custom_data=["txns"])
        fig.update_traces(marker_color=BLUE, marker_cornerradius=4,
                          hovertemplate="Week of %{x|%Y-%m-%d}<br>$%{y:,.0f} · %{customdata[0]:,} transactions<extra></extra>")
        fig.update_yaxes(tickprefix="$", tickformat="~s", title=None)
        fig.update_xaxes(title=None)
        st.plotly_chart(style_fig(fig, height=300), width="stretch")

    # ---- Flagged Transactions：商家逐筆決定 ----
    if page == "flagged":
        page_title("Flagged Transactions", f"{len(flagged):,} flagged · {n_pending:,} awaiting decision")
        show = st.radio("Show", ["Awaiting decision", "All flagged"], horizontal=True, key="flag_show",
                        label_visibility="collapsed")
        view = flagged.assign(
            Decision=[decisions.get((name, int(t)), {}).get("Decision", "Pending") for t in flagged["TransactionID"]],
            Note=[decisions.get((name, int(t)), {}).get("Note", "") for t in flagged["TransactionID"]],
        )
        if show == "Awaiting decision":
            view = view[view["Decision"] == "Pending"]
        view = view.sort_values("risk_score", ascending=False).head(200)
        view = view.assign(List=list_status(name, view))
        st.caption("Top 200 by risk score")
        if view.empty:
            st.success("No flagged transactions awaiting decision.")
        else:
            table = pd.DataFrame({
                "Transaction ID": view["TransactionID"].astype(int),
                "Est. time": view["Date"].dt.strftime("%Y-%m-%d %H:%M"),
                "Amount (USD)": view["TransactionAmt"],
                "Card": view["card4"] + " / " + view["card6"],
                "Email domain": view["P_emaildomain"],
                "Device": view["DeviceType"].map(device_label),
                "Risk score": (view["risk_score"] * 100).round(1),
                "Decision": view["Decision"],
                "Note": view["Note"],
                "List": view["List"],
            })
            edited = st.data_editor(
                table, hide_index=True, width="stretch", key=f"flag_editor_{show}",
                disabled=[c for c in table.columns if c not in ("Decision", "Note")],
                column_config={
                    "Amount (USD)": st.column_config.NumberColumn(format="dollar"),
                    "Risk score": st.column_config.ProgressColumn(format="%.1f", min_value=0, max_value=100),
                    "Decision": st.column_config.SelectboxColumn(options=DECISIONS, required=True),
                    "Note": st.column_config.TextColumn(width="medium"),
                },
            )
            if st.button("Save decisions", type="primary"):
                changed = escalated = 0
                for _, r in edited.iterrows():
                    key = (name, int(r["Transaction ID"]))
                    old = decisions.get(key, {"Decision": "Pending", "Note": ""})
                    if r["Decision"] == old["Decision"] and r["Note"] == old["Note"]:
                        continue
                    decisions[key] = {"Decision": r["Decision"], "Note": r["Note"], "Updated": now_str()}
                    changed += 1
                    log_event(name, mid.upper(), "Decision", f"Transaction {int(r['Transaction ID'])}",
                              f"{old['Decision']} → {r['Decision']}" + (f" · Note: {r['Note']}" if r["Note"] else ""))
                    if r["Decision"] == "Escalate to bank" and old["Decision"] != "Escalate to bank":
                        add_report(name, int(r["Transaction ID"]), KIND_ESCALATE, r["Note"] or "(no note)",
                                   f"Merchant {mid.upper()}", client_type="Merchant")
                        escalated += 1
                        log_event(name, mid.upper(), "Escalate to bank", f"Transaction {int(r['Transaction ID'])}",
                                  "Case created for bank review")
                st.success(f"Saved {changed} decision(s)" + (f"; {escalated} escalated to {BANK_NAME}." if escalated else "."))
                st.rerun()

    # ---- All Transactions ----
    if page == "all":
        page_title("All Transactions")
        f1, f2 = st.columns([2, 1])
        levels = f1.multiselect("Risk level", [HIGH, MEDIUM, LOW], key="m_levels")
        search = f2.text_input("Search transaction ID", key="m_search")
        view = txns[txns["level"].isin(levels)] if levels else txns
        if search.strip().isdigit():
            view = view[view["TransactionID"] == int(search.strip())]
        st.caption(f"{len(view):,} transactions · latest 500 shown")
        show_table(view.head(500))
        if st.download_button("Export CSV", merchant_csv(name, tuple(levels)),
                              file_name=f"{mid}_transactions.csv", mime="text/csv"):
            log_event(name, mid.upper(), "Data export", "All Transactions",
                      f"CSV · filter: {', '.join(levels) if levels else 'all levels'}")

    # ---- Batch Risk Check：上傳一批交易（例如今天的訂單）做風險檢測 ----
    if page == "batch":
        page_title("Batch Risk Check")
        render_bill_check(name, client_type="Merchant")

    # ---- Case Status ----
    if page == "cases":
        page_title("Case Status")
        render_case_list(name, "No escalated cases.")

    if page == "velocity":
        page_title("Velocity Monitor")
        render_velocity(name, mid)

    if page == "lists":
        page_title("Block & Allow Lists")
        render_lists(name, mid, row["high_rate"])

    if page == "audit":
        page_title("Audit Log")
        render_audit(name, mid)


# ---------------------------------------------------------
# Velocity Monitor：異常流量偵測
# 以每小時為單位，和「過去 7 天同一時段的中位數」比較：
#   Volume spike       交易量暴增
#   Small-ticket burst 小額交易（該商家金額最低 10%）暴增，常見於盜刷前的測卡
#   High-risk cluster  高風險交易集中出現（遠高於該商家平均）
# ---------------------------------------------------------
SENSITIVITY = {"Low": 4.0, "Medium": 3.0, "High": 2.0}


@st.cache_data
def small_ticket_cut(name: str) -> float:
    """小額交易的門檻：該商家交易金額最低的 10%"""
    return float(df.loc[df["merchant"] == name, "TransactionAmt"].quantile(0.10))


@st.cache_data
def merchant_hourly(name: str) -> pd.DataFrame:
    t = df[df["merchant"] == name]
    small_cut = small_ticket_cut(name)
    h = (t.assign(is_high=t["level"] == HIGH, is_small=t["TransactionAmt"] <= small_cut)
         .set_index("Date").resample("h")
         .agg(n=("TransactionID", "size"), n_high=("is_high", "sum"), n_small=("is_small", "sum"),
              amount=("TransactionAmt", "sum")))
    hod = h.index.hour
    for col, base in (("n", "base"), ("n_small", "base_small")):
        h[base] = h.groupby(hod)[col].transform(lambda x: x.shift(1).rolling(7, min_periods=5).median())
    return h.reset_index()


@st.cache_data
def velocity_alerts(name: str, mult: float) -> pd.DataFrame:
    h = merchant_hourly(name).copy()
    rate = h["n_high"].sum() / h["n"].sum()
    min_n = max(5, int(np.ceil(h["n"].median() * 2)))
    spike = (h["n"] >= mult * h["base"].clip(lower=2)) & (h["n"] >= min_n)
    small = (h["n_small"] >= mult * h["base_small"].clip(lower=2)) & (h["n_small"] >= 6) & (h["n_small"] >= 0.3 * h["n"])
    cluster = (h["n_high"] >= 3) & (h["n_high"] >= mult * rate * h["n"])
    h["signals"] = [" · ".join(n for n, f in (("Volume spike", a), ("Small-ticket burst", b), ("High-risk cluster", c)) if f)
                    for a, b, c in zip(spike, small, cluster)]
    h["severity"] = np.where(cluster | (spike.astype(int) + small.astype(int) >= 2), "High", "Medium")
    h["is_alert"] = h["signals"] != ""
    return h


def render_velocity(name: str, mid: str):
    c1, c2 = st.columns([1, 1])
    with c1:
        period = st.segmented_control("Period", ["7 days", "30 days", "90 days"], default="30 days", key="vel_period")
    with c2:
        sens = st.segmented_control("Sensitivity", list(SENSITIVITY), default="Medium", key="vel_sens",
                                    on_change=lambda: log_event(name, mid.upper(), "Setting changed", "Velocity sensitivity",
                                                                str(st.session_state.get("vel_sens"))))
    period, sens = period or "30 days", sens or "Medium"
    h = velocity_alerts(name, SENSITIVITY[sens])
    end = h["Date"].max()
    h = h[h["Date"] > end - pd.Timedelta(days=int(period.split()[0]))]
    alerts = h[h["is_alert"]]

    normal = h[~h["is_alert"]]
    r_alert = alerts["n_high"].sum() / max(alerts["n"].sum(), 1)
    r_norm = normal["n_high"].sum() / max(normal["n"].sum(), 1)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Alerts", f"{len(alerts):,}")
    k2.metric("High severity", f"{(alerts['severity'] == 'High').sum():,}")
    k3.metric("Peak hourly volume", f"{int(h['n'].max()):,}")
    k4.metric("High-risk rate · alert hours", f"{r_alert:.2%}" if len(alerts) else "—",
              delta=f"{(r_alert - r_norm) * 100:+.2f} pts vs. normal hours" if len(alerts) else None, delta_color="inverse")

    st.markdown("#### Hourly transaction volume")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["Date"], y=h["base"], name="Expected (7-day median, same hour)", mode="lines",
                             line=dict(color="#8A94A6", width=1.5, dash="dot"),
                             hovertemplate="%{x|%Y-%m-%d %H:00}<br>Expected %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=h["Date"], y=h["n"], name="Actual", mode="lines", line=dict(color=BLUE, width=1.5),
                             hovertemplate="%{x|%Y-%m-%d %H:00}<br>%{y:,} transactions<extra></extra>"))
    fig.add_trace(go.Scatter(x=alerts["Date"], y=alerts["n"], name="Alert", mode="markers",
                             marker=dict(color=SERIES_COLORS[1], size=9, line=dict(color="white", width=2)),
                             customdata=alerts[["signals"]],
                             hovertemplate="%{x|%Y-%m-%d %H:00}<br>%{y:,} transactions<br>%{customdata[0]}<extra></extra>"))
    fig = style_fig(fig, height=340)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.12, x=0, title=None))
    fig.update_yaxes(title=None, rangemode="tozero")
    fig.update_xaxes(title=None)
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Alerts")
    if alerts.empty:
        st.success("No alerts in this period.")
        return
    small_cut = small_ticket_cut(name)
    table = pd.DataFrame({
        "Hour": alerts["Date"].dt.strftime("%Y-%m-%d %H:00"),
        "Severity": alerts["severity"],
        "Signals": alerts["signals"],
        "Transactions": alerts["n"].astype(int),
        "Expected": alerts["base"].round(0),
        "Volume × expected": (alerts["n"] / alerts["base"].clip(lower=1)).round(1),
        "High-risk": alerts["n_high"].astype(int),
        f"Small-ticket (≤ ${small_cut:,.2f})": alerts["n_small"].astype(int),
        "Amount (USD)": alerts["amount"],
    }).iloc[::-1].reset_index(drop=True)
    sel = st.dataframe(table, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                       key=f"vel_table_{period}_{sens}", column_config={
                           "Amount (USD)": st.column_config.NumberColumn(format="dollar"),
                           "Expected": st.column_config.NumberColumn(format="%d"),
                       })
    rows = sel.selection.rows if sel and sel.selection else []
    if rows:
        start = pd.Timestamp(table.loc[rows[0], "Hour"])
        t = merchant_txns(name)
        t = t[(t["Date"] >= start) & (t["Date"] < start + pd.Timedelta(hours=1))]
        st.markdown(f"#### Transactions · {table.loc[rows[0], 'Hour']}")
        show_table(t.sort_values("risk_score", ascending=False))


# ---------------------------------------------------------
# Block & Allow Lists：黑白名單
# ---------------------------------------------------------
@st.cache_data
def merchant_dim_stats(name: str, dim: str) -> pd.DataFrame:
    t = df[df["merchant"] == name]
    g = (pd.DataFrame({"Value": LIST_DIMENSIONS[dim](t).to_numpy(), "is_high": (t["level"] == HIGH).to_numpy()})
         .groupby("Value").agg(n=("is_high", "size"), n_high=("is_high", "sum")).reset_index())
    g["rate"] = g["n_high"] / g["n"]
    return g.sort_values("n", ascending=False)


def render_lists(name: str, mid: str, avg_rate: float):
    lists = merchant_lists(name)
    t = merchant_txns(name)
    status = list_status(name, t)

    blocked, allowed = t[status == "Blocked"], t[status == "Allowed"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Block rules", len(lists["Block"]))
    k2.metric("Blocked transactions", f"{len(blocked):,}", help="Historical transactions that match the block list.")
    k3.metric("Low-risk among blocked", f"{(blocked['level'] == LOW).sum():,}",
              help="Transactions the model rates low risk that the block list would still decline.")
    k4.metric("Flagged among allowed", f"{(allowed['level'] == HIGH).sum():,}",
              help="High-risk transactions that the allow list would let through.")

    st.markdown("#### Add a rule")
    with st.container(border=True):
        a, b, c = st.columns([1, 1, 2])
        kind = a.segmented_control("List", ["Block", "Allow"], default="Block", key="list_kind") or "Block"
        dim = b.selectbox("Type", list(LIST_DIMENSIONS), key="list_dim")
        stats = merchant_dim_stats(name, dim).head(300)
        lookup = stats.set_index("Value")
        value = c.selectbox("Value", stats["Value"], key=f"list_val_{dim}",
                            format_func=lambda v: f"{v}  ·  {int(lookup.loc[v, 'n']):,} txns  ·  "
                                                  f"{lookup.loc[v, 'rate']:.1%} high-risk")
        reason = st.text_input("Reason", key="list_reason", placeholder="e.g., repeated chargebacks from this domain")
        if st.button(f"Add to {kind.lower()} list", type="primary"):
            other = "Allow" if kind == "Block" else "Block"
            if any(e["Type"] == dim and e["Value"] == value for e in lists[kind]):
                st.warning("This rule already exists.")
            elif any(e["Type"] == dim and e["Value"] == value for e in lists[other]):
                st.error(f"{value} is on the {other.lower()} list. Remove it there first.")
            else:
                lists[kind].append({"Type": dim, "Value": value, "Reason": reason.strip(), "Added": now_str(),
                                    "By": mid.upper()})
                log_event(name, mid.upper(), f"{kind} list: add", f"{dim}: {value}", reason.strip())
                st.rerun()

    for kind in ("Block", "Allow"):
        with st.container():
            st.markdown(f"#### {kind} list")
            entries = lists[kind]
            if not entries:
                st.caption("No rules.")
                continue
            tbl = pd.DataFrame(entries)
            m = [int((LIST_DIMENSIONS[e["Type"]](t) == e["Value"]).sum()) for e in entries]
            tbl.insert(2, "Matches", m)
            sel = st.dataframe(tbl, hide_index=True, width="stretch", on_select="rerun", selection_mode="multi-row",
                               key=f"list_tbl_{kind}_{len(entries)}")
            rows = sel.selection.rows if sel and sel.selection else []
            if st.button("Remove selected", key=f"rm_{kind}", disabled=not rows):
                for i in sorted(rows, reverse=True):
                    e = entries.pop(i)
                    log_event(name, mid.upper(), f"{kind} list: remove", f"{e['Type']}: {e['Value']}")
                st.rerun()

    st.markdown("#### Suggested blocks")
    sug = []
    for dim in LIST_DIMENSIONS:
        g = merchant_dim_stats(name, dim)
        g = g[(g["n"] >= 30) & (g["rate"] >= max(3 * avg_rate, 0.10)) & (g["Value"] != NOT_PROVIDED)]
        sug.append(g.assign(Type=dim))
    sug = pd.concat(sug)
    listed = {(e["Type"], e["Value"]) for k in ("Block", "Allow") for e in lists[k]}
    sug = sug[pd.Series([(ty, v) not in listed for ty, v in zip(sug["Type"], sug["Value"])], index=sug.index, dtype=bool)]
    sug = sug.sort_values("n_high", ascending=False).head(10)
    if sug.empty:
        st.caption("No segment stands out against your average high-risk rate.")
        return
    stbl = pd.DataFrame({"Type": sug["Type"], "Value": sug["Value"], "Transactions": sug["n"].astype(int),
                         "High-risk": sug["n_high"].astype(int), "High-risk rate": sug["rate"],
                         "vs. your average": (sug["rate"] / max(avg_rate, 1e-9)).round(1).astype(str) + "×"}).reset_index(drop=True)
    sel = st.dataframe(stbl, hide_index=True, width="stretch", on_select="rerun", selection_mode="multi-row",
                       key=f"sug_tbl_{len(listed)}", column_config={
                           "High-risk rate": st.column_config.NumberColumn(format="percent")})
    rows = sel.selection.rows if sel and sel.selection else []
    if st.button("Block selected", disabled=not rows, key="sug_block"):
        for i in rows:
            r = stbl.loc[i]
            lists["Block"].append({"Type": r["Type"], "Value": r["Value"], "Reason": "Suggested by Aegis",
                                   "Added": now_str(), "By": mid.upper()})
            log_event(name, mid.upper(), "Block list: add", f"{r['Type']}: {r['Value']}", "Suggested by Aegis")
        st.rerun()


# ---------------------------------------------------------
# Audit Log：操作稽核紀錄
# ---------------------------------------------------------
def render_audit(name: str, mid: str):
    events = [e for e in get_audit_store() if e["Merchant"] == name]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Events", f"{len(events):,}")
    k2.metric("Sign-ins", sum(e["Action"] == "Sign in" for e in events))
    k3.metric("Failed sign-ins", sum(e["Action"] == "Sign-in failed" for e in events))
    k4.metric("Decisions", sum(e["Action"] == "Decision" for e in events))
    if not events:
        st.caption("No events.")
        return
    log = pd.DataFrame(events).drop(columns="Merchant").iloc[::-1].reset_index(drop=True)
    f1, f2 = st.columns([2, 1])
    acts = f1.multiselect("Action", sorted(log["Action"].unique()), key="audit_actions")
    q = f2.text_input("Search", key="audit_q", placeholder="Transaction ID, user, value…")
    view = log[log["Action"].isin(acts)] if acts else log
    if q.strip():
        view = view[view.apply(lambda r: q.strip().lower() in " ".join(map(str, r.values)).lower(), axis=1)]
    st.dataframe(view, hide_index=True, width="stretch", column_config={
        "Detail": st.column_config.TextColumn(width="large")})
    if st.download_button("Export audit log (CSV)", view.to_csv(index=False).encode("utf-8-sig"),
                          file_name=f"{mid}_audit_log.csv", mime="text/csv"):
        log_event(name, mid.upper(), "Data export", "Audit log", f"CSV · {len(view):,} event(s)")


def render_front():
    if st.session_state.get("merchant"):
        render_merchant_portal()
    elif st.session_state.get("customer"):
        render_customer_portal()
    else:
        render_customer_landing()


# =========================================================
# 5. 決定要顯示哪一頁（前台／登入頁／後台）
# =========================================================
inject_css()

if "page" not in st.session_state:
    st.session_state.page = "front"
    st.session_state.user = None
    st.session_state.customer = None
    st.session_state.merchant = None
    st.session_state.reporting = None

if st.session_state.page == "back" and st.session_state.user:
    render_backend()
elif st.session_state.page == "login":
    render_login()
else:
    render_front()
