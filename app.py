# -*- coding: utf-8 -*-
"""
نظام الحضور والانصراف الذكي بالتعرف على الوجه — تطبيق ويب متكامل مبني بـ Streamlit.
يدعم:
1. لوحة إحصائيات تفاعلية شاملة (Dashboard).
2. التعرف على الوجوه وتسجيل الحضور عبر (كاميرا المتصفح + البث المباشر لكاميرا السيرفر OpenCV + رفع الصور).
3. سجل الحضور مع البحث والفلترة بالتاريخ والتصدير إلى CSV وExcel.
4. إدارة الأشخاص المسجلين (إضافة شخص بالرفع أو الكاميرا، عرض المعرض، الحذف).
5. نظام تسجيل دخول للمشرف (Admin Login) لحماية الإعدادات وإدارة البيانات.
"""

import io
import time
from datetime import date, datetime, timedelta
from typing import List, Tuple

import os

import cv2
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import database
from face_engine import FaceEngine, decode_image_bytes, load_image_unicode, open_camera

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="نظام الحضور الذكي بالوجه",
    page_icon=":material/face:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# RTL & Modern UI Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');

    html, body, [class*="css"], .stMarkdown, .stText, button, input, select, textarea {
        font-family: 'Cairo', sans-serif !important;
    }

    .main .block-container {
        direction: rtl;
        text-align: right;
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }

    section[data-testid="stSidebar"] > div {
        direction: rtl;
        text-align: right;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #134E4A 0%, #0D9488 60%, #0891B2 100%);
        color: #FFFFFF;
        padding: 1.4rem 1.8rem;
        border-radius: 16px;
        margin-bottom: 1.4rem;
        box-shadow: 0 8px 24px rgba(13, 148, 136, 0.25);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 800;
        color: #FFFFFF !important;
    }
    .hero-banner p {
        margin: 0.35rem 0 0 0;
        font-size: 0.98rem;
        opacity: 0.92;
        color: #CCFBF1 !important;
    }

    /* KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-right: 5px solid #0D9488;
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.8rem;
    }
    .kpi-card.green { border-right-color: #16A34A; }
    .kpi-card.amber { border-right-color: #D97706; }
    .kpi-card.purple { border-right-color: #7C3AED; }

    .kpi-title {
        font-size: 0.9rem;
        color: #64748B;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.85rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #94A3B8;
        margin-top: 0.2rem;
    }

    /* Status Badges */
    .badge {
        display: inline-block;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 700;
        margin: 0.2rem;
    }
    .badge-present {
        background: #DCFCE7;
        color: #166534;
        border: 1px solid #86EFAC;
    }
    .badge-absent {
        background: #FEF3C7;
        color: #92400E;
        border: 1px solid #FDE68A;
    }
    .badge-admin {
        background: #CCFBF1;
        color: #115E59;
        border: 1px solid #5EEAD4;
    }
    .badge-guest {
        background: #F1F5F9;
        color: #475569;
        border: 1px solid #CBD5E1;
    }

    /* Section Card */
    .section-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }

    /* Page background and cards */
    .stApp { background: #F0FDFA; }
    .kpi-card, .section-box {
        transition: transform .15s ease, box-shadow .15s ease;
        border-color: #CCE7E3;
    }
    .kpi-card:hover { transform: translateY(-2px); box-shadow: 0 8px 20px rgba(15, 118, 110, 0.12); }
    h1, h2, h3 { color: #134E4A; letter-spacing: -0.01em; }

    /* Dark teal sidebar */
    section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0F2F2D 0%, #134E4A 100%); }
    section[data-testid="stSidebar"] *:not(button):not(input):not(code) { color: #E6FFFA; }
    section[data-testid="stSidebar"] hr { border-color: rgba(204, 251, 241, 0.2); }
    section[data-testid="stSidebar"] .badge-admin { background: #CCFBF1; color: #115E59 !important; }
    section[data-testid="stSidebar"] .badge-guest { background: #E2E8F0; color: #334155 !important; }
    section[data-testid="stSidebar"] button {
        border-radius: 10px; background: rgba(204, 251, 241, 0.12);
        border: 1px solid rgba(204, 251, 241, 0.35);
    }
    section[data-testid="stSidebar"] button * { color: #E6FFFA !important; }
    div[data-testid="stAlert"] { border-radius: 12px; }

    /* Buttons */
    .stButton > button[kind="primary"], .stDownloadButton > button {
        border-radius: 10px; font-weight: 700;
    }
    .stButton > button, .stDownloadButton > button { border-radius: 10px; }

    /* Sidebar tidy-up */
    section[data-testid="stSidebar"] h2 { font-size: 1.35rem; margin-bottom: 0.1rem; }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { opacity: 0.8; }
    section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.15rem; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        padding: 0.45rem 0.7rem; border-radius: 10px; width: 100%;
        transition: background .15s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: rgba(204, 251, 241, 0.10); }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: rgba(204, 251, 241, 0.20); font-weight: 700;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }
    .side-summary { display: flex; flex-direction: column; gap: 0.45rem; }
    .side-summary div {
        display: flex; justify-content: space-between; align-items: center;
        padding: 0.5rem 0.75rem; border-radius: 10px;
        background: rgba(204, 251, 241, 0.10); font-size: 0.92rem;
    }
    .side-summary b { font-weight: 800; direction: ltr; }
    section[data-testid="stSidebar"] details { border-radius: 10px; border-color: rgba(204, 251, 241, 0.3); }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Public demo mode (set DEMO_MODE=1 in the environment or Streamlit secrets)
# ---------------------------------------------------------------------------
DEMO_MODE = os.environ.get("DEMO_MODE", "").strip().lower() in ("1", "true", "yes")

if DEMO_MODE:
    st.markdown(
        '<div class="section-box" style="border-right:5px solid #D97706; direction:rtl; text-align:right;">'
        "<b>نسخة تجريبية عامة / Public demo.</b> "
        "الصور تُعالج في الذاكرة فقط ولا تُحفظ. إضافة وحذف الأشخاص معطّلة. "
        "Photos are processed in memory and are not stored. Adding and deleting people is disabled."
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Initialization & Caching
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="جاري تحميل محرك الذكاء الاصطناعي للتعرف على الوجوه...")
def get_face_engine() -> FaceEngine:
    return FaceEngine()


@st.cache_resource
def setup_database() -> bool:
    database.init_db()
    return True


setup_database()
engine = get_face_engine()

if "is_admin" not in st.session_state:
    st.session_state.is_admin = False
if "admin_username" not in st.session_state:
    st.session_state.admin_username = ""
if "server_cam_running" not in st.session_state:
    st.session_state.server_cam_running = False
if "session_marked_log" not in st.session_state:
    st.session_state.session_marked_log = []


SOURCE_LABELS = {
    "browser_cam": "كاميرا المتصفح",
    "server_cam": "كاميرا السيرفر",
    "image_upload": "رفع صورة",
    "manual": "تسجيل يدوي",
    "csv_import": "مستورد من CSV",
    "camera": "الكاميرا",
}


# ---------------------------------------------------------------------------
# Helper Components
# ---------------------------------------------------------------------------
def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_inline_admin_gate(feature_label: str) -> bool:
    """Display an inline admin login card when a protected section is accessed by a visitor."""
    if st.session_state.is_admin:
        return True

    st.warning(f"قسم **{feature_label}** متاح للمشرفين فقط. قم بتسجيل الدخول للمتابعة.")
    with st.container(border=True):
        st.subheader("تسجيل دخول المشرف")
        col1, col2 = st.columns(2)
        with col1:
            u_in = st.text_input("اسم المستخدم", key=f"inline_user_{feature_label}")
        with col2:
            p_in = st.text_input(
                "كلمة المرور", type="password", key=f"inline_pass_{feature_label}"
            )
        if st.button("دخول المشرف", type="primary", key=f"inline_btn_{feature_label}"):
            if database.verify_admin(u_in, p_in):
                st.session_state.is_admin = True
                st.session_state.admin_username = u_in.strip()
                st.success("تم تسجيل الدخول بنجاح!")
                st.rerun()
            else:
                st.error("اسم المستخدم أو كلمة المرور غير صحيحة.")
    return False


def process_and_display_image(
    bgr_img,
    threshold: float,
    auto_mark: bool,
    source_tag: str,
) -> None:
    """Run face recognition on a single BGR image, mark attendance if enabled, and show results."""
    annotated_bgr, detections = engine.recognize_frame(
        bgr_img, similarity_threshold=threshold, draw_annotations=True
    )
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    col_img, col_info = st.columns([3, 2])
    with col_img:
        st.image(annotated_rgb, caption="نتيجة الفحص والتعرف", width="stretch")

    with col_info:
        st.markdown("#### نتائج التحليل")
        if not detections:
            st.warning("لم يتم اكتشاف أي وجه في الصورة. تأكد من وضوح الإضاءة ومواجهة الكاميرا.")
            return

        st.info(f"تم اكتشاف **{len(detections)}** وجه في الصورة.")
        for idx, det in enumerate(detections, start=1):
            name = det["name"]
            conf = det["confidence_pct"]
            if name == "Unknown":
                st.error(f"**الوجه #{idx}:** غير مسجل (Unknown) — أقرب تطابق: {conf:.1f}%")
            else:
                if auto_mark:
                    newly_marked, msg = database.mark_attendance(
                        name=name,
                        confidence=det["similarity"],
                        source=source_tag,
                    )
                    if newly_marked:
                        st.success(f"**{name}** ({conf:.1f}%) — {msg}")
                    else:
                        st.info(f"**{name}** ({conf:.1f}%) — {msg}")
                else:
                    st.success(f"تم التعرف على: **{name}** (نسبة التطابق: {conf:.1f}%)")


# ---------------------------------------------------------------------------
# Sidebar Navigation & Quick Status
# ---------------------------------------------------------------------------
registered_people = engine.get_registered_people()
registered_names = [p["name"] for p in registered_people]
today_stats = database.get_today_stats(registered_names)

with st.sidebar:
    st.markdown("## نظام الحضور الذكي")
    st.caption("تطبيق ويب للتعرف على الوجوه وإدارة الحضور")

    if st.session_state.is_admin:
        st.markdown(
            f'<span class="badge badge-admin">مشرف: {st.session_state.admin_username}</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="badge badge-guest">وضع العرض / التسجيل</span>',
            unsafe_allow_html=True,
        )

    st.divider()

    PAGES = [
        "لوحة الإحصائيات",
        "التعرف وتسجيل الحضور",
        "سجل الحضور والانصراف",
        "إدارة الأشخاص المسجلين",
        "إعدادات المشرف والنظام",
    ]
    selected_page = st.radio("القائمة الرئيسية", PAGES, index=0)

    # Stop server OpenCV stream automatically if user navigates away
    if selected_page != "التعرف وتسجيل الحضور" and st.session_state.server_cam_running:
        st.session_state.server_cam_running = False

    st.divider()
    st.markdown("##### ملخص اليوم")
    st.markdown(
        f'''
        <div class="side-summary">
          <div><span>التاريخ</span><b>{today_stats['today']}</b></div>
          <div><span>المسجلون</span><b>{today_stats['total_registered']}</b></div>
          <div><span>حضور اليوم</span><b>{today_stats['present_count']} ({today_stats['attendance_rate']}%)</b></div>
        </div>
        ''',
        unsafe_allow_html=True,
    )

    st.divider()
    if not st.session_state.is_admin:
        with st.expander("دخول المشرف (Admin)"):
            sb_user = st.text_input("اسم المستخدم", key="sb_admin_user")
            sb_pass = st.text_input("كلمة المرور", type="password", key="sb_admin_pass")
            if st.button("تسجيل الدخول", width="stretch", type="primary", key="sb_login_btn"):
                if database.verify_admin(sb_user, sb_pass):
                    st.session_state.is_admin = True
                    st.session_state.admin_username = sb_user.strip()
                    st.rerun()
                else:
                    st.error("بيانات الدخول غير صحيحة.")
    else:
        if st.button("تسجيل الخروج", width="stretch"):
            st.session_state.is_admin = False
            st.session_state.admin_username = ""
            st.rerun()


# ===========================================================================
# PAGE 1: DASHBOARD (لوحة الإحصائيات)
# ===========================================================================
if selected_page == "لوحة الإحصائيات":
    render_hero(
        "لوحة الإحصائيات والمتابعة اليومية",
        "نظرة شاملة على حضور اليوم، معدلات الالتزام، وتوزيع السجلات في النظام",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">إجمالي الأشخاص المسجلين</div>
                <div class="kpi-value">{today_stats['total_registered']}</div>
                <div class="kpi-sub">بإجمالي {len(engine.known_names)} صورة مرجعية</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card green">
                <div class="kpi-title">الحاضرون اليوم</div>
                <div class="kpi-value">{today_stats['present_count']}</div>
                <div class="kpi-sub">بتاريخ {today_stats['today']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card amber">
                <div class="kpi-title">الغائبون اليوم</div>
                <div class="kpi-value">{today_stats['absent_count']}</div>
                <div class="kpi-sub">لم يسجلوا حضورهم بعد</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="kpi-card purple">
                <div class="kpi-title">نسبة الحضور اليوم</div>
                <div class="kpi-value">{today_stats['attendance_rate']}%</div>
                <div class="kpi-sub">من إجمالي المسجلين بالنظام</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_present, col_absent = st.columns([3, 2])
    with col_present:
        with st.container(border=True):
            st.subheader("قائمة الحاضرين اليوم")
            if today_stats["present_records"]:
                present_df = pd.DataFrame(today_stats["present_records"])
                present_df["المصدر"] = present_df["source"].map(
                    lambda s: SOURCE_LABELS.get(s, s or "—")
                )
                present_df["نسبة التطابق"] = present_df["confidence"].map(
                    lambda c: f"{c * 100:.1f}%" if pd.notna(c) and c is not None else "—"
                )
                display_today = present_df[["name", "time", "نسبة التطابق", "المصدر"]].rename(
                    columns={"name": "الاسم", "time": "وقت الحضور"}
                )
                st.dataframe(display_today, width="stretch", hide_index=True)
            else:
                st.info(
                    "لم يتم تسجيل أي حضور اليوم حتى الآن. انتقل إلى صفحة **التعرف وتسجيل الحضور** للبدء."
                )

    with col_absent:
        with st.container(border=True):
            st.subheader("لم يسجلوا الحضور اليوم")
            if not registered_names:
                st.warning("لا يوجد أشخاص مسجلون حالياً.")
            elif not today_stats["absent_names"]:
                st.success("جميع الأشخاص المسجلين حاضرون اليوم!")
            else:
                badges_html = "".join(
                    f'<span class="badge badge-absent">{nm}</span>'
                    for nm in today_stats["absent_names"]
                )
                st.markdown(badges_html, unsafe_allow_html=True)

    # Charts Section
    all_df = database.get_attendance_df()
    ch1, ch2 = st.columns([3, 2])

    with ch1:
        with st.container(border=True):
            st.subheader("تطور الحضور اليومي")
            if not all_df.empty:
                daily_counts = (
                    all_df.groupby("Date", as_index=False)["Name"]
                    .count()
                    .rename(columns={"Date": "التاريخ", "Name": "عدد الحاضرين"})
                    .sort_values("التاريخ")
                )
                fig_daily = px.bar(
                    daily_counts,
                    x="التاريخ",
                    y="عدد الحاضرين",
                    text="عدد الحاضرين",
                    color_discrete_sequence=["#0D9488"],
                )
                fig_daily.update_traces(textposition="outside")
                fig_daily.update_layout(
                    margin=dict(l=20, r=20, t=20, b=20),
                    height=320,
                    xaxis_title="التاريخ",
                    yaxis_title="عدد الحاضرين",
                )
                st.plotly_chart(fig_daily, width="stretch")
            else:
                st.caption("لا توجد سجلات كافية لعرض الرسم البياني.")

    with ch2:
        with st.container(border=True):
            st.subheader("توزيع الحضور اليوم")
            if today_stats["total_registered"] > 0:
                fig_pie = go.Figure(
                    data=[
                        go.Pie(
                            labels=["حاضرون اليوم", "غائبون اليوم"],
                            values=[
                                max(today_stats["total_registered"] - today_stats["absent_count"], 0),
                                today_stats["absent_count"],
                            ],
                            hole=0.58,
                            marker=dict(colors=["#0D9488", "#F59E0B"]),
                        )
                    ]
                )
                fig_pie.update_layout(
                    margin=dict(l=20, r=20, t=20, b=20),
                    height=320,
                    legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
                )
                st.plotly_chart(fig_pie, width="stretch")
            else:
                st.caption("أضف أشخاصاً لعرض نسبة الحضور.")

    if not all_df.empty:
        with st.container(border=True):
            st.subheader("إجمالي أيام الحضور لكل شخص")
            person_counts = (
                all_df.groupby("Name", as_index=False)["Date"]
                .nunique()
                .rename(columns={"Name": "الاسم", "Date": "إجمالي أيام الحضور"})
                .sort_values("إجمالي أيام الحضور", ascending=True)
            )
            fig_people = px.bar(
                person_counts,
                x="إجمالي أيام الحضور",
                y="الاسم",
                orientation="h",
                text="إجمالي أيام الحضور",
                color_discrete_sequence=["#0891B2"],
            )
            fig_people.update_layout(
                margin=dict(l=20, r=20, t=10, b=20),
                height=max(240, len(person_counts) * 55),
            )
            st.plotly_chart(fig_people, width="stretch")


# ===========================================================================
# PAGE 2: RECOGNITION & ATTENDANCE (التعرف وتسجيل الحضور)
# ===========================================================================
elif selected_page == "التعرف وتسجيل الحضور":
    render_hero(
        "التعرف على الوجوه وتسجيل الحضور",
        "اختر الطريقة الأنسب لك: كاميرا المتصفح لأي جهاز أو موبايل، البث الحي لكاميرا السيرفر، أو رفع صور",
    )

    with st.container(border=True):
        ctrl1, ctrl2, ctrl3 = st.columns([2, 1, 1])
        with ctrl1:
            mode = st.radio(
                "مصدر الالتقاط:",
                [
                    "كاميرا المتصفح (أي جهاز / موبايل)",
                    "البث المباشر لكاميرا السيرفر (OpenCV)",
                    "رفع صورة أو مجموعة صور",
                ],
                horizontal=False,
            )
        with ctrl2:
            auto_mark = st.toggle(
                "تسجيل الحضور تلقائياً",
                value=True,
                help="عند التفعيل يتم حفظ الحضور في قاعدة البيانات وملف CSV فور التعرف على الوجه.",
            )
        with ctrl3:
            threshold = st.slider(
                "حساسية المطابقة",
                min_value=0.25,
                max_value=0.65,
                value=FaceEngine.DEFAULT_SIMILARITY_THRESHOLD,
                step=0.01,
                help="القيمة الافتراضية 0.38 متوازنة. رفع القيمة يجعل المطابقة أكثر صرامة.",
            )

    # Stop server stream if user switched sub-mode
    if mode != "البث المباشر لكاميرا السيرفر (OpenCV)" and st.session_state.server_cam_running:
        st.session_state.server_cam_running = False

    # --- MODE 1: BROWSER CAMERA ---
    if mode == "كاميرا المتصفح (أي جهاز / موبايل)":
        with st.container(border=True):
            st.subheader("الالتقاط عبر كاميرا المتصفح")
            st.caption(
                "اسمح للمتصفح باستخدام الكاميرا ثم اضغط على زر الالتقاط ليتم التعرف وتسجيل الحضور فوراً."
            )
            cam_shot = st.camera_input("التقط صورة للوجه")
            if cam_shot is not None:
                bgr_img = decode_image_bytes(cam_shot.getvalue())
                if bgr_img is not None:
                    process_and_display_image(
                        bgr_img,
                        threshold=threshold,
                        auto_mark=auto_mark,
                        source_tag="browser_cam",
                    )
                else:
                    st.error("تعذر قراءة الصورة الملتقطة.")

    # --- MODE 2: LIVE SERVER CAMERA (OpenCV) ---
    elif mode == "البث المباشر لكاميرا السيرفر (OpenCV)":
        with st.container(border=True):
            st.subheader("البث المباشر من الكاميرا المتصلة بالسيرفر")
            st.caption(
                "يفتح الكاميرا المتصلة مباشرة بالجهاز المشغّل للسيرفر ويعالج الفيديو لحظياً لتسجيل الحضور تلقائياً."
            )

            sc1, sc2, sc3 = st.columns([1, 1, 2])
            with sc1:
                cam_index = st.selectbox("رقم الكاميرا (Camera Index)", [0, 1, 2], index=0)
            with sc2:
                st.write("")
                if not st.session_state.server_cam_running:
                    if st.button("▶بدء البث المباشر", type="primary", width="stretch"):
                        st.session_state.server_cam_running = True
                        st.rerun()
                else:
                    if st.button("إيقاف البث", type="secondary", width="stretch"):
                        st.session_state.server_cam_running = False
                        st.rerun()

            video_col, live_log_col = st.columns([3, 2])
            frame_slot = video_col.empty()
            fps_slot = video_col.empty()
            status_slot = live_log_col.empty()

            if st.session_state.server_cam_running:
                cap = open_camera(int(cam_index))
                if not cap.isOpened():
                    st.session_state.server_cam_running = False
                    st.error(
                        f"تعذر فتح كاميرا السيرفر رقم ({cam_index}). تأكد من توصيل كاميرا بالجهاز أو استخدم **كاميرا المتصفح** أو **رفع صورة**."
                    )
                else:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
                    seen_today_cache = set()
                    try:
                        prev_time = time.time()
                        while st.session_state.server_cam_running:
                            ret, frame = cap.read()
                            if not ret or frame is None:
                                st.warning("تعذر قراءة الإطار من الكاميرا. تم إيقاف البث.")
                                st.session_state.server_cam_running = False
                                break

                            annotated_bgr, detections = engine.recognize_frame(
                                frame,
                                similarity_threshold=threshold,
                                draw_annotations=True,
                            )

                            for det in detections:
                                nm = det["name"]
                                if nm != "Unknown" and auto_mark and nm not in seen_today_cache:
                                    newly_marked, msg = database.mark_attendance(
                                        name=nm,
                                        confidence=det["similarity"],
                                        source="server_cam",
                                    )
                                    seen_today_cache.add(nm)
                                    st.session_state.session_marked_log.insert(
                                        0,
                                        f"{'' if newly_marked else ''} {msg}",
                                    )
                                    st.session_state.session_marked_log = (
                                        st.session_state.session_marked_log[:12]
                                    )

                            now_t = time.time()
                            fps = 1.0 / max(now_t - prev_time, 1e-4)
                            prev_time = now_t

                            frame_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                            frame_slot.image(frame_rgb, channels="RGB", width="stretch")
                            fps_slot.caption(f"سرعة المعالجة: {fps:.1f} إطار/ثانية")

                            with status_slot.container():
                                st.markdown("#### التحديثات اللحظية")
                                if st.session_state.session_marked_log:
                                    for entry in st.session_state.session_marked_log:
                                        st.write(entry)
                                else:
                                    st.caption("في انتظار ظهور وجه مسجل أمام الكاميرا...")

                            time.sleep(0.03)
                    finally:
                        cap.release()
            else:
                frame_slot.info("اضغط على **▶بدء البث المباشر** لتشغيل كاميرا السيرفر.")

    # --- MODE 3: UPLOAD IMAGE(S) ---
    else:
        with st.container(border=True):
            st.subheader("رفع صورة أو مجموعة صور للتعرف وتسجيل الحضور")
            uploaded_files = st.file_uploader(
                "اختر صورة أو أكثر (JPG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
            )
            if uploaded_files:
                for idx, up_file in enumerate(uploaded_files, start=1):
                    if len(uploaded_files) > 1:
                        st.markdown(f"---\n##### الصورة ({idx}): `{up_file.name}`")
                    bgr_img = decode_image_bytes(up_file.getvalue())
                    if bgr_img is not None:
                        process_and_display_image(
                            bgr_img,
                            threshold=threshold,
                            auto_mark=auto_mark,
                            source_tag="image_upload",
                        )
                    else:
                        st.error(f"تعذر قراءة الملف: {up_file.name}")


# ===========================================================================
# PAGE 3: ATTENDANCE LOG (سجل الحضور والانصراف)
# ===========================================================================
elif selected_page == "سجل الحضور والانصراف":
    render_hero(
        "سجل الحضور والانصراف",
        "استعراض كافة السجلات، الفلترة بالتاريخ أو الاسم، وتحميل التقارير بصيغة CSV أو Excel",
    )

    with st.container(border=True):
        f1, f2, f3 = st.columns([2, 1, 2])
        with f1:
            search_q = st.text_input("البحث بالاسم", placeholder="اكتب اسم الشخص للبحث...")
        with f2:
            date_filter_mode = st.selectbox(
                "نطاق التاريخ",
                ["كل التواريخ", "اليوم فقط", "فترة مخصصة"],
            )
        start_d_str = None
        end_d_str = None
        with f3:
            if date_filter_mode == "اليوم فقط":
                today_iso = date.today().strftime("%Y-%m-%d")
                start_d_str = today_iso
                end_d_str = today_iso
                st.info(f"عرض سجلات اليوم: `{today_iso}`")
            elif date_filter_mode == "فترة مخصصة":
                dc1, dc2 = st.columns(2)
                with dc1:
                    d_from = st.date_input("من تاريخ", value=date.today() - timedelta(days=7))
                with dc2:
                    d_to = st.date_input("إلى تاريخ", value=date.today())
                start_d_str = d_from.strftime("%Y-%m-%d")
                end_d_str = d_to.strftime("%Y-%m-%d")
            else:
                st.caption("يتم عرض جميع السجلات المحفوظة في قاعدة البيانات.")

    df_logs = database.get_attendance_df(
        search_name=search_q,
        start_date=start_d_str,
        end_date=end_d_str,
    )

    with st.container(border=True):
        top_bar_1, top_bar_2, top_bar_3 = st.columns([2, 1, 1])
        with top_bar_1:
            st.markdown(f"#### عدد السجلات المطابقة: `{len(df_logs)}`")

        if not df_logs.empty:
            export_df = df_logs[["Name", "Date", "Time", "Confidence", "Source"]].copy()
            csv_bytes = export_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")

            excel_buf = io.BytesIO()
            with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
                export_df.to_excel(writer, index=False, sheet_name="Attendance")
            excel_bytes = excel_buf.getvalue()

            with top_bar_2:
                st.download_button(
                    "تحميل CSV",
                    data=csv_bytes,
                    file_name=f"attendance_{date.today().isoformat()}.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with top_bar_3:
                st.download_button(
                    "تحميل Excel",
                    data=excel_bytes,
                    file_name=f"attendance_{date.today().isoformat()}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    width="stretch",
                )

            pretty_df = df_logs.copy()
            pretty_df["المصدر"] = pretty_df["Source"].map(
                lambda s: SOURCE_LABELS.get(s, s or "—")
            )
            pretty_df["نسبة التطابق"] = pretty_df["Confidence"].map(
                lambda c: f"{c * 100:.1f}%" if pd.notna(c) and c is not None else "—"
            )
            pretty_df = pretty_df[["id", "Name", "Date", "Time", "نسبة التطابق", "المصدر"]].rename(
                columns={
                    "id": "رقم السجل",
                    "Name": "الاسم",
                    "Date": "التاريخ",
                    "Time": "الوقت",
                }
            )
            st.dataframe(pretty_df, width="stretch", hide_index=True)
        else:
            st.info("لا توجد سجلات مطابقة لمعايير البحث الحالية.")

    # Admin Record Management Tools
    st.markdown("### أدوات إدارة السجلات (للمشرف)")
    if st.session_state.is_admin:
        adm_col1, adm_col2 = st.columns(2)
        with adm_col1:
            with st.container(border=True):
                st.subheader("تسجيل حضور يدوي")
                options_names = ["— كتابة اسم يدوياً —"] + registered_names
                chosen_opt = st.selectbox("اختر الشخص", options_names)
                manual_name = (
                    st.text_input("الاسم")
                    if chosen_opt == "— كتابة اسم يدوياً —"
                    else chosen_opt
                )
                mc1, mc2 = st.columns(2)
                with mc1:
                    m_date = st.date_input("التاريخ", value=date.today(), key="manual_date")
                with mc2:
                    m_time = st.time_input(
                        "الوقت",
                        value=datetime.now().time().replace(microsecond=0),
                        key="manual_time",
                    )
                if st.button("حفظ الحضور اليدوي", type="primary", width="stretch"):
                    if not manual_name.strip():
                        st.error("يرجى تحديد أو إدخال الاسم.")
                    else:
                        ok, msg = database.mark_attendance(
                            name=manual_name.strip(),
                            confidence=None,
                            source="manual",
                            target_date=m_date.strftime("%Y-%m-%d"),
                            target_time=m_time.strftime("%H:%M:%S"),
                        )
                        if ok:
                            st.success(msg)
                            time.sleep(0.5)
                            st.rerun()
                        else:
                            st.warning(msg)

        with adm_col2:
            with st.container(border=True):
                st.subheader("حذف سجل حضور")
                if not df_logs.empty:
                    record_choices = {
                        f"#{row['id']} — {row['Name']} ({row['Date']} {row['Time']})": int(
                            row["id"]
                        )
                        for _, row in df_logs.iterrows()
                    }
                    selected_rec_label = st.selectbox(
                        "اختر السجل المراد حذفه", list(record_choices.keys())
                    )
                    confirm_del_rec = st.checkbox("تأكيد حذف هذا السجل نهائياً")
                    if st.button("حذف السجل المحدد", width="stretch"):
                        if not confirm_del_rec:
                            st.warning("يرجى تفعيل مربع التأكيد أولاً.")
                        else:
                            database.delete_attendance_record(record_choices[selected_rec_label])
                            st.success("تم حذف السجل وتحديث ملف CSV.")
                            time.sleep(0.4)
                            st.rerun()
                else:
                    st.caption("لا توجد سجلات معروضة لحذفها.")
    else:
        st.caption("سجل الدخول كمشرف من القائمة الجانبية لإضافة حضور يدوي أو حذف السجلات.")


# ===========================================================================
# PAGE 4: MANAGE PEOPLE (إدارة الأشخاص المسجلين)
# ===========================================================================
elif selected_page == "إدارة الأشخاص المسجلين":
    render_hero(
        "إدارة الأشخاص المسجلين وبصمات الوجوه",
        "إضافة أشخاص جدد عبر رفع صور أو التقاطها بالكاميرا، واستعراض أو حذف الصور المرجعية",
    )

    if DEMO_MODE:
        st.info(
            "إضافة وحذف الأشخاص معطّلة في النسخة التجريبية العامة. "
            "Adding and deleting people is disabled in the public demo. "
            "Run the project locally to enroll people who agreed to it."
        )
    elif render_inline_admin_gate("إدارة الأشخاص المسجلين"):
        tab_add, tab_gallery = st.tabs(
            [
                "إضافة شخص جديد / إضافة صور",
                f"الأشخاص المسجلون حالياً ({len(registered_people)})",
            ]
        )

        with tab_add:
            with st.container(border=True):
                st.subheader("تسجيل شخص جديد أو تعزيز صور شخص حالي")
                mode_target = st.radio(
                    "نوع الإضافة:",
                    ["إضافة شخص جديد", "إضافة صور إضافية لشخص مسجل"],
                    horizontal=True,
                )
                if mode_target == "إضافة شخص جديد" or not registered_names:
                    target_person_name = st.text_input(
                        "اسم الشخص (بالعربية أو الإنجليزية)",
                        placeholder="مثال: Ahmed أو أحمد محمد",
                    )
                else:
                    target_person_name = st.selectbox("اختر الشخص المسجل", registered_names)

                capture_method = st.radio(
                    "طريقة إدخال الصور:",
                    ["رفع صور من الجهاز", "التقاط صورة من الكاميرا"],
                    horizontal=True,
                )

                payload_images: List[Tuple[str, bytes]] = []
                if capture_method == "رفع صور من الجهاز":
                    person_files = st.file_uploader(
                        "ارفع صورة واضحة أو عدة صور للوجه من زوايا مختلفة لزيادة الدقة",
                        type=["jpg", "jpeg", "png", "webp"],
                        accept_multiple_files=True,
                        key="add_person_uploader",
                    )
                    if person_files:
                        payload_images = [(f.name, f.getvalue()) for f in person_files]
                else:
                    reg_cam = st.camera_input(
                        "وجّه الوجه للكاميرا والتقط صورة واضحة", key="add_person_cam"
                    )
                    if reg_cam is not None:
                        payload_images = [("camera_capture.jpg", reg_cam.getvalue())]

                if st.button("فحص الوجه وحفظ البيانات", type="primary"):
                    if not target_person_name or not target_person_name.strip():
                        st.error("يرجى إدخال اسم الشخص أولاً.")
                    elif not payload_images:
                        st.error("يرجى رفع صورة واحدة على الأقل أو التقاط صورة بالكاميرا.")
                    else:
                        with st.spinner("جاري فحص الوجوه واستخراج البصمة الرقمية..."):
                            saved_n, msgs = engine.add_person_images(
                                target_person_name, payload_images
                            )
                        for m in msgs:
                            if m.startswith(""):
                                st.success(m)
                            else:
                                st.warning(m)
                        if saved_n > 0:
                            st.toast(f"تم حفظ {saved_n} صورة لـ {target_person_name} بنجاح!")
                            time.sleep(0.8)
                            st.rerun()

        with tab_gallery:
            top_g1, top_g2 = st.columns([3, 1])
            with top_g1:
                st.markdown("#### قائمة الأشخاص والصور المرجعية")
            with top_g2:
                if st.button("تحديث البصمات", width="stretch"):
                    p_cnt, e_cnt = engine.load_known_faces(force_reload=True)
                    st.success(f"تم التحديث ({p_cnt} أشخاص، {e_cnt} بصمة وجه).")
                    time.sleep(0.5)
                    st.rerun()

            if not registered_people:
                st.info("لا يوجد أشخاص مسجلون حالياً. أضف أول شخص من تبويب الإضافة.")
            else:
                for person in registered_people:
                    p_name = person["name"]
                    with st.expander(
                        f"{p_name} — ({person['photo_count']} صور | {person['encoded_count']} بصمة نشطة)",
                        expanded=False,
                    ):
                        photos = person["photos"]
                        if photos:
                            cols = st.columns(min(4, len(photos)))
                            for idx, ph_path in enumerate(photos):
                                with cols[idx % len(cols)]:
                                    bgr_thumb = load_image_unicode(ph_path)
                                    if bgr_thumb is not None:
                                        rgb_thumb = cv2.cvtColor(bgr_thumb, cv2.COLOR_BGR2RGB)
                                        st.image(rgb_thumb, caption=ph_path.name, width="stretch")
                                    if st.button(
                                        "حذف الصورة",
                                        key=f"del_photo_{p_name}_{ph_path.name}",
                                        width="stretch",
                                    ):
                                        engine.delete_person_photo(p_name, ph_path.name)
                                        st.rerun()

                        st.divider()
                        del_col1, del_col2 = st.columns([2, 1])
                        with del_col1:
                            confirm_p = st.checkbox(
                                f"تأكيد حذف ({p_name}) وجميع صوره نهائياً",
                                key=f"confirm_del_person_{p_name}",
                            )
                        with del_col2:
                            if st.button(
                                f"حذف {p_name} بالكامل",
                                key=f"btn_del_person_{p_name}",
                                width="stretch",
                            ):
                                if not confirm_p:
                                    st.warning("يرجى تفعيل مربع التأكيد أولاً.")
                                else:
                                    engine.delete_person(p_name)
                                    st.success(f"تم حذف {p_name} بنجاح.")
                                    time.sleep(0.5)
                                    st.rerun()


# ===========================================================================
# PAGE 5: ADMIN & SYSTEM SETTINGS (إعدادات المشرف والنظام)
# ===========================================================================
elif selected_page == "إعدادات المشرف والنظام":
    render_hero(
        "إعدادات المشرف والنظام",
        "إدارة حساب المشرف، تغيير كلمة المرور، ومزامنة البيانات والنماذج",
    )

    if render_inline_admin_gate("إعدادات المشرف والنظام"):
        col_sec, col_sys = st.columns(2)

        with col_sec:
            with st.container(border=True):
                st.subheader("تحديث بيانات دخول المشرف")
                st.caption(f"المستخدم الحالي: **{st.session_state.admin_username}**")
                curr_pwd = st.text_input("كلمة المرور الحالية", type="password")
                new_usr = st.text_input(
                    "اسم المستخدم الجديد", value=st.session_state.admin_username
                )
                new_pwd = st.text_input("كلمة المرور الجديدة (6 أحرف على الأقل)", type="password")
                new_pwd2 = st.text_input("تأكيد كلمة المرور الجديدة", type="password")

                if st.button("حفظ بيانات الدخول الجديدة", type="primary", width="stretch"):
                    if new_pwd != new_pwd2:
                        st.error("كلمتا المرور الجديدتان غير متطابقتين.")
                    else:
                        ok, msg = database.update_admin_credentials(
                            current_username=st.session_state.admin_username,
                            current_password=curr_pwd,
                            new_username=new_usr,
                            new_password=new_pwd,
                        )
                        if ok:
                            st.session_state.admin_username = new_usr.strip()
                            st.success(msg)
                        else:
                            st.error(msg)

        with col_sys:
            with st.container(border=True):
                st.subheader("حالة النظام والمزامنة")
                st.write(f"**قاعدة البيانات:** `{database.DB_PATH.name}`")
                st.write(f"**ملف CSV المتزامن:** `{database.CSV_PATH.name}`")
                st.write(f"**محرك الذكاء الاصطناعي:** `OpenCV YuNet + SFace ONNX`")
                st.write(
                    f"**الأشخاص والبصمات:** `{len(registered_people)}` أشخاص / `{len(engine.known_names)}` بصمة وجه"
                )

                st.divider()
                s1, s2 = st.columns(2)
                with s1:
                    if st.button("مزامنة مع attendance.csv", width="stretch"):
                        imp = database.import_from_csv()
                        database.sync_to_csv()
                        st.success(f"تمت المزامنة بنجاح (سجلات جديدة مستوردة: {imp}).")
                with s2:
                    if st.button("إعادة بناء ذاكرة الوجوه", width="stretch"):
                        p_c, e_c = engine.load_known_faces(force_reload=True)
                        st.success(f"تم تحديث {e_c} بصمة لـ {p_c} أشخاص.")
