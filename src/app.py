"""
Doca - Streamlit Web Application
Trilingual (English / French / Arabic RTL) regulatory assistant for Algerian-Tunisian border universities (5+5).
Features:
- Language toggle (English, Français, العربية) with dynamic RTL/LTR stylesheet switching
- Clickable citation cards with page, article, institution, and OCR confidence inspector
- Side-by-side cross-border comparative view for student mobility and equivalences (5+5)
- Live offline proof & network isolation diagnostic widget
"""

import os
import sys
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import time
import json
import yaml

from src.generator import DocaGenerator
from src.offline_guard import check_offline_status


# Page Configuration
st.set_page_config(
    page_title="Doca — University Regulatory Assistant (5+5)",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Load Config
@st.cache_resource
def get_generator():
    return DocaGenerator()


def apply_custom_styles(is_rtl: bool):
    """Injects responsive modern CSS and dynamic RTL/LTR styling."""
    direction = "rtl" if is_rtl else "ltr"
    align = "right" if is_rtl else "left"
    
    rtl_css = f"""
    <style>
    .main, .block-container {{
        direction: {direction};
        text-align: {align};
    }}
    .doca-header {{
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        direction: {direction};
        text-align: {align};
    }}
    .doca-card {{
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 8px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
        direction: {direction};
        text-align: {align};
        line-height: 1.6;
    }}
    .citation-box {{
        background-color: #eef2f7;
        border-left: 4px solid #2a5298;
        padding: 0.8rem;
        border-radius: 4px;
        margin-top: 0.5rem;
        margin-bottom: 0.5rem;
        font-size: 0.9rem;
    }}
    .warning-box {{
        background-color: #fff3cd;
        color: #856404;
        border: 1px solid #ffeeba;
        padding: 0.6rem 1rem;
        border-radius: 6px;
        margin-top: 0.5rem;
        font-size: 0.88rem;
    }}
    .refusal-card {{
        background-color: #fdf7e7;
        border: 1px solid #f5c6cb;
        border-left: 5px solid #d9534f;
        padding: 1.2rem;
        border-radius: 6px;
        line-height: 1.6;
    }}
    .stat-badge {{
        display: inline-block;
        padding: 0.25rem 0.5rem;
        font-size: 0.78rem;
        border-radius: 4px;
        background-color: #e2e3e5;
        color: #383d41;
        margin-right: 0.3rem;
    }}
    </style>
    """
    st.markdown(rtl_css, unsafe_allow_html=True)


def main():
    gen = get_generator()

    # --- SIDEBAR ---
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/graduation-cap.png", width=64)
        st.title("Doca Settings")

        # 1. Trilingual Selector
        lang_choice = st.radio(
            "Language / Langue / اللغة :",
            options=["English", "Français (French)", "العربية (Arabic)"],
            index=0
        )
        is_arabic = "العربية" in lang_choice
        is_french = "Français" in lang_choice
        is_english = not is_arabic and not is_french

        lang_code = "ara" if is_arabic else ("fra" if is_french else "eng")
        apply_custom_styles(is_rtl=is_arabic)

        st.divider()

        # 2. Mode Selector
        if is_arabic:
            mode_title = "نمط الاستفسار :"
            mode_opts = ["استفسار عام (Standard)", "حركية وتبادل عبر الحدود (Cross-Border 5+5)"]
        elif is_french:
            mode_title = "Mode de recherche :"
            mode_opts = ["Standard (Recherche générale)", "Cross-Border (Mobilité 5+5 & Équivalences)"]
        else:
            mode_title = "Inquiry Mode :"
            mode_opts = ["Standard (General regulations)", "Cross-Border (5+5 Mobility & Equivalences)"]

        mode = st.radio(mode_title, options=mode_opts, index=0)
        is_cross_border = "Cross-Border" in mode or "عبر الحدود" in mode

        st.divider()

        # 3. Offline Verification Widget
        if is_arabic:
            audit_header = "🛡️ الفحص الأمني وفحص العزلة"
            audit_expander = "حالة الاتصال بالشبكة"
            audit_btn = "تحقق من العزلة الآن"
            audit_spinner = "جاري التدقيق..."
            audit_success = "✅ متوافق: حركة المرور الخارجية محجوبة بالكامل"
            audit_notice = "ℹ️ وضع التشغيل المحلي: محصور بـ Ollama الداخلي"
            audit_caption = "نظام محلي 100%. لا تغادر أي وثيقة أو سؤال حاسوبك."
        elif is_french:
            audit_header = "🛡️ Preuve Hors-Ligne & Confinement"
            audit_expander = "Diagnostic Réseau"
            audit_btn = "Lancer l'audit de sécurité"
            audit_spinner = "Audit en cours..."
            audit_success = "✅ Conforme : Trafic externe totalement bloqué"
            audit_notice = "ℹ️ Mode test local : Toutes les requêtes sont confinées à Ollama loopback"
            audit_caption = "Système 100% autonome. Aucune donnée ne quitte votre machine."
        else:
            audit_header = "🛡️ Offline Isolation Proof"
            audit_expander = "Network Diagnostic"
            audit_btn = "Run Security Audit"
            audit_spinner = "Auditing network routes..."
            audit_success = "✅ Compliant: External network traffic strictly blocked"
            audit_notice = "ℹ️ Local sandbox: All requests confined to Ollama loopback"
            audit_caption = "100% offline & local. Zero data leaves this machine."

        st.subheader(audit_header)
        with st.expander(audit_expander, expanded=False):
            if st.button(audit_btn):
                with st.spinner(audit_spinner):
                    stat = check_offline_status(force_recheck=True)
                    if stat["offline_compliant"]:
                        st.success(audit_success)
                    else:
                        st.info(audit_notice)
                    
                    st.write(f"**Local Ollama (127.0.0.1:11434):** {'🟢 Online' if stat['local_ollama_reachable'] else '🔴 Unreachable'}")
                    st.write(f"**HuggingFace Cache:** `HF_HUB_OFFLINE=1`")
                    st.write(f"**LLM Model:** `{gen.model}`")
                    st.write(f"**Indexed Chunks:** {gen.store.collection.count()} fragments")
            else:
                st.caption(audit_caption)

        st.divider()
        st.caption("Doca Project — 9th Algerian-Tunisian Border Universities Meeting (5+5)")

    # --- MAIN CONTENT ---
    # Header Banner
    if is_arabic:
        st.markdown("""
        <div class="doca-header">
            <h2>🎓 دوكا (Doca) — المساعد القانوني الجامعي المحلي</h2>
            <p>مشروع اللقاء التاسع لجامعات الحدود التونسية-الجزائرية (5+5) | المعهد العالي للإعلامية بالكاف & الجامعات الشريكة</p>
        </div>
        """, unsafe_allow_html=True)
    elif is_french:
        st.markdown("""
        <div class="doca-header">
            <h2>🎓 Doca — Assistant Réglementaire Universitaire Local</h2>
            <p>9ème Rencontre des Universités Frontalières Algéro-Tunisiennes (5+5) | ISI Kef / Univ Jendouba & Partenaires Algériens</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="doca-header">
            <h2>🎓 Doca — Local University Regulatory Assistant</h2>
            <p>9th Algerian-Tunisian Border Universities Meeting (5+5) | ISI Kef / University of Jendouba & Algerian Partners</p>
        </div>
        """, unsafe_allow_html=True)

    # Cross-Border Advisory Banner
    if is_cross_border:
        if is_arabic:
            st.warning("⚠️ **ملاحظة هامة للحركية الطلابية (5+5):** تُعرض الإجراءات والاتفاقيات بشكل مقارن بين الجانبين، ويرجى التأكيد النهائي مع مكتب العلاقات الدولية بالمؤسسة.")
        elif is_french:
            st.warning("⚠️ **Avis de Mobilité Étudiante (5+5) :** Les réglementations sont présentées en parallèle pour chaque pays. À confirmer impérativement auprès du Bureau des Relations Internationales.")
        else:
            st.warning("⚠️ **Cross-Border Student Mobility Advisory (5+5):** Regulations are presented comparatively for both countries. Must be confirmed directly with the International Relations Office.")

    # Quick Sample Questions
    quick_sample_label = (
        "**نماذج أسئلة سريعة :**" if is_arabic
        else ("**Exemples de questions rapides :**" if is_french
              else "**Quick Sample Questions:**")
    )
    st.write(quick_sample_label)
    quick_cols = st.columns(4)
    q_selected = None
    
    if is_arabic:
        if quick_cols[0].button("📅 روزنامة الامتحانات"):
            q_selected = "ما هي تواريخ امتحانات السداسي الأول ودورة التدارك؟"
        if quick_cols[1].button("🎓 التسجيل في الماجستير"):
            q_selected = "ما هي مراحل التسجيل الإداري بعد القبول الأولي في الماجستير؟"
        if quick_cols[2].button("🔄 حركية ومعادلة 5+5"):
            q_selected = "ما هي إجراءات وشروط معادلة الشهادات والحركية الطلابية؟"
        if quick_cols[3].button("💰 رسوم الطلبة الأجانب"):
            q_selected = "ما هي رسوم التسجيل للطلبة الأجانب؟"
    elif is_french:
        if quick_cols[0].button("📅 Calendrier examens"):
            q_selected = "Quand ont lieu les examens du premier semestre et la session de rattrapage ?"
        if quick_cols[1].button("🎓 Inscription Master"):
            q_selected = "Quelles sont les étapes d'inscription administrative après admission en master ?"
        if quick_cols[2].button("🔄 Mobilité & Équivalences"):
            q_selected = "Quelles sont les procédures de mobilité et équivalences de diplômes ?"
        if quick_cols[3].button("💰 Frais étudiants étrangers"):
            q_selected = "Quel est le montant des frais d'inscription pour les étudiants étrangers ?"
    else:
        if quick_cols[0].button("📅 Exam Schedule"):
            q_selected = "When are the first semester exams and the retake session scheduled?"
        if quick_cols[1].button("🎓 Master Registration"):
            q_selected = "What are the administrative registration steps for the SIW Master program after admission?"
        if quick_cols[2].button("🔄 5+5 Mobility"):
            q_selected = "What are the student mobility and degree equivalence procedures between ISI Kef and Algerian universities?"
        if quick_cols[3].button("💰 International Fees"):
            q_selected = "What are the tuition and registration fees for international students?"

    # Query Input
    query_placeholder = (
        "اكتب سؤالك حول النصوص والقوانين الجامعية هنا..." if is_arabic
        else ("Posez votre question réglementaire ici..." if is_french
              else "Ask your university regulatory question here...")
    )
    q_label = "السؤال :" if is_arabic else ("Question :" if is_french else "Question :")
    user_query = st.text_input(
        q_label,
        value=q_selected if q_selected else "",
        placeholder=query_placeholder
    )

    submit_label = (
        "بحث في الوثائق الرسمية" if is_arabic
        else ("Interroger Doca / بحث" if is_french
              else "Query Doca Regulations")
    )
    spinner_text = (
        "جاري استرجاع الوثائق وتحليلها محلياً..." if is_arabic
        else ("Recherche et analyse locale en cours..." if is_french
              else "Retrieving and analyzing local regulations...")
    )
    
    if st.button(submit_label, type="primary") and user_query:
        with st.spinner(spinner_text):
            
            if is_cross_border:
                # DUAL CROSS-BORDER RETRIEVAL
                res = gen.answer_cross_border(user_query)
                cb_title = (
                    "نتائج المقارنة عبر الحدود (5+5)" if is_arabic
                    else ("Résultats Comparatifs Transfrontaliers (5+5)" if is_french
                          else "Cross-Border Comparative Results (5+5)")
                )
                st.subheader(cb_title)
                
                col_tn, col_dz = st.columns(2)
                
                with col_tn:
                    tn_header = (
                        "### 🇹🇳 تونس — المعهد العالي للإعلامية بالكاف / جامعة جندوبة" if is_arabic
                        else ("### 🇹🇳 Tunisie — ISI Kef / Univ Jendouba" if is_french
                              else "### 🇹🇳 Tunisia — ISI Kef / Univ Jendouba")
                    )
                    st.markdown(tn_header)
                    display_answer_card(res["tunisia"], lang_code)
                    
                with col_dz:
                    dz_header = (
                        "### 🇩🇿 الجزائر — الجامعة الشريكة" if is_arabic
                        else ("### 🇩🇿 Algérie — Université Partenaire" if is_french
                              else "### 🇩🇿 Algeria — Partner University")
                    )
                    st.markdown(dz_header)
                    display_answer_card(res["algeria"], lang_code)

                st.info(f"📌 **{res['advisory_note']}**")
                time_label = "الوقت الإجمالي للمعالجة" if is_arabic else ("Temps total de traitement" if is_french else "Total processing time")
                st.caption(f"⏱️ {time_label} : {res['total_latency_s']}s")

            else:
                # STANDARD SINGLE PIPELINE
                res = gen.answer_question(user_query)
                display_answer_card(res, lang_code)


def display_answer_card(res: dict, lang_code: str):
    """Renders response with refusal routing and interactive clickable citation cards."""
    is_arabic = lang_code == "ara"
    is_french = lang_code == "fra"
    
    # 1. Refusal Case
    if res.get("is_refused", False):
        refusal_title = (
            "⚠️ معلومة غير مسجلة بالنصوص التنظيمية" if is_arabic
            else ("⚠️ Information non répertoriée dans les documents" if is_french
                  else "⚠️ Information Not Found in Regulatory Documents")
        )
        st.markdown(f"""
        <div class="refusal-card">
            <h4>{refusal_title}</h4>
            <p>{res['answer']}</p>
        </div>
        """, unsafe_allow_html=True)
        
        latency_str = f"⏱️ Latency: {res['total_latency_s']}s | Grounding threshold enforced"
        st.caption(latency_str)
        return

    # 2. Answered Case
    st.markdown(f"""
    <div class="doca-card">
        {res['answer']}
    </div>
    """, unsafe_allow_html=True)

    # Warnings (e.g. low-confidence OCR)
    if res.get("warnings"):
        for w in res["warnings"]:
            warn_title = "تنبيه :" if is_arabic else ("Avertissement :" if is_french else "Warning:")
            st.markdown(f'<div class="warning-box">⚠️ <b>{warn_title}</b> {w}</div>', unsafe_allow_html=True)

    # Clickable Citations
    citations = res.get("citations", [])
    if citations:
        citations_title = (
            "**المصادر والوثائق المستشهد بها :**" if is_arabic
            else ("**Citations & Provenance des documents :**" if is_french
                  else "**Sources & Document Provenance:**")
        )
        st.write(citations_title)
        
        for idx, cit in enumerate(citations, 1):
            doc_name = cit["document_name"]
            page_num = cit["page_number"]
            art_id = cit["article_id"]
            ocr_flag = cit["ocr"]
            conf = cit["ocr_confidence"]
            
            if is_arabic:
                mode_badge = f"تعرف ضوئي OCR ({conf}%)" if ocr_flag else "نص رقمي مباشر"
                pill_label = f"📄 [{idx}] {doc_name} — صفحة {page_num} | {art_id} [{mode_badge}]"
            elif is_french:
                mode_badge = f"OCR ({conf}%)" if ocr_flag else "Texte Digital"
                pill_label = f"📄 [{idx}] {doc_name} — Page {page_num} | {art_id} [{mode_badge}]"
            else:
                mode_badge = f"OCR ({conf}%)" if ocr_flag else "Digital Text"
                pill_label = f"📄 [{idx}] {doc_name} — Page {page_num} | {art_id} [{mode_badge}]"
            
            with st.expander(pill_label, expanded=False):
                st.write(f"**Document :** `{doc_name}`")
                st.write(f"**Page :** `{page_num}` | **Section / Article :** `{art_id}`")
                st.write(f"**Institution :** {cit['institution']} ({cit['country']})")
                st.write(f"**Extraction Mode :** {mode_badge}")
                
                if cit.get("ocr_warning"):
                    st.error(f"⚠️ {cit['ocr_warning']}")

    # Performance footer
    st.caption(
        f"⏱️ Total Latency: {res['total_latency_s']}s "
        f"| LLM: {res.get('llm_latency_s', 'n/a')}s "
        f"| Throughput: {res.get('tokens_per_sec', 'n/a')} tokens/sec "
        f"| Model: `{res.get('model_used', 'qwen2.5:7b-instruct')}`"
    )


if __name__ == "__main__":
    main()
