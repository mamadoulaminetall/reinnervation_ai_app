"""
Page 4 — Méthodologie scientifique & évolution du SDNN.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from components.charts import timeline_sdnn
from components.cards import section_header

st.set_page_config(page_title="Méthodo — Cardiac-AI", page_icon="📚", layout="wide")
st.markdown("""
<style>
    .stApp { background-color: #0f172a; }
    section[data-testid="stSidebar"] { background-color: #1e293b; border-right: 1px solid #334155; }
    h1, h2, h3 { color: #f8fafc !important; }
    .stMarkdown p { color: #cbd5e1; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="background:linear-gradient(90deg,#1e3a5f,#0f172a);
            border-bottom:1px solid #334155; padding:16px 0 12px 0; margin-bottom:20px;">
    <h1 style="color:#f8fafc;font-size:22px;font-weight:700;margin:0;">
        📚 Base scientifique
    </h1>
    <p style="color:#64748b;font-size:13px;margin:4px 0 0 0;">
        Revue systématique PRISMA 2020 · 23 études · 1 247 patients
    </p>
</div>
""", unsafe_allow_html=True)

# ── Évolution SDNN ────────────────────────────────────────────────────────────
section_header("Évolution du SDNN post-transplantation", "Données poolées de la méta-analyse")
st.plotly_chart(timeline_sdnn(), use_container_width=True)

st.markdown("""
<div style="background:#1e293b;border:1px solid #334155;border-left:4px solid #3b82f6;
             border-radius:8px;padding:20px 24px;margin-top:4px;margin-bottom:28px;">
    <div style="color:#3b82f6;font-size:14px;font-weight:700;margin-bottom:10px;">
        📈 Comment lire ce graphique ?
    </div>
    <p style="color:#cbd5e1;font-size:13px;line-height:1.8;margin:0 0 14px 0;">
        Ce graphique représente l'<strong style="color:#f8fafc;">évolution du SDNN</strong>
        (écart-type de tous les intervalles R-R sur 24h) au fil du temps après la transplantation
        cardiaque, sur la base des données poolées de notre méta-analyse
        (<strong style="color:#f8fafc;">23 études, 1 247 patients, 1991–2024</strong>).
        Le SDNN est l'indicateur global de la variabilité de la fréquence cardiaque (VFC)
        — plus il est élevé, meilleur est le contrôle autonome du cœur.
    </p>
    <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;margin-bottom:16px;">
        <div style="background:#0f172a;border-radius:6px;padding:12px;text-align:center;">
            <div style="color:#ef4444;font-size:20px;font-weight:700;">20–50 ms</div>
            <div style="color:#fca5a5;font-size:11px;font-weight:600;margin-top:4px;">0–6 mois</div>
            <div style="color:#64748b;font-size:11px;margin-top:4px;">
                Dénervation complète · FC élevée · SDNN très bas
            </div>
        </div>
        <div style="background:#0f172a;border-radius:6px;padding:12px;text-align:center;">
            <div style="color:#f97316;font-size:20px;font-weight:700;">50–90 ms</div>
            <div style="color:#fed7aa;font-size:11px;font-weight:600;margin-top:4px;">6–36 mois</div>
            <div style="color:#64748b;font-size:11px;margin-top:4px;">
                Réinnervation sympathique · récupération progressive
            </div>
        </div>
        <div style="background:#0f172a;border-radius:6px;padding:12px;text-align:center;">
            <div style="color:#3b82f6;font-size:20px;font-weight:700;">80–120 ms</div>
            <div style="color:#93c5fd;font-size:11px;font-weight:600;margin-top:4px;">&gt; 36 mois</div>
            <div style="color:#64748b;font-size:11px;margin-top:4px;">
                Réinnervation mixte · valeurs proches de la normale
            </div>
        </div>
    </div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
        <div style="background:#0f172a;border-radius:6px;padding:12px;">
            <div style="color:#f8fafc;font-size:12px;font-weight:600;margin-bottom:6px;">
                🔬 Mécanisme physiopathologique
            </div>
            <div style="color:#94a3b8;font-size:12px;line-height:1.7;">
                La transplantation cardiaque entraîne une <strong style="color:#f8fafc;">section
                complète des nerfs sympathiques et parasympathiques</strong>. La réinnervation
                débute par la voie <strong style="color:#f97316;">sympathique</strong> (repousse
                axonale guidée par le NGF, 1–2 mm/jour) et progresse de la base vers l'apex.
                La réinnervation <strong style="color:#3b82f6;">parasympathique</strong> est
                plus tardive, partielle et inconstante.
            </div>
        </div>
        <div style="background:#0f172a;border-radius:6px;padding:12px;">
            <div style="color:#f8fafc;font-size:12px;font-weight:600;margin-bottom:6px;">
                📚 Références clés
            </div>
            <div style="color:#94a3b8;font-size:12px;line-height:1.7;">
                • Bengel FM et al. <em>Circulation</em> 2001 : première démonstration TEP<br>
                • Christensen AH et al. <em>J Heart Lung Transplant</em> 2023 : trajectoires VFC<br>
                • Cornelissen VA et al. <em>Eur J Cardiovasc</em> 2012 : réponse à l'effort<br>
                • Task Force ESC/NASPE <em>Circulation</em> 1996 : standards SDNN
            </div>
        </div>
    </div>
    <div style="margin-top:14px;padding:10px;background:#0f172a;border-radius:6px;">
        <span style="color:#22c55e;font-size:12px;font-weight:600;">💡 Interprétation clinique : </span>
        <span style="color:#94a3b8;font-size:12px;">
            Un SDNN &gt; 80 ms à 3 ans post-transplantation est associé à une meilleure
            tolérance à l'effort, une moindre incidence d'arythmies et un meilleur pronostic
            fonctionnel à long terme. Il constitue un marqueur non invasif de la qualité de la
            réinnervation, accessible via un simple Holter ECG 24h.
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── 4 profils ─────────────────────────────────────────────────────────────────
section_header("Classification physiopathologique", "4 profils identifiés par ACP + clustering")

from core.profiles import PROFILES
cols = st.columns(4)
for col, (pid, p) in zip(cols, PROFILES.items()):
    with col:
        prev_text = f"{int(p['prevalence']*100)} % des transplantés" if p["prevalence"] else "Référence"
        st.markdown(f"""
        <div style="background:#1e293b;border:1px solid #334155;
                     border-top:3px solid {p['couleur']};border-radius:10px;
                     padding:16px;min-height:220px;">
            <div style="font-size:28px;margin-bottom:8px;">{p['icon']}</div>
            <div style="color:{p['couleur']};font-size:14px;font-weight:700;margin-bottom:6px;">
                Profil {pid}
            </div>
            <div style="color:#f8fafc;font-size:13px;font-weight:600;margin-bottom:8px;">
                {p['label']}
            </div>
            <div style="color:#94a3b8;font-size:11px;margin-bottom:10px;">
                {prev_text}
            </div>
            <div style="color:#64748b;font-size:10px;line-height:1.5;">
                FC: {p['fc'][0]}–{p['fc'][1]} bpm<br>
                SDNN: {p['sdnn'][0]}–{p['sdnn'][1]} ms<br>
                rMSSD: {p['rmssd'][0]}–{p['rmssd'][1]} ms<br>
                LF/HF: {p['lf_hf'][0]}–{p['lf_hf'][1]}
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── Mécanismes ────────────────────────────────────────────────────────────────
section_header("Mécanismes physiopathologiques", "Hypothèse mécanistique tri-axiale")

col1, col2, col3 = st.columns(3)
mecanismes = [
    ("🧠", "Axe neuronal", "#3b82f6",
     "Repousse axonale depuis les moignons nerveux sympathiques médiastinaux. "
     "Guidée par NGF (Nerve Growth Factor). "
     "Distribution basoapicale progressive. "
     "Vitesse : 1–2 mm/jour. "
     "Réinnervation sympathique >> parasympathique."),
    ("🔥", "Axe immuno-inflammatoire", "#ef4444",
     "Le rejet aigu génère des cytokines neurotoxiques (TNF-α, IL-1β). "
     "Le rejet humoral chronique altère la vascularisation épicardique. "
     "OR de dénervation persistante x2,8 en cas de rejet répété (IC 95 % : 1,6–4,9). "
     "L'immunosuppression module indirectement la réinnervation."),
    ("🏗️", "Microenvironnement", "#f97316",
     "La fibrose interstitielle constitue une barrière physique à la repousse axonale. "
     "La vascularisation coronarienne préservée favorise la réinnervation. "
     "Les lésions d'ischémie-reperfusion péri-opératoires sont déterminantes. "
     "Pistes émergentes : axe neuro-entérique, microbiome."),
]
for col, (icon, titre, couleur, texte) in zip([col1, col2, col3], mecanismes):
    with col:
        items = texte.split(". ")
        items_html = "".join([f"<li>{it.strip()}.</li>" for it in items if it.strip()])
        st.markdown(f"""
        <div style="background:#1e293b;border:1px solid #334155;
                     border-left:4px solid {couleur};border-radius:8px;padding:16px;">
            <div style="font-size:24px;margin-bottom:8px;">{icon}</div>
            <div style="color:{couleur};font-size:14px;font-weight:700;margin-bottom:8px;">{titre}</div>
            <ul style="color:#94a3b8;font-size:12px;line-height:1.7;
                        padding-left:16px;margin:0;">{items_html}</ul>
        </div>
        """, unsafe_allow_html=True)

# ── Références ────────────────────────────────────────────────────────────────
section_header("Références clés")
refs = [
    ("Christensen AH et al.", "2023", "J Heart Lung Transplant", "Étude longitudinale de référence sur l'autonomie post-TC"),
    ("Cornelissen VA et al.", "2012", "Eur J Cardiovasc Prev Rehabil", "Suivi 10 ans de la VFC après TC"),
    ("Bengel FM et al.", "2001", "Circulation", "TEP-HED : réinnervation sympathique et performance cardiaque"),
    ("Task Force ESC/NASPE", "1996", "Circulation", "Standards HRV — référence internationale"),
    ("Nygaard S et al.", "2021", "Clin Transplant", "VFC comme marqueur de réinnervation"),
    ("Attia ZI et al.", "2019", "Nature Medicine", "IA et détection dysfonction cardiaque (AUC=0,970)"),
    ("Johnson KW et al.", "2018", "J Am Coll Cardiol", "Intelligence artificielle en cardiologie"),
    ("Page MJ et al.", "2021", "BMJ", "PRISMA 2020 — Recommandations pour revues systématiques"),
]
for auteur, annee, journal, desc in refs:
    st.markdown(f"""
    <div style="background:#1e293b;border:1px solid #334155;border-radius:6px;
                 padding:10px 14px;margin-bottom:6px;display:flex;align-items:center;gap:14px;">
        <div style="min-width:160px;">
            <span style="color:#f8fafc;font-size:13px;font-weight:600;">{auteur}</span>
            <span style="color:#64748b;font-size:12px;"> · {annee}</span>
        </div>
        <div style="flex:1;">
            <span style="color:#3b82f6;font-size:12px;font-style:italic;">{journal}</span>
            <span style="color:#94a3b8;font-size:12px;"> — {desc}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
