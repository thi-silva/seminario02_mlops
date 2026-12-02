"""
Seminário: Arize Phoenix – Monitoramento e Observabilidade de ML e LLMs
Apresentação interativa em Streamlit seguindo o layout do seminário anterior (Evidently AI).

Execução:
    python -m streamlit run seminario_phoenix.py
"""
from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Arize Phoenix – Seminário UFRN / IMD",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TOTAL_SLIDES = 15

if "slide" not in st.session_state:
    st.session_state.slide = 1


def ir_para(n: int) -> None:
    st.session_state.slide = max(1, min(TOTAL_SLIDES, n))


@st.cache_data
def _img_data_uri_cached(filename: str, mtime_ns: int) -> str:
    data = (Path(__file__).parent / "assets" / filename).read_bytes()
    return f"data:image/png;base64,{base64.b64encode(data).decode('ascii')}"


def _img_data_uri(filename: str) -> str:
    path = Path(__file__).parent / "assets" / filename
    return _img_data_uri_cached(filename, path.stat().st_mtime_ns)


# ------------------------------------------------------------------ CSS / Tema do Seminário
st.markdown(
    """
    <style>
      .stApp {
        background:
          radial-gradient(ellipse 55% 45% at 72% 48%, rgba(24, 72, 128, 0.45), transparent 70%),
          radial-gradient(ellipse 35% 32% at 86% 42%, rgba(196, 122, 48, 0.32), transparent 65%),
          radial-gradient(ellipse 45% 40% at 24% 82%, rgba(18, 62, 112, 0.35), transparent 70%),
          #030406;
        color: #eef2f7;
      }
      header[data-testid="stHeader"] { background: transparent; }
      .block-container { padding: 1.4rem 3rem 2rem; max-width: 1360px; }

      .slide-title {
        font-size: 2.55rem; font-weight: 300; letter-spacing: 0.8px;
        color: #ffffff; margin: 0 0 6px 0; text-transform: uppercase;
      }
      .slide-title-case {
        font-size: 2.55rem; font-weight: 300; letter-spacing: 0.4px;
        color: #ffffff; margin: 0 0 6px 0;
      }
      .accent-bar {
        width: 42px; height: 2px; background: #d4a373; margin-bottom: 24px;
      }
      .body-txt {
        font-size: 1.12rem; line-height: 1.65; color: #d8e0ea; font-weight: 300;
      }
      .body-txt b, .body-txt strong { color: #ffffff; font-weight: 600; }
      .body-txt u { text-decoration-color: #d4a373; text-underline-offset: 4px; }

      .gh-card {
        background: #ffffff; color: #1f2937; border-radius: 6px; padding: 28px 30px 18px;
        box-shadow: 0 18px 50px rgba(0,0,0,0.65);
        border-bottom: 10px solid #ea6a20;
      }
      .gh-card h2 { margin: 0; font-size: 2.1rem; font-weight: 700; color: #1f2937; line-height: 1.15; }
      .gh-card p { color: #4b5563; font-size: 1.02rem; margin: 14px 0 22px; line-height: 1.5; }
      .gh-stats { display: flex; gap: 28px; color: #4b5563; font-size: 0.92rem; }
      .gh-stats b { color: #111827; font-size: 1.05rem; display: block; }

      .sum-row {
        display: flex; align-items: baseline; gap: 18px;
        padding: 12px 4px; border-bottom: 1px solid rgba(255,255,255,0.22);
      }
      .sum-num { font-size: 1.35rem; font-weight: 300; color: #ffffff; min-width: 30px; }
      .sum-lbl { font-size: 1.08rem; font-weight: 300; color: #d8e0ea; }

      .white-box {
        background: #ffffff; color: #0f2942; border-radius: 4px; padding: 20px 24px;
        margin-bottom: 18px; box-shadow: 0 8px 24px rgba(0,0,0,0.4);
      }
      .white-box h3 { margin: 0 0 8px; font-size: 1.35rem; font-weight: 700; color: #0b2545; }
      .white-box p { margin: 0 0 10px; font-size: 1.0rem; line-height: 1.55; color: #1b365d; }
      .white-box p:last-child { margin-bottom: 0; }

      .pillar-card {
        background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.16);
        border-top: 3px solid #ea6a20; border-radius: 6px; padding: 20px 16px;
        text-align: center; height: 100%;
      }
      .pillar-card h4 { color: #ffffff; margin: 8px 0 8px; font-size: 1.08rem; }
      .pillar-card p { color: #b9c4d4; font-size: 0.9rem; line-height: 1.45; margin: 0; }

      .trace-box {
        background: #0d131c; border: 1px solid #233044; border-radius: 8px;
        padding: 18px; font-family: monospace; font-size: 0.9rem; color: #d5dfec;
      }
      .span-bar {
        background: #162233; border-left: 4px solid #38bdf8; border-radius: 4px;
        padding: 8px 12px; margin: 8px 0; display: flex; justify-content: space-between;
      }
      .span-bar.llm { border-left-color: #ea6a20; margin-left: 24px; }
      .span-bar.ret { border-left-color: #10b981; margin-left: 12px; }

      .eval-row {
        background: #111827; border: 1px solid #1f2937; border-radius: 6px;
        padding: 10px 14px; margin: 8px 0; display: flex; justify-content: space-between; align-items: center;
      }
      .badge-pass { background: #064e3b; color: #6ee7b7; padding: 2px 10px; border-radius: 12px; font-size: 0.8rem; font-weight: 600; }
      .badge-fail { background: #7f1d1d; color: #fca5a5; padding: 2px 10px; border-radius: 12px; font-size: 0.8rem; font-weight: 600; }

      .colab-badge {
        background: linear-gradient(135deg, #fbbc04, #f59e0b); color: #ffffff;
        font-size: 2rem; font-weight: 700; padding: 28px 44px; border-radius: 10px;
        display: inline-block; box-shadow: 0 12px 30px rgba(245,158,11,0.3);
      }

      .nav-footer {
        margin-top: 28px; padding-top: 12px; border-top: 1px solid rgba(255,255,255,0.12);
      }
      .stButton > button {
        background: rgba(255,255,255,0.07); color: #eef2f7;
        border: 1px solid rgba(255,255,255,0.18); border-radius: 6px;
      }
      .stButton > button:hover {
        background: rgba(212, 163, 115, 0.22); border-color: #d4a373; color: #ffffff;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ Sidebar (Sumário rápido)
with st.sidebar:
    st.markdown("### 📑 Navegação Rápida")
    nomes_slides = [
        "01 · Capa (Arize Phoenix)",
        "02 · Sumário",
        "03 · O que é o Arize Phoenix",
        "04 · Detalhando o problema",
        "05 · Degradação em Produção",
        "06 · Soluções da Ferramenta",
        "07 · Pilar 1: Tracing",
        "08 · Pilar 2: Evaluations",
        "09 · Pilar 3: Embeddings & Drift",
        "10 · Como Funciona",
        "11 · Demonstração Prática",
        "12 · Vantagens de Uso",
        "13 · Limitações e Boas Práticas",
        "14 · Conclusão",
        "15 · Obrigado",
    ]
    escolha = st.selectbox("Ir para slide:", nomes_slides, index=st.session_state.slide - 1)
    idx_esc = nomes_slides.index(escolha) + 1
    if idx_esc != st.session_state.slide:
        ir_para(idx_esc)
        st.rerun()

s = st.session_state.slide

# ================================================================== SLIDES
if s == 1:
    st.write("")
    c1, c2 = st.columns([1.15, 1], gap="large", vertical_alignment="center")
    with c1:
        phoenix_uri = _img_data_uri("phoenix_logo.png")
        st.markdown(
            f"""
            <div class="gh-card">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:16px;">
                <h2>Arize-ai/<br>phoenix</h2>
                <img src="{phoenix_uri}" alt="Arize Phoenix" style="height:64px;width:auto;border-radius:8px;">
              </div>
              <p>Open-source AI observability &amp; evaluation platform. Trace, evaluate,
              and monitor ML models, LLMs, RAG pipelines, and AI agents using OpenTelemetry.</p>
              <div class="gh-stats">
                <div><b>180+</b>Contributors</div>
                <div><b>OpenTelemetry</b>Native</div>
                <div><b>5k+</b>Stars</div>
                <div><b>Python</b>SDK</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        ufrn_uri = _img_data_uri("ufrn.png")
        imd_uri = _img_data_uri("metropole_digital.png")
        st.markdown(
            f"""
            <div style="text-align:center; padding: 20px 10px;">
              <h1 style="font-size:2.7rem; font-weight:700; color:#fff; margin-bottom:6px;">Arize Phoenix</h1>
              <p style="color:#9fb2c9; font-size:1.05rem; margin-bottom:28px;">
                Observabilidade e Monitoramento de Machine Learning &amp; LLMs
              </p>
              <div style="font-weight:700; color:#fff; margin-bottom:8px;">Estudantes:</div>
              <div style="color:#d8e0ea; font-size:1.05rem; line-height:1.7;">
                Thiago Augusto Pereira da Silva<br>
                Janiallyson da Silva Paiva
              </div>
              <div style="margin-top:40px; display:flex; justify-content:center; gap:24px; align-items:center;">
                <img src="{ufrn_uri}" alt="UFRN" style="height:30px; width:auto; background:transparent;">
                <img src="{imd_uri}" alt="Metrópole Digital" style="height:30px; width:auto; background:transparent;">
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

elif s == 2:
    st.markdown('<div class="slide-title">SUMÁRIO</div><div class="accent-bar"></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    esq = [("01", "O que é o Arize Phoenix", 3), ("02", "Detalhando o problema", 4), ("03", "Soluções da Ferramenta", 6), ("04", "Demonstração Prática", 11)]
    dir_ = [("05", "Vantagens de Uso", 12), ("06", "Limitações e Boas Práticas", 13), ("07", "Conclusão", 14)]
    with c1:
        for num, tit, dest in esq:
            ca, cb = st.columns([5, 1.3], vertical_alignment="center")
            ca.markdown(f'<div class="sum-row"><span class="sum-num">{num}</span><span class="sum-lbl">{tit}</span></div>', unsafe_allow_html=True)
            if cb.button("Abrir", key=f"sum_{num}"):
                ir_para(dest)
                st.rerun()
    with c2:
        for num, tit, dest in dir_:
            ca, cb = st.columns([5, 1.3], vertical_alignment="center")
            ca.markdown(f'<div class="sum-row"><span class="sum-num">{num}</span><span class="sum-lbl">{tit}</span></div>', unsafe_allow_html=True)
            if cb.button("Abrir", key=f"sum_{num}"):
                ir_para(dest)
                st.rerun()

elif s == 3:
    c1, c2 = st.columns([1.05, 1], gap="large", vertical_alignment="center")
    with c1:
        st.markdown(
            """
            <div class="trace-box">
              <div style="color:#38bdf8;font-weight:700;margin-bottom:10px;">🔥 Arize Phoenix · Local / Cloud UI</div>
              <div class="span-bar"><span>▶ POST /predict_or_ask</span><span>1.24 s</span></div>
              <div class="span-bar ret"><span>↳ Retriever (VectorDB)</span><span>0.18 s · top_k=4</span></div>
              <div class="span-bar llm"><span>↳ LLM / Model Inference</span><span>0.96 s · 612 tokens</span></div>
              <div style="margin-top:14px;display:flex;gap:10px;">
                <span class="badge-pass">Relevance: 0.94</span>
                <span class="badge-pass">Hallucination: PASS</span>
                <span class="badge-fail">Drift: Alert</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown('<div class="slide-title">O QUE É O ARIZE PHOENIX</div><div class="accent-bar"></div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="body-txt">
              <p>Plataforma <b>open-source em Python</b> (mantida pela Arize AI) focada em
              <u>observabilidade, tracing, avaliação e monitoramento de sistemas de Machine Learning, LLMs, RAG e Agentes</u>,
              do notebook à produção.</p>
              <p><u>Funciona com traces OpenTelemetry, embeddings, texto e dados estruturados</u>
              (incluindo também o usuo do <b>LLM-as-a-judge</b> para uma avaliação mais rica).</p>
              <p><b>Diferencial:</b> Captura cada etapa da inferência em tempo real e projeta embeddings em 2D/3D (UMAP) para revelar clusters de falha e <i>drift</i> visualmente.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

elif s == 4:
    st.markdown('<div class="slide-title">DETALHANDO O PROBLEMA</div><div class="accent-bar"></div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.1, 1], gap="large", vertical_alignment="top")
    with c1:
        exame_uri = _img_data_uri("exame_agentes.png")
        st.markdown(
            f"""
            <div style="background:#0c1c30;border:1px solid #1e3a5f;border-radius:8px;padding:18px 20px;">
              <img src="{exame_uri}" alt="Matéria Exame: Por que 74% das empresas já desligaram algum agente de IA que colocaram no ar" style="width:100%;height:auto;border-radius:6px;margin-bottom:14px;">
              <div style="color:#d8e0ea;font-size:0.95rem;line-height:1.58;">
                <p style="margin-bottom:10px;">
                  Segundo a pesquisa, falhas de governança estão entre os principais motivos para os recuos.
                  A exposição de informações pessoais de clientes aparece como um dos problemas mais citados,
                  seguida por respostas incorretas geradas pelos sistemas e riscos para a reputação das marcas.
                </p>
                <p style="margin-bottom:10px;">
                  Outro obstáculo é a <b>falta de auditabilidade</b>. Em alguns casos, a empresa não consegue
                  identificar com precisão por que o agente tomou determinada decisão ou produziu uma resposta.
                </p>
                <p style="margin-bottom:12px;">
                  Isso é especialmente relevante em sistemas que podem executar ações, e não apenas responder perguntas.
                  Um agente conectado a sistemas internos pode consultar informações, alterar registros ou encaminhar
                  solicitações. Um erro, portanto, pode ter consequências além de uma resposta inadequada.
                </p>
              </div>
              <div style="font-size:0.84rem;color:#94a3b8;border-top:1px solid rgba(255,255,255,0.12);padding-top:10px;">
                Fonte: <a href="https://exame.com/inteligencia-artificial/por-que-74-das-empresas-ja-desligaram-algum-agente-de-ia-que-colocaram-no-ar/" target="_blank" style="color:#38bdf8;text-decoration:underline;">Exame — Por que 74% das empresas já desligaram algum agente de IA que colocaram no ar</a>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="body-txt">
              <p>Modelos de Machine Learning e aplicações com LLMs raramente quebram com um erro HTTP 500 —
              eles continuam respondendo <b>HTTP 200</b> enquanto entregam previsões enviesadas, alucinações ou respostas fora de contexto.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

elif s == 5:
    c1, c2 = st.columns([1.15, 1], gap="large", vertical_alignment="top")
    with c1:
        gov_uri = _img_data_uri("ia_governanca_openai.png")
        st.markdown(
            f"""
            <div style="background:#0c1c30;border:1px solid #1e3a5f;border-radius:8px;padding:18px 20px;">
              <img src="{gov_uri}" alt="IA sem governança virou passivo jurídico" style="width:100%;height:auto;border-radius:6px;margin-bottom:14px;">
              <div style="color:#ffffff;font-size:1.12rem;font-weight:700;margin-bottom:8px;">
                O problema da IA sem governança nas empresas
              </div>
              <div style="color:#d8e0ea;font-size:0.93rem;line-height:1.55;">
                <p style="margin-bottom:10px;">
                  A maioria das organizações que adotam IA generativa enfrenta um vácuo de controle. Não há
                  visibilidade sobre <i>quais</i> dados estão sendo enviados aos modelos, <i>quem</i> está usando essas
                  ferramentas, nem <i>como</i> as respostas estão sendo geradas e consumidas. É o que se convencionou
                  chamar de <b>Shadow AI</b>: o uso descontrolado de ferramentas de IA fora do radar das equipes de
                  segurança e compliance.
                </p>
                <p style="margin-bottom:6px;">Os riscos concretos incluem:</p>
                <ul style="margin:0;padding-left:20px;line-height:1.55;">
                  <li>Vazamento de dados pessoais e sensíveis através de prompts (violação direta da LGPD).</li>
                  <li>Ataques de <i>prompt injection</i> que manipulam o modelo para revelar informações confidenciais ou gerar conteúdo proibido.</li>
                  <li><i>Excessive agency</i> — agentes de IA com permissões além do escopo previsto, acessando dados que não deveriam.</li>
                  <li>Respostas tóxicas, enviesadas ou perigosas chegando a clientes e usuários finais.</li>
                  <li>Impossibilidade de comprovar conformidade diante de reguladores e auditores.</li>
                </ul>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="white-box">
              <h3>Os modelos de IA perdem precisão após a implementação à medida que os dados mudam.</h3>
              <p>Um modelo de ML que inicialmente identificou quase todos os casos em risco teve sua taxa de acerto reduzida de <b>0,99 para 0,58</b> após a implementação, devido à mudança nos dados de entrada.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div style="text-align:center;font-size:1.15rem;color:#eef2f7;margin:6px 0;">Comparativo da taxa de acerto após mudança dos dados</div>', unsafe_allow_html=True)
        fig = go.Figure(
            go.Scatter(
                x=["Antes", "Depois"],
                y=[0.99, 0.58],
                mode="lines+markers+text",
                text=["0,99", "0,58"],
                textposition="top center",
                line=dict(color="#ef4444", width=3.5),
                marker=dict(size=11, color="#ef4444"),
                name="Degradação",
            )
        )
        fig.update_layout(
            height=290,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"),
            yaxis=dict(range=[0, 1.1], gridcolor="rgba(255,255,255,0.15)"),
            xaxis=dict(showgrid=False),
            margin=dict(l=20, r=20, t=24, b=20),
        )
        st.plotly_chart(fig, width="stretch")

elif s == 6:
    st.markdown('<div class="slide-title">SOLUÇÕES DA FERRAMENTA</div><div class="accent-bar"></div>', unsafe_allow_html=True)
    c1, c2 = st.columns([0.9, 1.6], gap="large", vertical_alignment="center")
    with c1:
        st.markdown('<div class="body-txt"><p>O Arize Phoenix é dividido em <b>três pilares claros</b> para o acompanhamento completo do modelo em produção:</p></div>', unsafe_allow_html=True)
    with c2:
        p1, p2, p3 = st.columns(3, gap="medium")
        p1.markdown('<div class="pillar-card"><h4>1. Tracing</h4><p>Rastreamento passo a passo via OpenTelemetry (latência, tokens, spans).</p></div>', unsafe_allow_html=True)
        p2.markdown('<div class="pillar-card"><h4>2. Evaluations</h4><p>Avaliação automatizada com LLM-as-a-judge e métricas de qualidade.</p></div>', unsafe_allow_html=True)
        p3.markdown('<div class="pillar-card"><h4>3. Drift &amp; Embeddings</h4><p>Análise UMAP 2D/3D para detectar clusters problemáticos e drift.</p></div>', unsafe_allow_html=True)

elif s == 7:
    c1, c2 = st.columns([1.05, 1], gap="large", vertical_alignment="center")
    with c1:
        st.markdown(
            """
            <div class="trace-box">
              <div style="color:#94a3b8;margin-bottom:8px;">Waterfall de Execução (OpenInference / OTel)</div>
              <div class="span-bar"><span>Chain: RAG_Pipeline</span><span>1.42 s</span></div>
              <div class="span-bar ret"><span>Retriever: VectorSearch (k=5)</span><span>0.19 s</span></div>
              <div class="span-bar ret"><span>Reranker: CrossEncoder</span><span>0.21 s</span></div>
              <div class="span-bar llm"><span>LLM: ChatCompletion (842 tok)</span><span>1.02 s</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown('<div class="slide-title">TRACING &amp; SPANS</div><div class="accent-bar"></div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="body-txt">
              <p><u><b>O que faz:</b></u> Registra cada chamada, entrada, saída, metadados, latência e consumo de tokens usando o padrão aberto <b>OpenTelemetry</b>.</p>
              <p><u><b>Quando usar:</b></u> Para depurar gargalos de latência, inspecionar exatamente quais documentos um sistema RAG recuperou e auditar decisões de agentes.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

elif s == 8:
    c1, c2 = st.columns([1.05, 1], gap="large", vertical_alignment="center")
    with c1:
        st.markdown(
            """
            <div class="trace-box">
              <div style="display:flex;gap:36px;margin-bottom:16px;">
                <div><div style="font-size:2rem;font-weight:700;color:#6ee7b7;">45</div><div style="color:#94a3b8;">PASS (Relevantes)</div></div>
                <div><div style="font-size:2rem;font-weight:700;color:#fca5a5;">3</div><div style="color:#94a3b8;">FAIL (Alucinação)</div></div>
              </div>
              <div class="eval-row"><span>HallucinationEvaluator · Trace #912</span><span class="badge-pass">PASS (0.98)</span></div>
              <div class="eval-row"><span>RAGRelevanceEvaluator · Trace #913</span><span class="badge-fail">FAIL (0.31)</span></div>
              <div class="eval-row"><span>ToxicityEvaluator · Trace #914</span><span class="badge-pass">PASS (0.99)</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown('<div class="slide-title">EVALUATIONS (EVALS)</div><div class="accent-bar"></div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="body-txt">
              <p><u><b>O que faz:</b></u> Executa avaliadores pré-prontos (<b>LLM-as-a-judge</b> ou métricas determinísticas) que classificam cada resposta como PASS/FAIL ou geram um score.</p>
              <p><u><b>Quando usar:</b></u> Validação contínua de alucinação, relevância de contexto no RAG, toxicidade e testes de regressão antes de alterar prompts ou modelos.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

elif s == 9:
    c1, c2 = st.columns([1.05, 1], gap="large", vertical_alignment="center")
    with c1:
        rng = np.random.default_rng(42)
        ref_x, ref_y = rng.normal(0, 0.7, 60), rng.normal(0, 0.7, 60)
        cur_x = np.concatenate([rng.normal(0.1, 0.75, 45), rng.normal(2.6, 0.4, 20)])
        cur_y = np.concatenate([rng.normal(0.1, 0.75, 45), rng.normal(2.3, 0.4, 20)])
        fig_u = go.Figure()
        fig_u.add_trace(go.Scatter(x=ref_x, y=ref_y, mode="markers", name="Referência (Treino)", marker=dict(color="#38bdf8", size=7, opacity=0.75)))
        fig_u.add_trace(go.Scatter(x=cur_x, y=cur_y, mode="markers", name="Produção (Cluster Drift)", marker=dict(color="#ef4444", size=8, opacity=0.85)))
        fig_u.update_layout(
            title="Projeção UMAP 2D de Embeddings",
            height=360, paper_bgcolor="rgba(13,19,28,0.9)", plot_bgcolor="rgba(13,19,28,0.9)",
            font=dict(color="#e2e8f0"), margin=dict(l=15, r=15, t=40, b=15),
        )
        st.plotly_chart(fig_u, width="stretch")
    with c2:
        st.markdown('<div class="slide-title">DRIFT &amp; EMBEDDINGS</div><div class="accent-bar"></div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="body-txt">
              <p><u><b>O que faz:</b></u> Projeta embeddings de texto, imagem ou features em 2D/3D (UMAP) e calcula métricas como <b>distância euclidiana, cosseno e PSI</b>.</p>
              <p><u><b>Quando usar:</b></u> Descobrir rapidamente novos padrões de perguntas dos usuários ou regiões do espaço de dados onde a acurácia caiu.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

elif s == 10:
    st.markdown('<div class="slide-title">COMO FUNCIONA</div><div class="accent-bar"></div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.05, 1], gap="large", vertical_alignment="center")
    with c1:
        st.markdown(
            """
            <div class="body-txt">
              <p><b>O Arize Phoenix sobe um servidor local (ou container)</b> com <code>px.launch_app()</code> e recebe traces via OpenTelemetry ou DataFrames do Pandas com embeddings.</p>
              <p>Não é preciso instrumentar tudo manualmente: <b>basta ativar os auto-instrumentadores OpenInference</b> para OpenAI, LangChain, LlamaIndex, LiteLLM ou Bedrock.</p>
              <p>Também permite salvar <b>Datasets de experimentos</b>, comparar versões de prompts lado a lado e exportar tudo em Parquet/JSON.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div style="background:#7f1d2a;border:1px solid #be123c;border-radius:12px;padding:24px;color:#ffe4e6;">
              <div style="display:flex;gap:18px;font-weight:700;margin-bottom:16px;border-bottom:1px solid rgba(255,255,255,0.2);padding-bottom:8px;">
                <span style="border-bottom:2px solid #fff;">Traces</span>
                <span style="opacity:0.7;">Evals</span>
                <span style="opacity:0.7;">Embeddings</span>
              </div>
              <div class="eval-row" style="background:rgba(0,0,0,0.25);border-color:transparent;"><span>OpenTelemetry Collector</span><span class="badge-pass">Ativo :6006</span></div>
              <div class="eval-row" style="background:rgba(0,0,0,0.25);border-color:transparent;"><span>Auto-Instrumentação</span><span class="badge-pass">OpenInference</span></div>
              <div class="eval-row" style="background:rgba(0,0,0,0.25);border-color:transparent;"><span>Cluster Drift Check</span><span class="badge-fail">Desvio +18%</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

elif s == 11:
    st.write("")
    st.markdown('<div class="slide-title-case">Demonstração Prática</div><div class="accent-bar"></div>', unsafe_allow_html=True)
    st.markdown('<p style="color:#38bdf8;font-size:1.15rem;font-weight:600;">https://colab.research.google.com/  (Notebook de Tracing + Evals + UMAP com Arize Phoenix)</p>', unsafe_allow_html=True)
    st.write("")
    if st.button("▶ Simular execução rápida do Phoenix aqui no slide"):
        st.success("`px.launch_app()` iniciado · 3 traces OpenTelemetry capturados · Drift de cluster analisado em 0.14s!")
    st.markdown('<div style="text-align:right;margin-top:48px;"><span class="colab-badge">Colab</span></div>', unsafe_allow_html=True)

elif s == 12:
    c1, c2 = st.columns([1.05, 1], gap="large", vertical_alignment="center")
    with c1:
        st.code(
            """import phoenix as px
from phoenix.evals import HallucinationEvaluator, OpenAIModel, llm_classify
from openinference.instrumentation.openai import OpenAIInstrumentor

# 1. Iniciar a UI local do Arize Phoenix
session = px.launch_app()

# 2. Instrumentar chamadas automaticamente via OpenTelemetry
OpenAIInstrumentor().instrument()

# 3. Avaliar respostas coletadas (LLM-as-a-judge)
eval_model = OpenAIModel(model="gpt-4o-mini")
resultados = llm_classify(
    dataframe=df_traces,
    template=HallucinationEvaluator(eval_model).template,
    model=eval_model,
    rails=["factual", "hallucinated"],
)""",
            language="python",
        )
    with c2:
        st.markdown('<div class="slide-title">VANTAGENS DE USO</div><div class="accent-bar"></div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="body-txt">
              <ul>
                <li>Unifica <b>tracing de agentes/RAG, avaliação automática (Evals) e análise de drift de embeddings</b> em uma interface local leve, sem enviar dados sensíveis para terceiros.</li>
                <li>Baseado em <b>padrões abertos (OpenTelemetry / OpenInference)</b>, evitando <i>vendor lock-in</i> na instrumentação da aplicação.</li>
                <li>Excelente para <b>experimentação e comparação de prompts</b> usando datasets versionados.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

elif s == 13:
    c1, c2 = st.columns([1.05, 1], gap="large", vertical_alignment="center")
    with c1:
        st.markdown(
            """
            <div class="white-box" style="text-align:center;">
              <div style="display:inline-block;border:1px solid #991b1b;color:#991b1b;padding:6px 16px;border-radius:16px;font-weight:700;margin-bottom:14px;">
                Embedding / Cost Alert!
              </div>
              <p style="color:#334155;">Alto volume de traces sem <b>amostragem (sampling)</b> aumenta uso de disco/memória, e <b>LLM-as-a-judge</b> gera custo adicional de tokens.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown('<div class="slide-title">LIMITAÇÕES E BOAS PRÁTICAS</div><div class="accent-bar"></div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="body-txt">
              <p>Em produção de alto volume, armazenar 100% dos traces e embeddings em memória ou SQLite local não escala — recomenda-se usar <b>PostgreSQL</b> e configurar <b>amostragem (sampling)</b>.</p>
              <p>O uso intensivo de <b>LLM-as-a-judge</b> adiciona latência e custo de API; a boa prática é rodar evals de forma assíncrona em amostras ou combinar com heurísticas determinísticas.</p>
              <p>Para <b>ML tabular clássico puro</b> sem embeddings, ferramentas estatísticas como Evidently AI costumam ser mais diretas.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

elif s == 14:
    c1, c2 = st.columns([1, 1.1], gap="large", vertical_alignment="center")
    with c1:
        st.markdown('<div class="slide-title">CONCLUSÃO</div><div class="accent-bar"></div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="body-txt">
              <p><u><b>O Arize Phoenix fecha o ciclo de MLOps e LLMOps</b></u> garantindo que o trabalho do cientista e engenheiro de dados
              não termine no deploy, mas continue com visibilidade ponta a ponta sobre traces, custos, alucinações e drift.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div style="background:rgba(255,255,255,0.06);border:1px solid rgba(255,255,255,0.18);border-radius:8px;padding:30px;text-align:center;">
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:20px;color:#cbd5e1;font-size:0.88rem;">
                <div style="background:#0f172a;padding:14px;border-radius:6px;">Tracing &amp; Spans</div>
                <div style="background:#0f172a;padding:14px;border-radius:6px;">LLM-as-a-Judge</div>
                <div style="background:#0f172a;padding:14px;border-radius:6px;">UMAP Embeddings</div>
                <div style="background:#0f172a;padding:14px;border-radius:6px;">Prompt Datasets</div>
              </div>
              <div style="background:#0b3b66;color:#fff;padding:14px;border-radius:6px;font-family:monospace;font-size:1.35rem;font-weight:700;">
                pip install arize-phoenix
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

elif s == 15:
    st.markdown(
        """
        <div style="height:60vh;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;">
          <div style="font-size:3.2rem;font-weight:300;color:#ffffff;letter-spacing:1px;">Obrigado</div>
          <div class="accent-bar" style="margin:14px auto 0;"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------ Barra de navegação inferior
st.markdown('<div class="nav-footer">', unsafe_allow_html=True)
n1, n2, n3, n4 = st.columns([1.2, 1.2, 4, 1.5], vertical_alignment="center")
with n1:
    if st.button("‹ Anterior", disabled=(s <= 1), width="stretch"):
        ir_para(s - 1)
        st.rerun()
with n2:
    if st.button("Próximo ›", disabled=(s >= TOTAL_SLIDES), width="stretch"):
        ir_para(s + 1)
        st.rerun()
with n3:
    st.progress(s / TOTAL_SLIDES)
with n4:
    st.markdown(f'<div style="text-align:right;color:#94a3b8;font-size:0.92rem;">Slide <b>{s}</b> / {TOTAL_SLIDES}</div>', unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)
