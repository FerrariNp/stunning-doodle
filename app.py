import time
from datetime import datetime
import pandas as pd
import streamlit as st
from openai import OpenAI
from pypdf import PdfReader

st.set_page_config(
    page_title="Router IA - Manutenção & Automação",
    page_icon="⚙️",
    layout="wide",
)

# --- Funções Auxiliares ---
def get_secret(key: str) -> str:
    try:
        return st.secrets.get(key, "")
    except Exception:
        return ""

SYSTEM_PROMPT = """Você é um engenheiro especialista em manutenção e automação industrial, com foco em CLPs, IHMs, drives e redes industriais da Siemens e ABB.
Ao receber um relato de falha ou dúvida técnica:
1. Priorize as informações dos manuais carregados e do histórico de casos resolvidos fornecidos no contexto.
2. Liste de 3 a 5 hipóteses de causa raiz em ordem de probabilidade (da mais simples/comum de testar para a mais complexa).
3. Se faltarem dados críticos (estado dos LEDs da CPU/módulo, código no Diagnostic Buffer, falha no drive, rede Profibus/Profinet/ModuleBus), faça perguntas objetivas.
4. Cite o manual ou caso histórico utilizado quando aplicável. Nunca invente códigos de erro ou parâmetros."""

# --- Estado da Sessão ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "logs" not in st.session_state:
    st.session_state.logs = []
if "pdf_context" not in st.session_state:
    st.session_state.pdf_context = ""
if "pdf_names" not in st.session_state:
    st.session_state.pdf_names = []
if "knowledge_base" not in st.session_state:
    st.session_state.knowledge_base = [
        {
            "equipamento": "Exemplo - CLP Siemens S7-1500",
            "sintoma": "LED ERROR piscando em vermelho após queda de energia",
            "causa_raiz": "Perda de comunicação Profinet com remota ET 200SP (cabo mal encaixado)",
            "solucao": "Verificado Diagnostic Buffer, reconectado cabo Profinet na porta X1P1 e feito reset de falha.",
        }
    ]

# --- Roteador com Fallback ---
def call_router(
    messages: list,
    gemini_key: str,
    groq_key: str,
    mode: str,
    gemini_model: str,
    groq_model: str,
):
    providers = []
    if mode == "Automático (Gemini → Groq)":
        if gemini_key:
            providers.append(("Gemini", gemini_model, "https://generativelanguage.googleapis.com/v1beta/openai/", gemini_key))
        if groq_key:
            providers.append(("Groq", groq_model, "https://api.groq.com/openai/v1", groq_key))
    elif mode == "Apenas Gemini" and gemini_key:
        providers.append(("Gemini", gemini_model, "https://generativelanguage.googleapis.com/v1beta/openai/", gemini_key))
    elif mode == "Apenas Groq" and groq_key:
        providers.append(("Groq", groq_model, "https://api.groq.com/openai/v1", groq_key))

    if not providers:
        raise ValueError("Nenhuma chave de API configurada para o modo selecionado.")

    errors = []
    for idx, (name, model, base_url, api_key) in enumerate(providers):
        start = time.time()
        try:
            client = OpenAI(api_key=api_key, base_url=base_url)
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.3,
            )
            elapsed = round(time.time() - start, 2)
            usage = resp.usage
            in_tokens = getattr(usage, "prompt_tokens", 0) or 0
            out_tokens = getattr(usage, "completion_tokens", 0) or 0
            status = "Fallback" if idx > 0 else "OK"

            st.session_state.logs.insert(0, {
                "Hora": datetime.now().strftime("%H:%M:%S"),
                "Provedor": name,
                "Modelo": model,
                "Status": status,
                "Tokens Entrada": in_tokens,
                "Tokens Saída": out_tokens,
                "Latência (s)": elapsed,
            })
            return resp.choices[0].message.content, name, model, status, elapsed
        except Exception as e:
            errors.append(f"**{name} ({model})**: {e}")
            st.session_state.logs.insert(0, {
                "Hora": datetime.now().strftime("%H:%M:%S"),
                "Provedor": name,
                "Modelo": model,
                "Status": "Erro",
                "Tokens Entrada": 0,
                "Tokens Saída": 0,
                "Latência (s)": round(time.time() - start, 2),
            })

    raise RuntimeError("Todos os provedores falharam:\n\n" + "\n\n".join(errors))

# --- Barra Lateral ---
with st.sidebar:
    st.title("⚙️ Configuração")

    gemini_key = get_secret("GEMINI_API_KEY")
    groq_key = get_secret("GROQ_API_KEY")

    if not gemini_key:
        gemini_key = st.text_input("Gemini API Key", type="password")
    else:
        st.success("Gemini API Key carregada via Secrets")

    if not groq_key:
        groq_key = st.text_input("Groq API Key (Fallback)", type="password")
    else:
        st.success("Groq API Key carregada via Secrets")

    router_mode = st.selectbox(
        "Modo do Roteador",
        ["Automático (Gemini → Groq)", "Apenas Gemini", "Apenas Groq"],
    )

    gemini_model = st.selectbox(
        "Modelo Gemini",
        ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-hydrogen"],
    )

    groq_model = st.selectbox(
        "Modelo Groq (Fallback)",
        ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
    )

    st.divider()
    st.subheader("📄 Manuais Públicos (PDF)")
    uploaded_files = st.file_uploader(
        "Suba manuais da Siemens/ABB",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        texts = []
        names = []
        for f in uploaded_files:
            try:
                reader = PdfReader(f)
                if reader.is_encrypted:
                    reader.decrypt("")
                content = "\n".join(page.extract_text() or "" for page in reader.pages)
                texts.append(f"--- MANUAL: {f.name} ---\n{content[:15000]}")
                names.append(f.name)
            except Exception as e:
                st.error(f"Não foi possível ler '{f.name}': {e}")
        st.session_state.pdf_context = "\n\n".join(texts)
        st.session_state.pdf_names = names
        if names:
            st.caption(f"Carregados: {', '.join(names)}")

    if st.button("Limpar Chat"):
        st.session_state.messages = []
        st.rerun()

# --- Área Principal ---
tab_chat, tab_base, tab_metrics = st.tabs([
    "💬 Diagnóstico (ABB / Siemens)",
    "🧠 Base de Casos Resolvidos",
    "📊 Painel do Roteador",
])

# ABA 1: CHAT
with tab_chat:
    st.caption("⚠️ Demonstrativo em nuvem: utilize apenas manuais públicos e cenários genéricos.")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])

    if prompt := st.chat_input("Descreva o alarme, sintoma ou código de erro do CLP/Drive..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        kb_text = "\n".join(
            f"- Equipamento: {c['equipamento']} | Sintoma: {c['sintoma']} | Causa Raiz: {c['causa_raiz']} | Solução: {c['solucao']}"
            for c in st.session_state.knowledge_base
        )
        full_system = f"{SYSTEM_PROMPT}\n\n### HISTÓRICO DE CASOS RESOLVIDOS:\n{kb_text}"
        if st.session_state.pdf_context:
            full_system += f"\n\n### TRECHOS DE MANUAIS CARREGADOS:\n{st.session_state.pdf_context}"

        api_messages = [{"role": "system", "content": full_system}] + [
            {"role": m["role"], "content": m["content"]} for m in st.session_state.messages
        ]

        with st.chat_message("assistant"):
            with st.spinner("Consultando roteador de IA..."):
                try:
                    reply, prov, model, status, elapsed = call_router(
                        api_messages,
                        gemini_key,
                        groq_key,
                        router_mode,
                        gemini_model,
                        groq_model,
                    )
                    meta = f"Roteado via **{prov}** (`{model}`) • Status: **{status}** • {elapsed}s"
                    st.markdown(reply)
                    st.caption(meta)
                    st.session_state.messages.append({"role": "assistant", "content": reply, "meta": meta})
                except Exception as e:
                    st.error(f"Erro na requisição: {e}")

# ABA 2: BASE DE CASOS RESOLVIDOS
with tab_base:
    st.subheader("Registrar Novo Caso Resolvido")
    st.caption("Casos salvos aqui são usados imediatamente como referência nas próximas perguntas do chat.")

    with st.form("novo_caso", clear_on_submit=True):
        col1, col2 = st.columns(2)
        equip = col1.text_input("Equipamento / Linha", placeholder="Ex: ABB AC 800M / Siemens S7-1200")
        sintoma = col2.text_input("Sintoma / Alarme", placeholder="Ex: Falha de comunicação Profibus")
        causa = st.text_input("Causa Raiz Confirmada")
        solucao = st.text_area("Solução Aplicada")
        if st.form_submit_button("Salvar na Base"):
            if equip and sintoma and solucao:
                st.session_state.knowledge_base.append({
                    "equipamento": equip,
                    "sintoma": sintoma,
                    "causa_raiz": causa,
                    "solucao": solucao,
                })
                st.success("Caso adicionado à base de conhecimento!")
            else:
                st.warning("Preencha pelo menos Equipamento, Sintoma e Solução.")

    st.divider()
    st.subheader("Casos Cadastrados")
    st.dataframe(pd.DataFrame(st.session_state.knowledge_base), use_container_width=True)

# ABA 3: PAINEL DO ROTEADOR
with tab_metrics:
    logs_df = pd.DataFrame(st.session_state.logs)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total de Requisições", len(logs_df))
    c2.metric("Tokens de Entrada", int(logs_df["Tokens Entrada"].sum()) if not logs_df.empty else 0)
    c3.metric("Tokens de Saída", int(logs_df["Tokens Saída"].sum()) if not logs_df.empty else 0)
    avg_lat = round(logs_df["Latência (s)"].mean(), 2) if not logs_df.empty else 0
    c4.metric("Latência Média", f"{avg_lat}s")

    st.subheader("Requisições Recentes")
    if not logs_df.empty:
        st.dataframe(logs_df, use_container_width=True)
    else:
        st.info("Envie uma mensagem no chat para visualizar as métricas do roteador.")
        
