import base64
import os
import streamlit as st
from pypdf import PdfReader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.messages import HumanMessage

load_dotenv(override=True)

# ─────────────────────────────────────────────
#  Configuration de la page
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="HESTIM · RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CSS personnalisé – thème HESTIM
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── Palette ─────────────────────────────── */
:root {
    --hestim-blue:   #1B3A6B;
    --hestim-gold:   #C8922A;
    --hestim-light:  #EEF2F8;
    --hestim-white:  #FFFFFF;
    --hestim-gray:   #6B7280;
    --hestim-dark:   #111827;
}

/* ── Fond global ─────────────────────────── */
.stApp {
    background: linear-gradient(135deg, #F0F4FA 0%, #E8EEF8 100%);
}

/* ── Sidebar ─────────────────────────────── */
[data-testid="stSidebar"] {
    background: var(--hestim-blue) !important;
    border-right: 3px solid var(--hestim-gold);
}
[data-testid="stSidebar"] * {
    color: #D1DCF0 !important;
}
[data-testid="stSidebar"] .stButton > button {
    background: var(--hestim-gold) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    width: 100% !important;
    padding: 0.6rem !important;
    transition: opacity 0.2s;
}
[data-testid="stSidebar"] .stButton > button:hover {
    opacity: 0.85 !important;
}

/* ── En-tête principal ───────────────────── */
.hestim-header {
    background: var(--hestim-blue);
    border-radius: 14px;
    padding: 1.4rem 2rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    gap: 1.2rem;
    border-left: 6px solid var(--hestim-gold);
    box-shadow: 0 4px 20px rgba(27,58,107,0.15);
}
.hestim-header h1 {
    color: white !important;
    font-size: 1.7rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
}
.hestim-header p {
    color: #A8C0E0 !important;
    font-size: 0.9rem !important;
    margin: 0.2rem 0 0 !important;
}

/* ── Bulles de chat ──────────────────────── */
.chat-container {
    display: flex;
    flex-direction: column;
    gap: 1rem;
    padding: 0.5rem 0;
}
.chat-bubble-user {
    background: var(--hestim-blue);
    color: white;
    border-radius: 18px 18px 4px 18px;
    padding: 0.75rem 1.1rem;
    max-width: 72%;
    align-self: flex-end;
    margin-left: auto;
    font-size: 0.95rem;
    line-height: 1.55;
    box-shadow: 0 2px 8px rgba(27,58,107,0.2);
}
.chat-bubble-bot {
    background: white;
    color: var(--hestim-dark);
    border-radius: 18px 18px 18px 4px;
    padding: 0.75rem 1.1rem;
    max-width: 78%;
    align-self: flex-start;
    font-size: 0.95rem;
    line-height: 1.6;
    border: 1px solid #D1DCF0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}
.chat-role {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    opacity: 0.65;
    margin-bottom: 0.3rem;
    text-transform: uppercase;
}

/* ── Carte de statut ─────────────────────── */
.status-card {
    background: white;
    border-radius: 10px;
    padding: 0.8rem 1.1rem;
    border-left: 4px solid var(--hestim-gold);
    font-size: 0.88rem;
    color: var(--hestim-dark);
    margin: 0.6rem 0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}
.status-card.success { border-left-color: #22C55E; background: #F0FDF4; }
.status-card.error   { border-left-color: #EF4444; background: #FEF2F2; }
.status-card.info    { border-left-color: var(--hestim-blue); background: var(--hestim-light); }

/* ── Zone de saisie ──────────────────────── */
.stTextInput > div > div > input {
    border-radius: 10px !important;
    border: 2px solid #D1DCF0 !important;
    padding: 0.6rem 1rem !important;
    font-size: 0.95rem !important;
    transition: border-color 0.2s;
}
.stTextInput > div > div > input:focus {
    border-color: var(--hestim-blue) !important;
    box-shadow: 0 0 0 3px rgba(27,58,107,0.1) !important;
}

/* ── Tabs ────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: transparent;
    border-bottom: 2px solid #D1DCF0;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0 !important;
    font-weight: 600 !important;
    color: var(--hestim-gray) !important;
    background: transparent !important;
    padding: 0.5rem 1.2rem !important;
}
.stTabs [aria-selected="true"] {
    background: var(--hestim-blue) !important;
    color: white !important;
}

/* ── Séparateur doré ─────────────────────── */
.gold-divider {
    height: 3px;
    background: linear-gradient(90deg, var(--hestim-gold), transparent);
    border-radius: 3px;
    margin: 1rem 0;
}

/* ── File uploader ───────────────────────── */
[data-testid="stFileUploader"] {
    border: 2px dashed #A8C0E0 !important;
    border-radius: 10px !important;
    background: rgba(255,255,255,0.5) !important;
}

/* ── Scrollbar messages ──────────────────── */
.messages-scroll {
    max-height: 420px;
    overflow-y: auto;
    padding-right: 0.5rem;
}
.messages-scroll::-webkit-scrollbar { width: 4px; }
.messages-scroll::-webkit-scrollbar-thumb {
    background: #A8C0E0;
    border-radius: 4px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Prompt template RAG
# ─────────────────────────────────────────────
PROMPT_TEMPLATE = """
Réponds à la question suivante en te basant UNIQUEMENT sur le contexte fourni.
Si la réponse n'est pas dans le contexte, réponds : "Je ne trouve pas cette information dans les documents."

<context>
{context}
</context>

<question>
{input}
</question>
"""

# ─────────────────────────────────────────────
#  Fonctions utilitaires
# ─────────────────────────────────────────────
def image_to_data_url(file):
    data = file.read()
    file.seek(0)
    ext = "png"
    if hasattr(file, "name") and file.name:
        name = file.name.lower()
        if name.endswith(".jpg") or name.endswith(".jpeg"):
            ext = "jpeg"
        elif name.endswith(".webp"):
            ext = "webp"
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:image/{ext};base64,{b64}"


def ensure_openai_key():
    if "openai" in st.secrets and "api_key" in st.secrets["openai"]:
        os.environ["OPENAI_API_KEY"] = st.secrets["openai"]["api_key"]
        return st.secrets["openai"]["api_key"]
    key = os.getenv("OPENAI_API_KEY", "")
    if key:
        return key
    return None


def test_api_key(embed_model: str):
    try:
        OpenAIEmbeddings(model=embed_model).embed_query("ping")
        return True, "Clé OpenAI valide ✓"
    except Exception as e:
        return False, f"Clé invalide : {e}"


def build_retriever(pdf_files, embed_model: str):
    content = ""
    for pdf in pdf_files:
        reader = PdfReader(pdf)
        for page in reader.pages:
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            content += text

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=512, chunk_overlap=16
    )
    chunks = splitter.split_text(content)

    embedding_model = OpenAIEmbeddings(model=embed_model)
    vector_store = Chroma.from_texts(
        chunks,
        embedding_model,
        collection_name="hestim_rag_collection",
    )
    return vector_store.as_retriever(search_kwargs={"k": 5}), len(chunks)


def status_box(msg, kind="info"):
    icons = {"info": "ℹ️", "success": "✅", "error": "❌"}
    st.markdown(
        f'<div class="status-card {kind}">{icons.get(kind,"ℹ️")} {msg}</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
#  En-tête principal
# ─────────────────────────────────────────────
st.markdown("""
<div class="hestim-header">
    <div style="font-size:2.5rem">📚</div>
    <div>
        <h1>HESTIM · RAG Assistant</h1>
        <p>Retrieval Augmented Generation — Interrogez vos documents avec l'IA</p>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown('<div class="gold-divider"></div>', unsafe_allow_html=True)

    # Clé API
    key_loaded = ensure_openai_key()
    if key_loaded:
        st.markdown(
            f'<div class="status-card success">Clé chargée (…{key_loaded[-4:]})</div>',
            unsafe_allow_html=True,
        )
        with st.expander("🔑 Modifier la clé"):
            new_key = st.text_input("Nouvelle clé", type="password", placeholder="sk-...")
            if new_key:
                os.environ["OPENAI_API_KEY"] = new_key.strip()
    else:
        api_key = st.text_input("🔑 Clé OpenAI", type="password", placeholder="sk-...")
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key.strip()

    st.markdown("---")

    # Modèle d'embeddings
    embed_choice = st.selectbox(
        "🧩 Modèle d'embeddings",
        ["text-embedding-3-small", "text-embedding-3-large", "text-embedding-ada-002"],
        index=0,
    )

    if st.button("🔍 Vérifier la clé"):
        if not ensure_openai_key():
            st.error("Aucune clé trouvée.")
        else:
            ok, msg = test_api_key(embed_choice)
            if ok:
                st.success(msg)
            else:
                st.error(msg)

    st.markdown("---")

    # Upload PDFs
    st.markdown("### 📄 Documents PDF")
    pdf_docs = st.file_uploader(
        "Chargez vos PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if pdf_docs:
        st.markdown(f"**{len(pdf_docs)} fichier(s) chargé(s)**")
        for f in pdf_docs:
            size_kb = round(len(f.getvalue()) / 1024)
            st.markdown(f"&nbsp;&nbsp;📄 `{f.name}` — {size_kb} KB")

    if st.button("⚡ Indexer les PDFs"):
        if not pdf_docs:
            st.warning("Ajoutez au moins un PDF.")
        elif not ensure_openai_key():
            st.error("Clé OpenAI manquante.")
        else:
            with st.spinner("Indexation en cours…"):
                try:
                    retriever, n_chunks = build_retriever(pdf_docs, embed_choice)
                    st.session_state["retriever"] = retriever
                    st.session_state["n_chunks"] = n_chunks
                    st.session_state["pdf_names"] = [f.name for f in pdf_docs]
                    st.success(f"✅ {n_chunks} chunks indexés !")
                except Exception as e:
                    st.error(f"Erreur : {e}")

    # Résumé indexation
    if "retriever" in st.session_state:
        st.markdown("---")
        st.markdown("### 📊 Index actif")
        st.markdown(f"- **Chunks :** {st.session_state.get('n_chunks', '?')}")
        st.markdown(f"- **Modèle :** `{embed_choice}`")
        for name in st.session_state.get("pdf_names", []):
            st.markdown(f"- 📄 `{name}`")

    st.markdown("---")
    st.markdown(
        "<small style='opacity:0.5'>HESTIM · TP Distributed AI · 2024-2025</small>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────
#  Contenu principal — Tabs
# ─────────────────────────────────────────────
tab_rag, tab_multimodal, tab_eval = st.tabs(["💬 RAG Chatbot", "🖼️ Multimodal", "📊 Évaluation"])

# ══════════════════════════════════════════════
#  TAB 1 : RAG Chatbot
# ══════════════════════════════════════════════
with tab_rag:

    # Initialisation historique
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    col_chat, col_info = st.columns([3, 1])

    with col_chat:
        st.markdown("### 💬 Conversation")

        # Affichage des messages
        if not st.session_state["chat_history"]:
            st.markdown("""
            <div style="text-align:center;padding:2.5rem;color:#9CA3AF;">
                <div style="font-size:3rem">🤖</div>
                <p style="font-size:1rem;margin-top:0.5rem;">
                    Indexez vos PDFs puis posez votre première question.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            chat_html = '<div class="messages-scroll"><div class="chat-container">'
            for msg in st.session_state["chat_history"]:
                if msg["role"] == "user":
                    chat_html += f"""
                    <div style="display:flex;justify-content:flex-end;">
                        <div class="chat-bubble-user">
                            <div class="chat-role">Vous</div>
                            {msg["content"]}
                        </div>
                    </div>"""
                else:
                    chat_html += f"""
                    <div style="display:flex;justify-content:flex-start;">
                        <div class="chat-bubble-bot">
                            <div class="chat-role" style="color:var(--hestim-blue);">Assistant RAG</div>
                            {msg["content"]}
                        </div>
                    </div>"""
            chat_html += "</div></div>"
            st.markdown(chat_html, unsafe_allow_html=True)

        st.markdown('<div class="gold-divider"></div>', unsafe_allow_html=True)

        # Saisie de la question
        with st.form("question_form", clear_on_submit=True):
            q_col, btn_col = st.columns([5, 1])
            with q_col:
                question = st.text_input(
                    "Votre question",
                    placeholder="Ex : Quels sont les avantages du RAG ?",
                    label_visibility="collapsed",
                )
            with btn_col:
                submitted = st.form_submit_button("Envoyer ➤", use_container_width=True)

        if submitted and question:
            if "retriever" not in st.session_state:
                status_box("Veuillez d'abord indexer vos PDFs.", "error")
            elif not ensure_openai_key():
                status_box("Clé OpenAI manquante.", "error")
            else:
                st.session_state["chat_history"].append(
                    {"role": "user", "content": question}
                )
                with st.spinner("Recherche et génération en cours…"):
                    llm = ChatOpenAI(model="gpt-4o", temperature=0)
                    docs = st.session_state["retriever"].invoke(question)
                    context = ". ".join([d.page_content for d in docs])
                    prompt = PROMPT_TEMPLATE.format(context=context, input=question)
                    resp = llm.invoke(prompt)
                    answer = resp.content

                st.session_state["chat_history"].append(
                    {"role": "assistant", "content": answer}
                )
                st.rerun()

    with col_info:
        st.markdown("### ℹ️ Pipeline RAG")
        steps = [
            ("1️⃣", "Requête utilisateur"),
            ("2️⃣", "Embedding requête"),
            ("3️⃣", "Recherche sémantique"),
            ("4️⃣", "Chunks pertinents"),
            ("5️⃣", "Prompt + contexte"),
            ("6️⃣", "Réponse LLM"),
        ]
        for icon, label in steps:
            st.markdown(
                f'<div class="status-card info" style="margin:4px 0;padding:0.5rem 0.8rem;">'
                f'{icon} <span style="font-size:0.82rem">{label}</span></div>',
                unsafe_allow_html=True,
            )

        if st.button("🗑️ Effacer la conversation"):
            st.session_state["chat_history"] = []
            st.rerun()

# ══════════════════════════════════════════════
#  TAB 2 : Multimodal
# ══════════════════════════════════════════════
with tab_multimodal:
    st.markdown("### 🖼️ Analyse multimodale — Image + Texte")

    col_img, col_result = st.columns([1, 1])

    with col_img:
        image = st.file_uploader(
            "Chargez une image",
            type=["png", "jpg", "jpeg", "webp"],
            key="mm_image",
        )
        if image:
            st.image(image, caption="Image chargée", use_container_width=True)

    with col_result:
        q_mm = st.text_input(
            "Votre question sur l'image",
            placeholder="Ex : Décris ce schéma en détail.",
            key="mm_question",
        )
        analyze = st.button("🔍 Analyser l'image")

        if analyze:
            if not image:
                status_box("Chargez une image d'abord.", "error")
            elif not q_mm:
                status_box("Posez une question sur l'image.", "error")
            elif not ensure_openai_key():
                status_box("Clé OpenAI manquante.", "error")
            else:
                with st.spinner("Analyse en cours…"):
                    llm_mm = ChatOpenAI(model="gpt-4o", temperature=0)
                    data_url = image_to_data_url(image)
                    message = HumanMessage(content=[
                        {"type": "text", "text": q_mm},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ])
                    resp_mm = llm_mm.invoke([message])

                st.markdown("**Réponse :**")
                st.markdown(
                    f'<div class="chat-bubble-bot" style="max-width:100%">{resp_mm.content}</div>',
                    unsafe_allow_html=True,
                )

# ══════════════════════════════════════════════
#  TAB 3 : Évaluation LLM-as-a-judge
# ══════════════════════════════════════════════
with tab_eval:
    st.markdown("### 📊 Évaluation — LLM as a Judge")
    st.markdown(
        "Évaluez la qualité du système RAG selon deux critères : "
        "**pertinence du contexte** (groundedness) et **utilité de la réponse** (relevance)."
    )

    eval_question = st.text_input(
        "Question à évaluer",
        placeholder="Ex : Qu'est-ce que le RAG ?",
        key="eval_q",
    )

    groundedness_system = """
Vous êtes un juge d'IA chargé d'évaluer des réponses générées par un système RAG.
On vous présentera une question (###Question), le contexte (###Context) et la réponse (###Answer).

Critères d'évaluation (score de 1 à 5) :
1 — Métrique non respectée
2 — Respect limité
3 — Respect satisfaisant
4 — Respect en grande partie
5 — Respect total

Métrique : La réponse doit être dérivée UNIQUEMENT des informations du contexte.

Instructions :
- Analysez étape par étape.
- Justifiez votre score.
- Terminez par : Score : X/5
"""

    relevance_system = """
Vous êtes un juge d'IA chargé d'évaluer des réponses générées par un système RAG.
On vous présentera une question (###Question), le contexte (###Context) et la réponse (###Answer).

Critères d'évaluation (score de 1 à 5) :
1 — Métrique non respectée
2 — Respect limité
3 — Respect satisfaisant
4 — Respect en grande partie
5 — Respect total

Métrique : La réponse répond directement et complètement à la question posée.

Instructions :
- Analysez étape par étape.
- Justifiez votre score.
- Terminez par : Score : X/5
"""

    if st.button("⚖️ Lancer l'évaluation"):
        if not eval_question:
            status_box("Entrez une question à évaluer.", "error")
        elif "retriever" not in st.session_state:
            status_box("Indexez d'abord des PDFs.", "error")
        elif not ensure_openai_key():
            status_box("Clé OpenAI manquante.", "error")
        else:
            with st.spinner("Évaluation en cours…"):
                llm_eval = ChatOpenAI(model="gpt-4o", temperature=0)

                # Récupération du contexte + réponse RAG
                docs = st.session_state["retriever"].invoke(eval_question)
                context = ". ".join([d.page_content for d in docs])
                prompt = PROMPT_TEMPLATE.format(context=context, input=eval_question)
                rag_answer = llm_eval.invoke(prompt).content

                user_msg = f"""
###Question
{eval_question}

###Context
{context[:2000]}

###Answer
{rag_answer}
"""

                g_resp = llm_eval.invoke(groundedness_system + "\n\nUSER:\n" + user_msg)
                r_resp = llm_eval.invoke(relevance_system + "\n\nUSER:\n" + user_msg)

            col_g, col_r = st.columns(2)
            with col_g:
                st.markdown("#### 🎯 Groundedness")
                st.markdown(
                    f'<div class="chat-bubble-bot" style="max-width:100%;font-size:0.85rem">'
                    f'{g_resp.content.replace(chr(10), "<br>")}</div>',
                    unsafe_allow_html=True,
                )
            with col_r:
                st.markdown("#### 💡 Relevance")
                st.markdown(
                    f'<div class="chat-bubble-bot" style="max-width:100%;font-size:0.85rem">'
                    f'{r_resp.content.replace(chr(10), "<br>")}</div>',
                    unsafe_allow_html=True,
                )

            st.markdown("#### 📝 Réponse RAG générée")
            st.markdown(
                f'<div class="chat-bubble-bot">{rag_answer}</div>',
                unsafe_allow_html=True,
            )
