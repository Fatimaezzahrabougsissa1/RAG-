# 📚 HESTIM · RAG Assistant

> **TP Distributed AI — Retrieval Augmented Generation**  
> Réalisé dans le cadre du cours d'IA Distribuée à **HESTIM**

---

## 🧠 C'est quoi le RAG ?

Le **RAG (Retrieval Augmented Generation)** est une technique qui permet à un LLM de répondre à des questions en se basant sur des documents fournis par l'utilisateur, plutôt que sur sa seule mémoire d'entraînement.

### Pipeline RAG en 6 étapes :

```
📄 PDF  →  ✂️ Chunks  →  🔢 Embeddings  →  🗄️ ChromaDB
                                                   ↓
👤 Question  →  🔍 Recherche sémantique  →  📝 Prompt + Contexte  →  🤖 LLM  →  💬 Réponse
```

---

## 🚀 Installation

### 1. Cloner / télécharger le projet

```bash
cd TP2AGENTAI
```

### 2. Installer les dépendances

```bash
pip install streamlit pypdf langchain langchain-openai langchain-community langchain-text-splitters chromadb python-dotenv tiktoken
```

### 3. Configurer la clé OpenAI

Crée un fichier `.env` à la racine du projet :

```
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
```

### 4. Lancer l'application

```bash
python.exe -m streamlit run app.py
```

Ouvre ton navigateur sur : **http://localhost:8501**

---

## 🗂️ Structure du projet

```
TP2AGENTAI/
│
├── app.py                  # Application principale Streamlit
├── .env                    # Clé OpenAI (ne pas partager !)
├── requirements.txt        # Dépendances Python
├── README.md               # Ce fichier
│
├── pdfs/                   # Dossier pour vos documents PDF
│   └── ...
│
└── store/                  # Base vectorielle ChromaDB (auto-généré)
    └── ...
```

---

## 🖥️ Fonctionnalités

### 💬 Onglet 1 — RAG Chatbot
- Upload de plusieurs PDFs
- Indexation automatique en chunks de 512 tokens
- Embeddings via OpenAI (`text-embedding-3-small`)
- Stockage vectoriel avec **ChromaDB**
- Chat avec historique de conversation
- Réponses basées uniquement sur le contenu des documents

### 🖼️ Onglet 2 — Multimodal
- Upload d'une image (PNG, JPG, WEBP)
- Question sur l'image
- Analyse via **GPT-4o** (vision)

### 📊 Onglet 3 — Évaluation (LLM-as-a-Judge)
- Évaluation automatique de la qualité RAG
- **Groundedness** : la réponse est-elle ancrée dans le contexte ?
- **Relevance** : la réponse répond-elle bien à la question ?
- Score de 1 à 5 avec justification

---

## ⚙️ Technologies utilisées

| Composant | Technologie |
|-----------|-------------|
| Interface | Streamlit |
| LLM | GPT-4o (OpenAI) |
| Embeddings | text-embedding-3-small (OpenAI) |
| Vector Store | ChromaDB |
| PDF Reader | pypdf |
| Chunking | LangChain RecursiveCharacterTextSplitter |
| Framework | LangChain |

---

## 🔑 Modèles d'embeddings disponibles

| Modèle | Pages/dollar | Score MTEB | Max tokens |
|--------|-------------|------------|------------|
| text-embedding-3-small | 62 500 | 62.3% | 8 192 |
| text-embedding-3-large | 9 615 | 64.6% | 8 192 |
| text-embedding-ada-002 | 12 500 | 61.0% | 8 192 |

---

## 📌 Différences avec le code du cours

| Aspect | Cours (ENSET) | Ce projet (HESTIM) |
|--------|--------------|-------------------|
| Interface | 2 onglets basiques | 3 onglets avec thème HESTIM |
| Chat | Pas d'historique | Historique complet en bulles |
| Évaluation | 1 métrique | 2 métriques simultanées |
| Design | Streamlit par défaut | CSS personnalisé bleu/or |
| Sidebar | Simple | Résumé de l'index actif |

---

## 👨‍🎓 Auteur

**fatima ezzahra bougsissa**  
TP Intelligence Artificielle Distribuée — 2025/2026
