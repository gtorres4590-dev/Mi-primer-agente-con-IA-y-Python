import streamlit as st
from openai import OpenAI
from PyPDF2 import PdfReader
import os
import numpy as np
import json

# ----------------------------
# CONFIGURACIÓN
# ----------------------------
client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

st.set_page_config(page_title="Chat con PDF", page_icon="📄")
st.title("📄 Chat inteligente + PDF")

# ----------------------------
# FUNCIONES
# ----------------------------

def extract_pdf_text(pdf):
    reader = PdfReader(pdf)
    text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content + "\n"
    return text


def chunk_text(text, chunk_size=500):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks


def create_embeddings(chunks):
    embeddings = []
    for chunk in chunks:
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=chunk
        )
        embeddings.append(response.data[0].embedding)
    return embeddings


def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def search(query, chunks, embeddings, top_k=3):
    query_embedding = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    ).data[0].embedding

    scores = []

    for i, emb in enumerate(embeddings):
        score = cosine_similarity(query_embedding, emb)
        scores.append((score, chunks[i]))

    scores.sort(reverse=True)

    return [chunk for _, chunk in scores[:top_k]]

# ----------------------------
# SUBIR PDF
# ----------------------------

VECTOR_FILE = "vector_store.json"

pdf = st.file_uploader("Sube un PDF", type="pdf")

if pdf:

    if "vector_store" not in st.session_state:

        with st.spinner("Procesando PDF..."):

            if os.path.exists(VECTOR_FILE):

                with open(VECTOR_FILE) as f:
                    data = json.load(f)

                chunks = data["chunks"]
                embeddings = data["embeddings"]

            else:

                text = extract_pdf_text(pdf)

                chunks = chunk_text(text)
                embeddings = create_embeddings(chunks)

                with open(VECTOR_FILE, "w") as f:
                    json.dump({
                        "chunks": chunks,
                        "embeddings": embeddings
                    }, f)

            st.session_state.vector_store = {
                "chunks": chunks,
                "embeddings": embeddings
            }

        st.success("PDF procesado correctamente")



# ----------------------------
# MEMORIA DE CONVERSACIÓN
# ----------------------------

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "system",
            "content": "Eres un asistente general, amable."
        }
    ]

# ----------------------------
# CHAT
# ----------------------------
# Mostrar historial del chat

for message in st.session_state.messages:
    if message["role"] != "system":
        with st.chat_message(message["role"]):
            st.write(message["content"])

question = st.chat_input("Haz una pregunta")

if question:

    # Guardar y mostrar pregunta del usuario en el historial
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    st.session_state.messages.append(
    {"role": "user", "content": question}
)    

    # Preparar prompt: RAG si existe vector_store, o simple si no
    if "vector_store" in st.session_state:
        chunks = st.session_state.vector_store["chunks"]
        embeddings = st.session_state.vector_store["embeddings"]

        context_chunks = search(question, chunks, embeddings)
        context = "\n\n".join(context_chunks)

        prompt = f"""
Responde la pregunta usando la información del contexto cuando sea relevante.

Contexto:
{context}

Pregunta:
{question}
"""
    else:
        prompt = question

    # Llamada al modelo con STREAMING
    # -> fijarse en la indentación: el bloque 'with' debe contener todo el streaming
    with st.chat_message("assistant"):

        placeholder = st.empty()      # contenedor que iremos actualizando
        full_text = ""                # acumulador de la respuesta

        # Asegúrate de usar 'create' (no 'creat') y stream=True
        messages = st.session_state.messages + [
            {"role": "user", "content": prompt}
        ]
        stream = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.2,
            stream=True
        )

        # Iterar por los chunks que devuelve el stream y mostrarlos progresivamente
        for chunk in stream:
            # según el SDK la ruta para el texto parcial suele ser chunk.choices[0].delta.content
            # hacemos una comprobación segura
            content = None
            try:
                content = chunk.choices[0].delta.content
            except Exception:
                # si la estructura es tipo dict, intentamos otra forma
                try:
                    content = chunk["choices"][0]["delta"].get("content")
                except Exception:
                    content = None

            if content:
                full_text += content
                placeholder.markdown(full_text)

        # al terminar, guardar la respuesta completa en el historial
        st.session_state["messages"].append({"role": "assistant", "content": full_text})