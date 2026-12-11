# 🤖 Multimodal RAG Chatbot with OCR, Vector Search, and Gemini Integration

A powerful **Streamlit-based AI chatbot** that performs **multimodal Retrieval-Augmented Generation (RAG)** by combining the following:
- 🧠 **Google Gemini LLM**
- 🧾 **Mistral OCR API**
- 📄 **PDF, DOCX, TXT, Image** ingestion
- 🔍 **Vector Search using Pinecone**
- 💬 **Chat Memory with Airtable**
- 📸 **Multimodal inputs with deep embedding + OCR pipeline**

> 🌐 Live Demo: [Streamlit App](https://rag-chatbot-n3m296qczrmhwobmgy2yew.streamlit.app/)

---

## 📸 Interface Screenshot

![Chatbot Screenshot](https://drive.google.com/uc?id=1VxOMtXx67shcMxFjKisRazK8QKJYn5sV)

---

## 🏗️ System Architecture (Step-by-Step)

1. **User Interface (Streamlit):**  
   Users interact with a clean, chat-style interface to upload files and ask questions.

2. **Document Upload Handling:**  
   - Accepts `.pdf`, `.docx`, `.txt`, `.jpg`, `.png` files.  
   - Image or scanned files are processed using **Mistral OCR**.  
   - Text-based files are loaded using **LangChain loaders**.

3. **Text Chunking:**  
   Documents are split into smaller overlapping chunks using `RecursiveCharacterTextSplitter`.

4. **Embedding Generation:**  
   Each chunk is embedded using `sentence-transformers` (`all-MiniLM-L6-v2` model).

5. **Vector Storage in Pinecone:**  
   Embeddings and corresponding chunks are stored in a **Pinecone** vector index.

6. **Chat Input from User:**  
   Users enter a prompt/question in the chat input box.

7. **Contextual Retrieval (RAG):**  
   If RAG is enabled:
   - The prompt is embedded.
   - Pinecone retrieves top-k semantically similar chunks as context.

8. **Prompt Construction:**  
   Combines:
   - Retrieved context
   - Chat history from Airtable
   - Raw uploaded text

9. **Gemini LLM Response:**  
   The full prompt is sent to **Google Gemini** (via `google-generativeai`).  
   The LLM generates a context-aware answer.

10. **Output & Storage:**  
    - The assistant's reply is displayed in the chat.  
    - The interaction (prompt, reply, metadata, embedding) is saved to **Airtable**.

---

## 📌 Key Features

- 🔍 **RAG Pipeline**: Combine vector search with context-aware Gemini LLM.
- 📑 **Document Support**: Upload and extract text from `.pdf`, `.docx`, `.txt`, `.jpg`, `.png`.
- 🧠 **Mistral OCR**: OCR processing for scanned images or PDFs.
- 📚 **Vector Store with Pinecone**: Efficient semantic chunk search.
- 🧾 **Airtable Chat Memory**: Persistent, structured storage of messages with embeddings.
- 🔁 **Conversation Threading**: Session-based multi-turn conversation history.
- 🧪 **Model Selector**: Switch Gemini model versions on the fly.
- 🎯 **Lightweight & Modular**: Easy to extend with new models or tools.

---

## ⚙️ Tech Stack

- `streamlit` — Web app UI
- `google-generativeai` — Gemini LLM APIs
- `mistralai` — OCR APIs from Mistral
- `pyairtable` — Airtable for memory and logging
- `pinecone-client` — Vector DB for semantic search
- `sentence-transformers` — Embedding generation
- `langchain` — Chunking, Doc parsing, schema

---


---

## 🤖 Daily Automated Update

Last Updated: 22/10/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 23/10/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 24/10/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 25/10/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 26/10/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 27/10/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 28/10/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 29/10/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 30/10/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 31/10/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 1/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 2/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 3/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 4/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 5/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 6/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 7/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 8/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 9/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 10/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 11/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 12/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 13/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 14/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 15/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 16/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 17/11/2026, 9:00:25 am


---

## 🤖 Daily Automated Update

Last Updated: 18/11/2026, 9:00:26 am


---

## 🤖 Daily Automated Update

Last Updated: 19/11/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 20/11/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 21/11/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 22/11/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 23/11/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 24/11/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 25/11/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 26/11/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 27/11/2026, 9:00:36 am


---

## 🤖 Daily Automated Update

Last Updated: 28/11/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 29/11/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 30/11/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 1/12/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 2/12/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 3/12/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 4/12/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 5/12/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 6/12/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 7/12/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 8/12/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 9/12/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 10/12/2026, 9:00:35 am


---

## 🤖 Daily Automated Update

Last Updated: 11/12/2026, 9:00:35 am
