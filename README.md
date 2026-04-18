# 🎥 YouTube Chatbot (RAG with LangChain + Groq)

An AI-powered chatbot that lets you **chat with any YouTube video** using its transcript.
Instead of watching the full video, simply ask questions and get instant, context-aware answers ⚡

---

## 🚀 Features

* 📄 Extracts transcript from YouTube videos
* ✂️ Splits text into meaningful chunks
* 🧠 Converts text into embeddings (vector representation)
* 🔍 Uses FAISS for fast similarity search
* 🤖 Retrieval-Augmented Generation (RAG) pipeline
* ⚡ Fast responses powered by Groq LLM

---

## 🛠️ Tech Stack

* Python
* LangChain
* FAISS (Vector Database)
* Groq API (LLM)
* YouTube Transcript API

---

## 🧠 How It Works

1. Fetch video transcript
2. Split into smaller chunks
3. Convert chunks into embeddings
4. Store in FAISS vector database
5. Retrieve relevant context for a query
6. Generate answer using LLM

---

## ▶️ How to Run

### 1️⃣ Clone the repository

```bash
git clone https://github.com/Udayy08/Youtube_ChatBot.git
cd Youtube_ChatBot
```

### 2️⃣ Create virtual environment

```bash
python -m venv venv
source venv/Scripts/activate   # Git Bash (Windows)
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Setup environment variables

Create a `.env` file in the root folder:

```env
GROQ_API_KEY=your_api_key_here
```

---

### 5️⃣ Run the chatbot

```bash
python youtube_chatbot.py
```

---

## 💬 Example Usage

```text
Enter YouTube Video ID: Gfr50f6ZBvo

You: What is this video about?
Bot: The video discusses...

You: Summarize the video
Bot: ...
```

---

## ⚠️ Notes

* Some videos may not have transcripts available
* Ensure your API key is valid
* Do NOT upload your `.env` file to GitHub

---

## 📌 Future Improvements

* 🌐 Streamlit Web UI
* 🔗 Accept full YouTube URL instead of ID
* 🎯 Better response formatting
* 🧾 Chat history support
* 🧩 Develop a Chrome Extension for seamless in-page chatbot interaction on YouTube, eliminating the need to switch between applications

---

## 🙌 Acknowledgements

Built using LangChain ecosystem and Groq API.

---

## ⭐ If you like this project

Give it a star ⭐ on GitHub!
