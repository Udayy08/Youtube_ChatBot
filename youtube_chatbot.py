import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

# -------------------------------
# Imports
# -------------------------------
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# -------------------------------
# Step 1: Get Transcript
# -------------------------------
def get_transcript(video_id):
    try:
        api = YouTubeTranscriptApi()
        transcript_list = api.fetch(video_id)
        transcript = " ".join([chunk.text for chunk in transcript_list])
        return transcript
    except TranscriptsDisabled:
        print("No captions available for this video.")
        return None

# -------------------------------
# Step 2: Split Text
# -------------------------------
def split_text(transcript):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    return splitter.create_documents([transcript])

# -------------------------------
# Step 3: Create Vector Store
# -------------------------------
def create_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store

# -------------------------------
# Step 4: Create LLM + Prompt
# -------------------------------
def create_chain(vector_store):
    retriever = vector_store.as_retriever(
        search_type='similarity',
        search_kwargs={'k': 4}
    )

    llm = ChatGroq(
        model='llama-3.1-8b-instant',
        temperature=0.2,
        groq_api_key=groq_api_key
    )

    prompt = ChatPromptTemplate.from_template("""
    You are a helpful assistant.
    Answer ONLY from the provided transcript context.
    If the content is insufficient, just say you don't know.

    {context}
    Question: {question}
    """)

    def format_docs(retrieved_docs):
        return "\n\n".join(doc.page_content for doc in retrieved_docs)

    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough()
    })

    parser = StrOutputParser()

    main_chain = parallel_chain | prompt | llm | parser

    return main_chain

# -------------------------------
# Main Function
# -------------------------------
def main():
    video_id = input("Enter YouTube Video ID: ")

    print("\nFetching transcript...")
    transcript = get_transcript(video_id)

    if not transcript:
        return

    print("Processing text...")
    chunks = split_text(transcript)

    print("Creating vector store...")
    vector_store = create_vector_store(chunks)

    print("Setting up chatbot...")
    chain = create_chain(vector_store)

    print("\n✅ Chatbot Ready! Type 'exit' to quit.\n")

    while True:
        query = input("You: ")

        if query.lower() == "exit":
            print("Goodbye!")
            break

        response = chain.invoke(query)
        print("Bot:", response)
        print("-" * 50)


# -------------------------------
# Run
# -------------------------------
if __name__ == "__main__":
    main()
