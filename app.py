import streamlit as st
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.llms import HuggingFacePipeline
from transformers import pipeline

# === Configuration ===
persist_directory = r"C:\Users\visha\OneDrive\Desktop\Chatbot\vit_vector_db"

# === Load Embedding and Vector Store ===
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectordb = Chroma(persist_directory=persist_directory, embedding_function=embedding)
retriever = vectordb.as_retriever(search_kwargs={"k": 3})

# === Load Upgraded Language Model (FLAN-T5 Large) ===
llm_pipeline = pipeline(
    "text2text-generation",
    model="google/flan-t5-large",
    tokenizer="google/flan-t5-large",
    max_length=512,
    do_sample=True,
    temperature=0.3,
    top_k=50,
    top_p=0.95
)
llm = HuggingFacePipeline(pipeline=llm_pipeline)

# === RetrievalQA Chain ===
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# === Streamlit App UI ===
st.set_page_config(page_title="🎓 VIT Chatbot", page_icon="🎓", layout="centered")

st.markdown("""
    <div style='text-align: center; padding-top: 2rem; padding-bottom: 1rem;'>
        <h1 style='color: #4CAF50;'>🎓 VIT Chatbot</h1>
        <p style='font-size: 18px;'>Ask anything about <strong>VIT Vellore</strong> or <strong>VIT Chennai</strong>!</p>
    </div>
""", unsafe_allow_html=True)

st.markdown("---")

query = st.text_input("💬 Type your question below:")

if query:
    with st.spinner("🔍 Searching for the answer..."):
        answer = qa_chain.run(query)

    st.markdown(f"""
        <div style='background-color: #f0f9ff; padding: 1rem; border-radius: 10px; box-shadow: 0 0 10px rgba(0,0,0,0.05); margin-top: 1rem;'>
            <h4 style='color: #333;'>✅ Answer:</h4>
            <p style='font-size: 17px; color: #222;'>{answer}</p>
        </div>
    """, unsafe_allow_html=True)
