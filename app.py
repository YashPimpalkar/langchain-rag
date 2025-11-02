import os
import streamlit as st
from rag_utility import process_document_to_chroma_db, answer_questions

working_dir = os.getcwd()

st.set_page_config(page_title="PDF RAG with Groq", page_icon="💬")
st.title("📄 PDF Question Answering App (Groq + Chroma)")

uploaded_file = st.file_uploader("📤 Upload a PDF file", type="pdf")

if uploaded_file is not None:
    save_path = os.path.join(working_dir, uploaded_file.name)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    process_document_to_chroma_db(uploaded_file.name)
    st.success("✅ File uploaded and processed successfully!")

user_question = st.text_input("💬 Ask a question about the PDF document:")

if st.button("🔍 Get Answer"):
    if user_question:
        with st.spinner("Thinking..."):
            response = answer_questions(user_question)
        st.markdown("### 🧠 Final Answer:")
        st.write(response["final_answer"])

        with st.expander("📚 Retrieved Context Documents"):
            for doc in response["context_documents"]:
                st.markdown(f"**Document {doc['document_number']}** — {doc['source']}")
                st.markdown(f"> {doc['content'][:500]}...")
                st.divider()
    else:
        st.warning("⚠️ Please enter a question before clicking 'Get Answer'.")
