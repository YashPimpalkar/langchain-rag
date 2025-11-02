import os 
from dotenv import load_dotenv

from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma as ChromaCommunity

load_dotenv()

working_dir = os.path.dirname(os.path.abspath(__file__))
embedding = HuggingFaceEmbeddings()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3,
)

def process_document_to_chroma_db(file_name):
    loader = UnstructuredPDFLoader(f"{working_dir}/{file_name}")
    document = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200
        )
    texts = text_splitter.split_documents(document)
    
    vectorstore = Chroma.from_documents(
        documents=texts,
        embedding=embedding,
        persist_directory=f"{working_dir}/doc_vectorestore"
        )
    return 0


from langchain_community.vectorstores import Chroma

# def answer_questions(user_question):
#     # Load the vector store
#     vector_store = Chroma(
#         persist_directory=f"{working_dir}/doc_vectorestore",
#         embedding_function=embedding
#     )

#     # Create a retriever with MMR search
#     retriever = vector_store.as_retriever(
#         search_type="mmr",
#         search_kwargs={"k": 1, "fetch_k": 10}
#     )

#     # Perform the query
#     results = retriever.invoke(user_question)

#     # Format the output
#     formatted_results = []
#     if results:
#         for i, doc in enumerate(results, start=1):
#             formatted_results.append({
#                 "document_number": i,
#                 "source": doc.metadata.get("source", "Unknown"),
#                 "content": doc.page_content.strip()
#             })
#     else:
#         formatted_results.append({
#             "message": "⚠️ No documents found for the query."
#         })

#     # Return results instead of printing
#     return formatted_results


def answer_questions(user_question):
    # Load Chroma vector store
    vector_store = ChromaCommunity(
        persist_directory=f"{working_dir}/doc_vectorestore",
        embedding_function=embedding
    )

    # Create retriever with MMR for diversity
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 3, "fetch_k": 10}
    )

    # Retrieve documents
    results = retriever.invoke(user_question)
    if not results:
        return {"final_answer": "⚠️ No relevant documents found.", "context_documents": []}

    # Format retrieved context
    context_parts = []
    for i, doc in enumerate(results, start=1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "N/A")
        content = doc.page_content.strip()
        context_parts.append(
            f"📄 Document {i} | Source: {source} | Page: {page}\n{content}"
        )
    combined_context = "\n\n---\n\n".join(context_parts)

    # System prompt for Groq
    system_prompt = f"""
You are an advanced AI assistant using RAG (Retrieval-Augmented Generation).
Answer the question based only on the provided context.
If the answer isn't in the context, say:
"The information is not available in the provided documents."

### Context:
{combined_context}

Question: {user_question}
"""

    # Run LLM chain
    prompt = ChatPromptTemplate.from_template(system_prompt)
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({})

    # Return structured output
    formatted_results = [
        {
            "document_number": i + 1,
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "N/A"),
            "content": doc.page_content.strip()
        }
        for i, doc in enumerate(results)
    ]

    return {
        "final_answer": answer,
        "context_documents": formatted_results
    }