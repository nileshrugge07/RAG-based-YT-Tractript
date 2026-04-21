from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama


def build_rag(transcript_data):

    # combine text with timestamps
    docs = []
    for item in transcript_data:
        docs.append(f"{item['text']} (time:{item['start']})")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )

    chunks = splitter.split_text(" ".join(docs))

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_texts(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    llm = Ollama(model="tinyllama", temperature=0.2)

    return retriever, llm


def ask_question(retriever, llm, question):

    docs = retriever.get_relevant_documents(question)

    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
Answer using context.
Also return timestamp if available.

Context:
{context}

Question:
{question}

Answer with timestamp:
"""

    return llm.invoke(prompt)