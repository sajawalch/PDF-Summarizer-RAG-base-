import os
import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# Import history-aware tools from langchain_classic
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# 1. Page Configuration & UI Title
st.set_page_config(page_title="Chat with your PDF", page_icon="📚")
st.title("📚 Chat with your PDF")
st.caption("Ask questions about your ingested document with continuous conversation memory.")

# 2. Secure your API Key
os.environ["OPENAI_API_KEY"] = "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"

# 3. Cache the heavy setup so it only runs ONCE
@st.cache_resource
def load_rag_chain(vector_store_path="faiss_index"):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    if not os.path.exists(vector_store_path):
        return None

    # Load local index
    vector_store = FAISS.load_local(
        vector_store_path, 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    # Prompt to turn context into standalone queries
    contextualize_q_system_prompt = (
        "Given a chat history and the latest user question "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history. Do NOT answer the question, "
        "just reformulate it if needed and otherwise return it as is."
    )
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)
    
    # Prompt for final answers
    qa_system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, just say that you don't know.\n\n"
        "Context:\n{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    return create_retrieval_chain(history_aware_retriever, question_answer_chain)


# Initialize our RAG pipeline
rag_chain = load_rag_chain()

if rag_chain is None:
    st.error("❌ 'faiss_index' folder not found! Please run your Ingestion pipeline script first to process your PDF.")
else:
    # 4. Initialize LangChain UI history and Streamlit display history if they don't exist
    if "langchain_messages" not in st.session_state:
        st.session_state.langchain_messages = []  # Holds HumanMessage and AIMessage objects for LangChain
    if "ui_messages" not in st.session_state:
        st.session_state.ui_messages = []         # Holds dictionaries for rendering beautiful bubbles

    # 5. Display existing chat history on rerun
    for msg in st.session_state.ui_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # 6. React to new user input
    if user_query := st.chat_input("Ask something about your PDF..."):
        
        # Display user message in UI immediately
        with st.chat_message("user"):
            st.markdown(user_query)
        st.session_state.ui_messages.append({"role": "user", "content": user_query})
        
        # Generate the response using our cached chain
        with st.chat_message("assistant"):
            with st.spinner("Analyzing document..."):
                response = rag_chain.invoke({
                    "input": user_query,
                    "chat_history": st.session_state.langchain_messages
                })
                answer = response["answer"]
                st.markdown(answer)
                
        # Append to both session state histories to remember context on the next rerun
        st.session_state.ui_messages.append({"role": "assistant", "content": answer})
        st.session_state.langchain_messages.extend([
            HumanMessage(content=user_query),
            AIMessage(content=answer)
        ])