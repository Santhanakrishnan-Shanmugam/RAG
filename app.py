import streamlit as st
import os
from vector_store import VectorStore
from llm_qa import LLMQA, SimpleQA
import config

# Initialize Streamlit app
st.set_page_config(page_title="RAG multi-model")

# Initialize session state
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'qa_system' not in st.session_state:
    st.session_state.qa_system = None
if 'loaded' not in st.session_state:
    st.session_state.loaded = False
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Check if the vector store and model are already loaded
if not st.session_state.loaded:
    faiss_file = os.path.join(config.VECTOR_STORE_PATH, "index.faiss")
    if os.path.exists(faiss_file) or os.path.exists(f"{config.VECTOR_STORE_PATH}.faiss"):
        with st.spinner("Loading pre-processed data..."):
            try:
                # Initialize the vector store and load the data
                vector_store = VectorStore(model_name=config.EMBEDDING_MODEL)
                vector_store.load(config.VECTOR_STORE_PATH)
                st.session_state.vector_store = vector_store

                # Initialize the QA system
                try:
                    qa_system = LLMQA(model_name=config.LLM_MODEL)
                    st.session_state.qa_system = qa_system
                except Exception as e:
                    st.warning(f"Using simple QA (LLM model failed to load): {e}")
                    st.session_state.qa_system = SimpleQA()

                # Update the session state to show data is loaded
                st.session_state.loaded = True

            except Exception as e:
                st.error(f"Error loading data: {e}")
                st.session_state.loaded = False

# Streamlit page layout
st.title("Multi-Modal RAG")
st.markdown("Ask questions about the Qatar IMF Report")

# Sidebar: File status
with st.sidebar:
    st.header("File Status")

    if st.session_state.loaded:
        st.success("Ready to use")

        if st.session_state.vector_store:
            total = len(st.session_state.vector_store.chunks)
            text_count = sum(1 for c in st.session_state.vector_store.chunks if c['type'] == 'text')
            table_count = sum(1 for c in st.session_state.vector_store.chunks if c['type'] == 'table')
            image_count = sum(1 for c in st.session_state.vector_store.chunks if c['type'] == 'image')

            st.markdown(f"Total Chunks: {total}")
            st.markdown(f"Text Chunks: {text_count}")
            st.markdown(f"Tables: {table_count}")
            st.markdown(f"Images: {image_count}")

        st.markdown("---")
        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.experimental_rerun()
    else:
        st.error("Data Not Found!")
        st.markdown("---")
        st.subheader("Setup Required")
        st.markdown("""
        Please run the following commands:
        
        **Step 1: Process Document**
        ```bash
        python process_document.py
        ```

        **Step 2: Create Embeddings**
        ```bash
        python create_embeddings.py
        ```

        **Step 3: Restart App**
        ```bash
        streamlit run app.py
        ```
        """)

# Main chat interface
if st.session_state.loaded:
    st.markdown("---")
    
    # Display previous chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "citations" in message:
                with st.expander("📎 View Citations"):
                    for cite in message["citations"]:
                        st.markdown(
                            f"**{cite['source']}** | "
                            f"Type: {cite['type']} | "
                            f"Relevance: {cite['relevance_score']:.3f}"
                        )

    # User query input
    query = st.chat_input("Ask a question about the document...")
    
    if query:
        # Store the user's query in chat history
        st.session_state.chat_history.append({"role": "user", "content": query})

        # Display user's message
        with st.chat_message("user"):
            st.markdown(query)

        # Generate the assistant's response
        with st.chat_message("assistant"):
            with st.spinner("Searching and generating answer..."):
                search_results = st.session_state.vector_store.search(query, k=5)
                
                # Get the answer from the QA system
                result = st.session_state.qa_system.generate_answer_with_citations(query, search_results)
                
                st.markdown(result['answer'])
                
                # Display citations
                with st.expander("View Citations"):
                    for cite in result['citations']:
                        st.markdown(
                            f"**{cite['source']}** | "
                            f"Type: {cite['type']} | "
                            f"Relevance: {cite['relevance_score']:.3f}"
                        )
                
                # Append the assistant's response to the chat history
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": result['answer'],
                    "citations": result['citations']
                })
else:
    st.info("Follow steps to load the data.")
    st.markdown("""
    Step 1: python process_document.py
    ### Step 2: python create_embeddings.py
    ### Step 3: streamlit run app.py
    """)
