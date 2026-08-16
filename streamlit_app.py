import requests
import streamlit as st

st.set_page_config(page_title="FastAPI RAG Agent", page_icon="⚡", layout="centered")

DEFAULT_API_BASE_URL = "http://localhost:8000"


def get_health(api_base_url: str) -> dict:
    try:
        response = requests.get(f"{api_base_url}/health", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        return {"error": str(exc)}


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("Sources"):
        for source in sources:
            st.markdown(f"- [{source['title']}]({source['url']}) (relevance: {source['relevance']:.2f})")


with st.sidebar:
    st.header("Connection")
    api_base_url = st.text_input("API base URL", value=DEFAULT_API_BASE_URL, key="api_base_url")

    st.header("Knowledge base")
    health = get_health(api_base_url)
    if "error" in health:
        st.error(f"API unreachable: {health['error']}")
        st.caption("Start it with: `uvicorn src.api:app --port 8000`")
    else:
        st.metric("Indexed chunks", health.get("document_count", "?"))
        st.caption(f"Collection: {health.get('collection')}")
        st.caption(f"Embedding model: {health.get('embedding_model')}")
        st.caption(f"LLM model: {health.get('llm_model')}")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

st.title("⚡ FastAPI Docs Assistant")
st.caption(
    "Ask questions about the FastAPI documentation. Answers are grounded in retrieved "
    "docs and generated entirely locally via Ollama."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources(message.get("sources", []))

question = st.chat_input("Ask a question about FastAPI...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{api_base_url}/ask", json={"question": question}, timeout=120
                )
            except requests.RequestException as exc:
                st.error(f"Could not reach the API at {api_base_url}: {exc}")
                st.stop()

        if response.status_code == 429:
            st.warning("Rate limit exceeded — please wait a moment before asking again.")
        elif not response.ok:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            st.error(f"Request failed ({response.status_code}): {detail}")
        else:
            data = response.json()
            st.markdown(data["answer"])
            render_sources(data.get("sources", []))
            st.session_state.messages.append(
                {"role": "assistant", "content": data["answer"], "sources": data.get("sources", [])}
            )
