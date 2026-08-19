import uuid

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


def render_metadata(metadata: dict | None) -> None:
    if not metadata:
        return
    with st.expander("Agent details"):
        st.caption(
            f"Iterations: {metadata.get('agent_iterations', '?')} · "
            f"Retrieved chunks: {metadata.get('retrieval_count', '?')} · "
            f"Query rewrites: {metadata.get('query_rewrites', '?')} · "
            f"Cache hit: {metadata.get('cache_hit', '?')}"
        )


def stream_answer_chunks(api_base_url: str, question: str, session_id: str):
    with requests.post(
        f"{api_base_url}/ask/stream",
        json={"question": question, "session_id": session_id},
        stream=True,
        timeout=120,
    ) as response:
        response.raise_for_status()
        for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
            if chunk:
                yield chunk


with st.sidebar:
    st.header("Connection")
    api_base_url = st.text_input("API base URL", value=DEFAULT_API_BASE_URL, key="api_base_url")
    streaming_enabled = st.toggle("Stream answers", value=True)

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
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

st.title("⚡ FastAPI Docs Assistant")
st.caption(
    "Ask questions about the FastAPI documentation. An agent decides whether to search, "
    "rewrite the query, or answer directly, and generates answers grounded in retrieved "
    "docs entirely locally via Ollama."
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources(message.get("sources", []))
        render_metadata(message.get("metadata"))

question = st.chat_input("Ask a question about FastAPI...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if streaming_enabled:
            try:
                answer = st.write_stream(
                    stream_answer_chunks(api_base_url, question, st.session_state.session_id)
                )
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else None
                if status == 429:
                    st.warning("Rate limit exceeded — please wait a moment before asking again.")
                else:
                    st.error(f"Request failed ({status}): {exc}")
                st.stop()
            except requests.RequestException as exc:
                st.error(f"Could not reach the API at {api_base_url}: {exc}")
                st.stop()
            st.session_state.messages.append({"role": "assistant", "content": answer})
        else:
            with st.spinner("Thinking..."):
                try:
                    response = requests.post(
                        f"{api_base_url}/ask",
                        json={"question": question, "session_id": st.session_state.session_id},
                        timeout=120,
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
                render_metadata(data.get("metadata"))
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": data["answer"],
                        "sources": data.get("sources", []),
                        "metadata": data.get("metadata"),
                    }
                )
