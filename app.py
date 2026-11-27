
import streamlit as st
import requests
from ddgs import DDGS

# ---------------- CONFIGURATION ----------------

OLLAMA_URL = "http://localhost:11434/api/chat"
# MODEL = "qwen2.5:1.5b"
MODEL = "qwen2.5:0.5b"
# MODEL = "llama3:latest"

MAX_HISTORY = 4
MAX_TOKENS = 512
CPU_THREADS = 2

SYSTEM_PROMPT = """
You are a helpful general-purpose AI assistant.

Answer questions from any subject, including:
technology, education, science, mathematics, programming,
troubleshooting, business, history and general knowledge.

Instructions:
1. Understand the user's actual problem.
2. Give a clear and detailed explanation.
3. Provide numbered steps to solve problems.
4. Include examples wherever useful.
5. Explain technical terms simply.
6. Include precautions where relevant.
7. If information is uncertain, say so.
8. Never invent facts, sources or instructions.
9. Use headings and lists to organize answers.
10. End with a useful conclusion.

Make answers understandable to beginners.
"""

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Local AI Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 My Local AI Assistant")
st.caption("Powered by Ollama | CPU Optimized")

# ---------------- WEB SEARCH ----------------

def search_web(query):

    try:
        with DDGS() as ddgs:
            results = list(
                ddgs.text(query, max_results=4)
            )

        return results

    except Exception:
        return []


# ---------------- IMAGE SEARCH ----------------

def search_images(query):

    try:
        with DDGS() as ddgs:
            results = list(
                ddgs.images(query, max_results=4)
            )

        return results

    except Exception:
        return []


# ---------------- VIDEO SEARCH ----------------

def search_videos(query):

    try:
        with DDGS() as ddgs:
            results = list(
                ddgs.videos(query, max_results=3)
            )

        return results

    except Exception:
        return []


# ---------------- LOCAL AI ENGINE ----------------

def ask_ai(question, context):

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    # Keep only a small amount of conversation history.
    for item in context[-MAX_HISTORY:]:
        messages.append(item)

    messages.append({
        "role": "user",
        "content": question
    })

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "keep_alive": "0",
        "options": {
            "num_thread": CPU_THREADS,
            "num_ctx": 2048,
            "num_predict": MAX_TOKENS,
            "temperature": 0.4
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=600
    )

    response.raise_for_status()

    return response.json()["message"]["content"]


# ---------------- CHAT HISTORY ----------------

if "history" not in st.session_state:
    st.session_state.history = []

if st.button("Clear conversation"):
    st.session_state.history = []
    st.rerun()

# Display previous messages.
for item in st.session_state.history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])


# ---------------- USER QUESTION ----------------

question = st.chat_input("Ask me anything...")

if question:

    st.session_state.history.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:
            with st.spinner("Thinking..."):

                # Retrieve supporting information.
                web_results = search_web(question)

                research = ""

                for result in web_results:
                    title = result.get("title", "")
                    body = result.get("body", "")
                    url = result.get("href", "")

                    research += (
                        f"\nTitle: {title}"
                        f"\nInformation: {body}"
                        f"\nSource: {url}\n"
                    )

                # Add research context to the question.
                enhanced_question = question

                if research:
                    enhanced_question += (
                        "\n\nSupporting web research:"
                        + research
                        + "\nUse these sources carefully. "
                        "Distinguish retrieved information "
                        "from your own knowledge."
                    )

                answer = ask_ai(
                    enhanced_question,
                    st.session_state.history[:-1]
                )

                st.markdown(answer)

                # Save the answer.
                st.session_state.history.append({
                    "role": "assistant",
                    "content": answer
                })

            # ---------------- SOURCES ----------------

            if web_results:
                with st.expander("🌐 Supporting web sources"):
                    for result in web_results:
                        st.markdown(
                            f"- [{result.get('title', 'Source')}]"
                            f"({result.get('href', '')})"
                        )

            # ---------------- IMAGES ----------------

            with st.expander("🖼️ Related images"):
                images = search_images(question)

                if images:
                    cols = st.columns(2)

                    for i, item in enumerate(images):
                        image_url = item.get("thumbnail") or item.get("image")
                        with cols[i % 2]:
                            if image_url:
                                st.image(
                                    image_url,
                                    caption=item.get("title", "Image")
                                )

                            if item.get("url"):
                                st.markdown(
                                    f"[Open image source]({item['url']})"
                                )
                else:
                    st.info("No images found.")

            # ---------------- VIDEOS ----------------

            with st.expander("🎬 Related videos"):
                videos = search_videos(question)

                if videos:
                    for video in videos:
                        title = video.get("title", "Video")
                        url = video.get("content") or video.get("url")

                        if url:
                            st.markdown(f"- [{title}]({url})")
                else:
                    st.info("No videos found.")

        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot connect to Ollama. "
                "Please start the Ollama service."
            )

        except Exception as error:
            st.error(f"An error occurred: {error}")
