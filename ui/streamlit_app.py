# ui/streamlit_app.py

import streamlit as st
import httpx
import asyncio
import uuid
import sys
import os
import json

# --- Path Setup ---
# Add the project root to the Python path to allow imports from `backend`
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# FIXED: Import the correct models for request and streaming
from backend.utils.models import InvokeRequest, StreamChunk

# --- Configuration ---
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8003")

# --- Streamlit Page Setup ---
st.set_page_config(page_title="GitHub Agent", layout="wide")
st.title("🤖 GitHub Agent")

# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.info(f"New conversation started with Thread ID: `{st.session_state.thread_id}`")
    st.session_state.messages.append({"role": "assistant", "content": "Hello! I am a GitHub expert. How can I assist you today?"})

# --- UI Display ---
# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Backend Communication ---
async def stream_agent_response(user_query: str, thread_id: str):
    """Streams the agent's response and updates the UI in real-time."""
    
    # Use placeholders for real-time updates
    thinking_expander = st.expander("🤔 Agent is thinking...")
    thinking_placeholder = thinking_expander.empty()
    answer_placeholder = st.empty()
    
    thinking_content = ""
    answer_content = ""

    try:
        async with httpx.AsyncClient(timeout=None) as client:
            request = InvokeRequest(query=user_query, thread_id=thread_id)
            async with client.stream("POST", f"{BACKEND_URL}/invoke", json=request.model_dump()) as response:
                response.raise_for_status() # Raise exception for 4xx/5xx errors

                # Process the stream of Server-Sent Events (SSE)
                buffer = ""
                async for chunk in response.aiter_text():
                    buffer += chunk
                    while "\n\n" in buffer:
                        event_data, buffer = buffer.split("\n\n", 1)
                        if not event_data.startswith("data:"):
                            continue

                        json_string = event_data.removeprefix("data: ")
                        if json_string == "[DONE]":
                            return answer_content

                        # FIXED: Parse the new StreamChunk model
                        try:
                            chunk_obj = StreamChunk.model_validate_json(json_string)

                            # IMPROVED: Simplified logic based on the event type
                            if chunk_obj.event == "agent_tool_planning":
                                tools = chunk_obj.data.get('tools', [])
                                thinking_content += f"- **Planning to use tool(s):** `{', '.join(tools)}`\n"
                            
                            elif chunk_obj.event == "tool_output":
                                tool_name = chunk_obj.data.get('tool_name', 'Unknown Tool')
                                output = chunk_obj.data.get('output', 'No output.')
                                # Use a detail expander for potentially large tool outputs
                                thinking_content += f"- **Output from `{tool_name}`:**\n"
                                thinking_content += f"  ```\n{json.dumps(output, indent=2)}\n  ```\n"

                            elif chunk_obj.event in ["agent_response", "final_answer"]:
                                answer_content += chunk_obj.data.get("content", "")

                            elif chunk_obj.event == "error":
                                error_message = chunk_obj.data.get("message", "An unknown error occurred.")
                                st.error(f"Agent Error: {error_message}")
                                thinking_content += f"- **ERROR:** {error_message}\n"

                            # Update UI placeholders
                            thinking_placeholder.markdown(thinking_content)
                            answer_placeholder.markdown(answer_content + "▌") # Blinking cursor effect

                        except (json.JSONDecodeError, ValueError) as e:
                            #logger.error(f"Error parsing SSE data: {e} | Raw: {json_string}")
                            thinking_content += f"- **STREAM ERROR:** Could not parse data.\n"
                            thinking_placeholder.markdown(thinking_content)

    except httpx.ConnectError as e:
        st.error(f"Connection Error: Could not connect to the backend at `{BACKEND_URL}`. Is the server running?")
    except httpx.HTTPStatusError as e:
        st.error(f"HTTP Error: {e.response.status_code} - The backend returned an error.")
    except Exception as e:
        st.error(f"An unexpected error occurred: {str(e)}")
    
    # Final cleanup of the cursor
    answer_placeholder.markdown(answer_content)
    return answer_content

# --- Chat Input Logic ---
if user_prompt := st.chat_input("Ask about a GitHub repository..."):
    # Add user message to UI and history
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Get assistant response and display it
    with st.chat_message("assistant"):
        final_response = asyncio.run(stream_agent_response(user_prompt, st.session_state.thread_id))

    # Add the final assistant response to history
    if final_response:
        st.session_state.messages.append({"role": "assistant", "content": final_response})
        # Rerun to clear the temporary streaming placeholders and show the final state
        st.rerun()