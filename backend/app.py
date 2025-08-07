import uvicorn
import logging
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import AIMessage, ToolMessage

# Import custom modules
# FIXED: Use the refactored setup_logger function
from utils.logger import setup_logger
from agents.agent import ReactGraphAgent
# FIXED: Import the new StreamChunk model along with others
from utils.models import InvokeRequest, StreamChunk

# --- Global Variables ---
# Use a global logger instance
logger = setup_logger("main_app")

# --- Lifespan Management ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages the application's lifespan. Initializes the agent on startup.
    """
    logger.info("Application startup...")

    # IMPROVED: Define the MCP server configuration here for clarity.
    mcp_config = {
        "github": {
            "transport": "streamable_http",
            "url": "http://127.0.0.1:9002/mcp/",
        }
    }
    # FIXED: Pass logger and config to the agent constructor.
    app.agent = ReactGraphAgent(logger, mcp_config=mcp_config)
    await app.agent.initiate()
    logger.info("Agent initialized successfully.")

    yield

    # FIXED: The agent has no close() method. No cleanup needed.
    logger.info("Application shutdown.")

# --- FastAPI App ---
app = FastAPI(title="MCP Agent Server", lifespan=lifespan)

# IMPROVEMENT: Add CORS middleware to allow frontend access.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict this to your frontend's domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Routes ---
@app.post("/invoke")
async def invoke_agent(request: Request, body: InvokeRequest):
    """
    Invokes the agent and streams its step-by-step thinking and execution process.
    """
    agent: ReactGraphAgent = request.app.agent

    async def generate_stream():
        """Generates Server-Sent Events from the agent's execution stream."""
        try:
            # IMPROVED: Streamlined logic for processing state changes.
            async for state_change in agent.stream_invoke(query=body.query, thread_id=body.thread_id):
                chunk = None

                # Check which node's output we have received
                if "agent" in state_change:
                    msg = state_change["agent"]["messages"][-1]
                    if msg.tool_calls:
                        chunk = StreamChunk(
                            event="agent_tool_planning",
                            data={"tools": [tc["name"] for tc in msg.tool_calls]}
                        )
                    else:
                        chunk = StreamChunk(event="agent_response", data={"content": msg.content})

                elif "tools" in state_change:
                    msg = state_change["tools"]["messages"][-1]
                    if isinstance(msg, ToolMessage):
                        chunk = StreamChunk(
                            event="tool_output",
                            data={"tool_name": msg.name, "output": msg.content}
                        )

                elif "__end__" in state_change:
                    final_msg = state_change["__end__"]["messages"][-1]
                    chunk = StreamChunk(event="final_answer", data={"content": final_msg.content})

                # Yield the chunk if one was created
                if chunk:
                    yield f"data: {chunk.model_dump_json()}\n\n"

        except Exception as e:
            logger.error(f"Error during agent stream for thread {body.thread_id}: {e}", exc_info=True)
            error_chunk = StreamChunk(event="error", data={"message": f"An unexpected error occurred: {e}"})
            yield f"data: {error_chunk.model_dump_json()}\n\n"
        finally:
            # Signal the end of the stream to the client
            yield "data: [DONE]\n\n"
            logger.info(f"Stream completed for thread {body.thread_id}")

    return StreamingResponse(generate_stream(), media_type="text/event-stream")

# --- Main ---
if __name__ == "__main__":
    # Note: Using reload=True is great for development, but should be False in production.
    uvicorn.run("app:app", host="127.0.0.1", port=8003, reload=True)