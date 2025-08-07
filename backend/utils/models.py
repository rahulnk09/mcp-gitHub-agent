# backend/utils/models.py

from typing import Annotated, TypedDict, Literal, List, Any, Dict
from pydantic import BaseModel, Field
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

# --- Graph State ---
class GraphState(TypedDict):
    """Defines the internal state of the agent graph."""
    messages: Annotated[List[AnyMessage], add_messages]
    iteration: int

# --- API Request Model ---
class InvokeRequest(BaseModel):
    """Defines the request model for invoking the agent."""
    query: str = Field(..., description="The user's query for the agent.")
    thread_id: str = Field(..., description="A unique identifier for the conversation thread.")

# --- Final Response Model (for non-streaming, if you ever add it) ---
class InvokeResponse(BaseModel):
    """
    Defines the final response model from a non-streaming agent invocation.
    This represents the complete, final answer from the agent.
    """
    response: Literal["success", "error"] = Field(
        ..., description="The final status of the agent's run."
    )
    content: str = Field(
        ..., description="The agent's final answer or an error message."
    )

# --- Streaming Model (This is the missing part) ---
class StreamChunk(BaseModel):
    """
    Defines the model for a single chunk of data in a streaming response.
    Each chunk represents a specific event in the agent's execution process.
    """
    event: Literal[
        "agent_start",
        "agent_tool_planning",
        "agent_response",
        "tool_execution_start",
        "tool_output",
        "final_answer",
        "error"
    ] = Field(..., description="The type of event this chunk represents.")
    data: Dict[str, Any] = Field(..., description="The data payload associated with the event.")