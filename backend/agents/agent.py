# backend/agents/agent.py

import logging
from langgraph.prebuilt import ToolNode
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

# Import custom modules
from utils.llm import get_llm
# Use the correct, simplified InvokeResponse model
from utils.models import GraphState, InvokeResponse
from utils.prompt import get_agentprompt

class ReactGraphAgent:
    def __init__(self, logger: logging.Logger, mcp_config: dict = None):
        self.llm = get_llm()
        self.tools = None
        self.logger = logger
        self.agent_graph = None
        self.tool_node_instance = None
        self.agent_prompt = get_agentprompt()
        self.mcp_config = mcp_config or {
            "github": {
                # Ensure this matches your server config, e.g., 'streamable_http'
                "transport": "streamable_http",
                "url": "http://127.0.0.1:9002/mcp/",
            }
        }

    async def get_tools(self):
        try:
            client = MultiServerMCPClient(self.mcp_config)
            self.tools = await client.get_tools()
            self.logger.info(f"Tools available to the agent: {len(self.tools) if self.tools else 0} tools loaded")
        except Exception as e:
            self.logger.error(f"Error getting tools: {e}", exc_info=True)
            self.tools = []
            raise RuntimeError(f"Tool loading failed: {str(e)}")

    async def _tool_execution_node(self, state: GraphState) -> dict:
        self.logger.info("Entering tool execution node...")
        try:
            if not self.tool_node_instance:
                self.logger.error("ToolNode not initialized. Agent must be initiated first.")
                return {"messages": [AIMessage(content="Error: Tools are not available or not configured correctly.")]}

            messages = state.get("messages", [])
            self.logger.info("Invoking tool node...")
            
            # The .ainvoke() method of ToolNode returns a list of ToolMessage objects.
            tool_messages = await self.tool_node_instance.ainvoke(messages)
            self.logger.info(f"Tool output received: {tool_messages}")
            
            # CRITICAL FIX: The return value MUST be a dictionary that matches the
            # structure of the GraphState. We wrap the list of tool messages
            # in a dictionary with the key "messages".
            return {"messages": tool_messages}

        except Exception as e:
            self.logger.error(f"Error in tool execution node: {e}", exc_info=True)
            # This error handling is good. It creates a ToolMessage with the error.
            last_message = state["messages"][-1]
            # It's safer to handle the case where there might be no tool calls
            tool_call_id = "error_no_tool_call_id"
            if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                 tool_call_id = last_message.tool_calls[0]['id']
            
            error_message = ToolMessage(
                content=f"Error executing tool: {e}",
                tool_call_id=tool_call_id,
            )
            return {"messages": [error_message]}

    def _should_continue(self, state: GraphState) -> str:
        # This function is correct.
        messages = state.get("messages", [])
        if not messages:
            self.logger.warning("No messages in state, ending conversation.")
            return END
        last_message = messages[-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            self.logger.info("Tool calls detected, routing to tools node.")
            return "tools"
        self.logger.info("No tool calls detected, ending conversation.")
        return END

    async def _agent(self, state: GraphState) -> dict:
        # This function is correct.
        self.logger.info("Entering agent node...")
        try:
            messages = state.get("messages", [])
            if not messages:
                self.logger.error("No messages in state for agent to process.")
                return {"messages": [AIMessage(content="I don't have any messages to respond to.")]}

            llm_with_tools = self.llm.bind_tools(self.tools) if self.tools else self.llm
            response = await llm_with_tools.ainvoke(messages)
            
            self.logger.info("Agent response generated successfully.")
            return {"messages": [response]}
        except Exception as e:
            self.logger.error(f"Error in agent node: {str(e)}", exc_info=True)
            return {"messages": [AIMessage(content="I encountered an error while processing your request. Please try again.")]}

    async def _compile_agent(self):
        # This function is correct.
        workflow = StateGraph(GraphState)
        workflow.add_node("agent", self._agent)
        workflow.add_node("tools", self._tool_execution_node)
        workflow.add_edge(START, "agent")
        workflow.add_conditional_edges(
            "agent",
            self._should_continue,
            {"tools": "tools", END: END}
        )
        workflow.add_edge("tools", "agent")
        memory_store = InMemorySaver()
        self.agent_graph = workflow.compile(checkpointer=memory_store)
        self.logger.info("Agent graph compiled successfully.")

    async def initiate(self):
        # This function is correct.
        try:
            self.logger.info("Initializing agent...")
            await self.get_tools()
            if not self.tools:
                self.logger.warning("No tools were loaded. The agent will run without tool-use capabilities.")
            
            self.tool_node_instance = ToolNode(self.tools)
            self.logger.info("Tool node instantiated.")
            
            await self._compile_agent()
            self.logger.info("Agent initialized successfully.")
        except Exception as e:
            self.logger.error(f"Error initializing agent: {str(e)}", exc_info=True)
            raise RuntimeError(f"Agent initialization failed: {str(e)}")

    async def _prepare_initial_state(self, query: str) -> GraphState:
        # This helper is correct.
        return GraphState(
            messages=[
                SystemMessage(content=self.agent_prompt),
                HumanMessage(content=query)
            ]
        )

    async def stream_invoke(self, query: str, thread_id: str):
        # This streaming method is correct.
        if not self.agent_graph:
            raise RuntimeError("Agent not compiled. Call initiate() first.")
        
        initial_state = await self._prepare_initial_state(query)
        
        self.logger.info(f"Streaming agent invocation for thread {thread_id}...")
        try:
            async for state_change in self.agent_graph.astream(
                initial_state,
                config={"configurable": {"thread_id": thread_id}}
            ):
                yield state_change
        except Exception as e:
            self.logger.error(f"Error streaming agent output: {str(e)}", exc_info=True)
            yield {"error": {"messages": [f"Error streaming agent output: {str(e)}"]}}

    async def invoke(self, query: str, thread_id: str) -> InvokeResponse:
        """A non-streaming alternative to run the agent and get a final response."""
        if not self.agent_graph:
            raise RuntimeError("Agent not compiled. Call initiate() first.")

        initial_state = await self._prepare_initial_state(query)

        self.logger.info(f"Invoking agent for thread {thread_id}...")
        try:
            result = await self.agent_graph.ainvoke(
                initial_state,
                config={"configurable": {"thread_id": thread_id}}
            )
            self.logger.info("Agent invocation completed successfully.")
            
            ai_response_content = "No valid AI response found in the final state."
            if result and "messages" in result and result["messages"]:
                final_message = result["messages"][-1]
                if isinstance(final_message, AIMessage):
                    ai_response_content = final_message.content
            
            # Use the simplified InvokeResponse model
            return InvokeResponse(
                response="success",
                content=ai_response_content
            )
        except Exception as e:
            self.logger.error(f"Error invoking agent: {str(e)}", exc_info=True)
            return InvokeResponse(
                response="error",
                content=f"An unexpected error occurred: {str(e)}"
            )