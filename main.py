from fastapi import FastAPI
from metrics import (
    tool_call_accuracy,
    agent_goal_accuracy,
    agent_planning,
    agent_tool_calling,
    agent_tool_selection,
    agent_parameter_extraction,
    tool_call_f1
)

app = FastAPI(
    title="Cloud OpenAI Evals POC",
    description="POC demonstrating LLM evaluation using the cloud-managed OpenAI Evals REST API.",
    version="2.0.0",
)

app.include_router(tool_call_accuracy.router)
app.include_router(agent_goal_accuracy.router)
app.include_router(agent_planning.router)
app.include_router(agent_tool_calling.router)
app.include_router(agent_tool_selection.router)
app.include_router(agent_parameter_extraction.router)
app.include_router(tool_call_f1.router)

@app.get("/")
def read_root():
    return {"message": "Welcome to the Cloud OpenAI Evals POC. Visit /docs to test."}
