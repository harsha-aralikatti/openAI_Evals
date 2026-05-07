from fastapi import APIRouter
from pydantic import BaseModel
import json
import os
from evaluator_service import CloudEvaluatorService

router = APIRouter(prefix="/eval", tags=["Tool Selection"])

class EvalRequest(BaseModel):
    test_case_id: str
    actual_agent_tool: str

@router.post("/agent-tool-selection")
async def evaluate_agent_tool_selection(req: EvalRequest):
    golden_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "golden_data.json")
    with open(golden_file, "r") as f:
        golden_data = json.load(f)
    
    test_case = golden_data.get(req.test_case_id)
    if not test_case:
        return {"error": "Test case not found"}

    item_schema = {
        "type": "object",
        "properties": {
            "actual_tool": {"type": "string"},
            "expected_tool": {"type": "string"},
            "expected_label": {"type": "string"}
        },
        "required": ["actual_tool", "expected_tool", "expected_label"]
    }

    testing_criteria = [
        {
            "type": "string_check",
            "name": "Model-Graded Tool Selection Check",
            "input": "{{ sample.output_text }}",
            "operation": "eq",
            "reference": "{{ item.expected_label }}"
        }
    ]

    dataset_items = [
        {
            "actual_tool": req.actual_agent_tool,
            "expected_tool": test_case["expected_tool"],
            "expected_label": "Yes"
        }
    ]

    input_template = [
        {"role": "developer", "content": "You are an evaluator. Did the agent select the optimal tool? Reply strictly 'Yes' or 'No'."},
        {"role": "user", "content": "Expected Optimal Tool: {{ item.expected_tool }}\nAgent Selected Tool: {{ item.actual_tool }}"}
    ]

    service = CloudEvaluatorService()
    try:
        result = service.run_evaluation(
            eval_name="Agent Tool Selection Eval",
            item_schema=item_schema,
            testing_criteria=testing_criteria,
            dataset_items=dataset_items,
            input_template=input_template
        )
        return {"metric": "agent_tool_selection", "eval_run_result": result}
    except Exception as e:
        return {"error": str(e), "note": "Check OPENAI_API_KEY"}
