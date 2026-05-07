from fastapi import APIRouter
from pydantic import BaseModel
import json
import os
from evaluator_service import CloudEvaluatorService

router = APIRouter(prefix="/eval", tags=["Tool Call Accuracy"])

class EvalRequest(BaseModel):
    test_case_id: str
    actual_tool_output: str

@router.post("/tool-call-accuracy")
async def evaluate_tool_call_accuracy(req: EvalRequest):
    golden_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "golden_data.json")
    with open(golden_file, "r") as f:
        golden_data = json.load(f)
    
    test_case = golden_data.get(req.test_case_id)
    if not test_case:
        return {"error": "Test case not found"}

    item_schema = {
        "type": "object",
        "properties": {
            "expected_tool": {"type": "string"},
            "actual_tool": {"type": "string"}
        },
        "required": ["expected_tool", "actual_tool"]
    }

    testing_criteria = [
        {
            "type": "string_check",
            "name": "Match exact tool output",
            "input": "{{ sample.output_text }}",
            "operation": "eq",
            "reference": "{{ item.expected_tool }}"
        }
    ]

    dataset_items = [
        {
            "expected_tool": test_case["expected_tool"],
            "actual_tool": req.actual_tool_output
        }
    ]

    input_template = [
        {"role": "system", "content": "You are a passthrough system. Output the exact word the user gives you with no extra text."},
        {"role": "user", "content": "{{ item.actual_tool }}"}
    ]

    service = CloudEvaluatorService()
    try:
        result = service.run_evaluation(
            eval_name="Tool Call Accuracy Eval",
            item_schema=item_schema,
            testing_criteria=testing_criteria,
            dataset_items=dataset_items,
            input_template=input_template
        )
        return {"metric": "tool_call_accuracy", "eval_run_result": result}
    except Exception as e:
        return {"error": str(e), "note": "Check OPENAI_API_KEY"}
