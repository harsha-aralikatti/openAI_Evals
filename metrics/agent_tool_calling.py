from fastapi import APIRouter
from pydantic import BaseModel
import json
import os
from evaluator_service import CloudEvaluatorService

router = APIRouter(prefix="/eval", tags=["Tool Calling"])

class EvalRequest(BaseModel):
    test_case_id: str
    actual_agent_parameters: str

@router.post("/agent-tool-calling")
async def evaluate_agent_tool_calling(req: EvalRequest):
    golden_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "golden_data.json")
    with open(golden_file, "r") as f:
        golden_data = json.load(f)
    
    test_case = golden_data.get(req.test_case_id)
    if not test_case:
        return {"error": "Test case not found"}

    item_schema = {
        "type": "object",
        "properties": {
            "actual_params": {"type": "string"},
            "expected_params": {"type": "string"},
            "expected_label": {"type": "string"}
        },
        "required": ["actual_params", "expected_params", "expected_label"]
    }

    testing_criteria = [
        {
            "type": "string_check",
            "name": "Model-Graded Tool Arguments Quality",
            "input": "{{ sample.output_text }}",
            "operation": "eq",
            "reference": "{{ item.expected_label }}"
        }
    ]

    dataset_items = [
        {
            "actual_params": req.actual_agent_parameters,
            "expected_params": str(test_case["expected_parameters"]),
            "expected_label": "Excellent"
        }
    ]

    input_template = [
        {"role": "developer", "content": "You are grading an AI's tool call parameters. Rate the quality as 'Excellent', 'Fair', or 'Poor'. Reply ONLY with one of those words."},
        {"role": "user", "content": "Expected Params: {{ item.expected_params }}\nActual Params: {{ item.actual_params }}"}
    ]

    service = CloudEvaluatorService()
    try:
        result = service.run_evaluation(
            eval_name="Agent Tool Calling Eval",
            item_schema=item_schema,
            testing_criteria=testing_criteria,
            dataset_items=dataset_items,
            input_template=input_template
        )
        return {"metric": "agent_tool_calling", "eval_run_result": result}
    except Exception as e:
        return {"error": str(e), "note": "Check OPENAI_API_KEY"}
