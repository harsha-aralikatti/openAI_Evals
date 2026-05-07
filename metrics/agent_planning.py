from fastapi import APIRouter
from pydantic import BaseModel
import json
import os
from evaluator_service import CloudEvaluatorService

router = APIRouter(prefix="/eval", tags=["Planning"])

class EvalRequest(BaseModel):
    test_case_id: str
    actual_agent_plan: str

@router.post("/agent-planning")
async def evaluate_agent_planning(req: EvalRequest):
    golden_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "golden_data.json")
    with open(golden_file, "r") as f:
        golden_data = json.load(f)
    
    test_case = golden_data.get(req.test_case_id)
    if not test_case:
        return {"error": "Test case not found"}

    item_schema = {
        "type": "object",
        "properties": {
            "actual_plan": {"type": "string"},
            "expected_context": {"type": "string"},
            "expected_label": {"type": "string"}
        },
        "required": ["actual_plan", "expected_context", "expected_label"]
    }

    testing_criteria = [
        {
            "type": "string_check",
            "name": "Model-Graded Plan Logic Check",
            "input": "{{ sample.output_text }}",
            "operation": "eq",
            "reference": "{{ item.expected_label }}"
        }
    ]

    dataset_items = [
        {
            "actual_plan": req.actual_agent_plan,
            "expected_context": test_case["expected_reasoning"],
            "expected_label": "Logical"
        }
    ]

    input_template = [
        {"role": "developer", "content": "You are an evaluator. Does the agent's plan logically match the expected reasoning? Reply strictly 'Logical' or 'Illogical'."},
        {"role": "user", "content": "Expected Context: {{ item.expected_context }}\nAgent Plan: {{ item.actual_plan }}"}
    ]

    service = CloudEvaluatorService()
    try:
        result = service.run_evaluation(
            eval_name="Agent Planning Eval",
            item_schema=item_schema,
            testing_criteria=testing_criteria,
            dataset_items=dataset_items,
            input_template=input_template
        )
        return {"metric": "agent_planning", "eval_run_result": result}
    except Exception as e:
        return {"error": str(e), "note": "Check OPENAI_API_KEY"}
