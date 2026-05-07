from fastapi import APIRouter
from pydantic import BaseModel
import json
import os
from evaluator_service import CloudEvaluatorService

router = APIRouter(prefix="/eval", tags=["Goal Accuracy"])

class EvalRequest(BaseModel):
    test_case_id: str
    actual_agent_result: str

@router.post("/agent-goal-accuracy")
async def evaluate_agent_goal_accuracy(req: EvalRequest):
    golden_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "golden_data.json")
    with open(golden_file, "r") as f:
        golden_data = json.load(f)
    
    test_case = golden_data.get(req.test_case_id)
    if not test_case:
        return {"error": "Test case not found"}

    item_schema = {
        "type": "object",
        "properties": {
            "actual_result": {"type": "string"},
            "user_goal": {"type": "string"},
            "expected_label": {"type": "string"}
        },
        "required": ["actual_result", "user_goal", "expected_label"]
    }

    testing_criteria = [
        {
            "type": "string_check",
            "name": "Model-Graded Goal Accuracy Check",
            "input": "{{ sample.output_text }}",
            "operation": "eq",
            "reference": "{{ item.expected_label }}"
        }
    ]

    dataset_items = [
        {
            "actual_result": req.actual_agent_result,
            "user_goal": test_case["user_query"],
            "expected_label": "Yes"
        }
    ]

    input_template = [
        {"role": "developer", "content": "You are an evaluator. Did the agent achieve the user's goal? Reply strictly 'Yes' or 'No'."},
        {"role": "user", "content": "User Goal: {{ item.user_goal }}\nAgent Result: {{ item.actual_result }}"}
    ]

    service = CloudEvaluatorService()
    try:
        result = service.run_evaluation(
            eval_name="Agent Goal Accuracy Eval",
            item_schema=item_schema,
            testing_criteria=testing_criteria,
            dataset_items=dataset_items,
            input_template=input_template
        )
        return {"metric": "agent_goal_accuracy", "eval_run_result": result}
    except Exception as e:
        return {"error": str(e), "note": "Check OPENAI_API_KEY"}
