from fastapi import APIRouter
from pydantic import BaseModel
import json
import os
from evaluator_service import CloudEvaluatorService

router = APIRouter(prefix="/eval", tags=["Parameter Extraction"])

class EvalRequest(BaseModel):
    test_case_id: str
    actual_parameters_extracted: str

@router.post("/agent-parameter-extraction")
async def evaluate_agent_parameter_extraction(req: EvalRequest):
    golden_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "golden_data.json")
    with open(golden_file, "r") as f:
        golden_data = json.load(f)
    
    test_case = golden_data.get(req.test_case_id)
    if not test_case:
        return {"error": "Test case not found"}

    item_schema = {
        "type": "object",
        "properties": {
            "expected_params": {"type": "string"},
            "actual_params": {"type": "string"}
        },
        "required": ["expected_params", "actual_params"]
    }

    testing_criteria = [
        {
            "type": "string_check",
            "name": "Check if expected parameters are included",
            "input": "{{ sample.output_text }}",
            "operation": "includes",
            "reference": "{{ item.expected_params }}"
        }
    ]

    dataset_items = [
        {
            "expected_params": str(test_case["expected_parameters"]),
            "actual_params": req.actual_parameters_extracted
        }
    ]

    input_template = [
        {"role": "developer", "content": "You are a passthrough system. Output the exact string the user gives you with no extra text."},
        {"role": "user", "content": "{{ item.actual_params }}"}
    ]

    service = CloudEvaluatorService()
    try:
        result = service.run_evaluation(
            eval_name="Agent Parameter Extraction Eval",
            item_schema=item_schema,
            testing_criteria=testing_criteria,
            dataset_items=dataset_items,
            input_template=input_template
        )
        return {"metric": "agent_parameter_extraction", "eval_run_result": result}
    except Exception as e:
        return {"error": str(e), "note": "Check OPENAI_API_KEY"}
