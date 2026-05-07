import time
import json
import os
import sys
import tempfile
from openai import OpenAI
from dotenv import load_dotenv

# Force UTF-8 encoding for standard output and error to avoid "charmap" codec errors on Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        # Fallback for Python < 3.7
        pass

class CloudEvaluatorService:
    """
    Central unified service to interact with the managed OpenAI Evals REST API.
    """
    def __init__(self):
        # Automatically picks up OPENAI_API_KEY from environment or .env file
        load_dotenv()
        self.client = OpenAI()

    def run_evaluation(self, eval_name: str, item_schema: dict, testing_criteria: list, dataset_items: list, input_template: list, model: str = "gpt-4o-mini"):
        # 1. Create a temporary JSONL file with test data
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix=".jsonl") as tmp:
            for item in dataset_items:
                tmp.write(json.dumps({"item": item}) + "\n")
            tmp_path = tmp.name

        try:
            # 2. Upload test data to OpenAI
            with open(tmp_path, "rb") as f:
                file_obj = self.client.files.create(file=f, purpose="evals")
            file_id = file_obj.id

            # 3. Create the Eval configuration
            eval_obj = self.client.evals.create(
                name=eval_name,
                data_source_config={
                    "type": "custom",
                    "item_schema": item_schema,
                    "include_sample_schema": True,
                },
                testing_criteria=testing_criteria
            )
            eval_id = eval_obj.id

            # 4. Trigger the Eval Run
            print(f"\n[Cloud Eval] Starting '{eval_name}' on OpenAI Servers...")
            run = self.client.evals.runs.create(
                eval_id,
                name=f"{eval_name} Run",
                data_source={
                    "type": "responses",
                    "model": model,
                    "input_messages": {
                        "type": "template",
                        "template": input_template
                    },
                    "source": {"type": "file_id", "id": file_id}
                }
            )
            run_id = run.id
            print(f"Run Queued! ID: {run_id}")

            # 5. Poll for completion
            print("Polling for results...", end="", flush=True)
            while True:
                run_status = self.client.evals.runs.retrieve(run_id, eval_id=eval_id)
                if run_status.status in ["completed", "failed", "canceled"]:
                    print("\nEvaluation Complete!")
                    print(f"Final Status: {run_status.status.upper()}")
                    if run_status.status == "completed":
                        print(f"Result Counts: {run_status.result_counts}")
                    
                    # Print the direct link to the report for convenience
                    if hasattr(run_status, 'report_url') and run_status.report_url:
                        print(f"\nReport Link: {run_status.report_url}")
                        
                    return run_status.model_dump()
                print(".", end="", flush=True)
                time.sleep(3) # Wait 3 seconds before polling again
                
        finally:
            os.remove(tmp_path)
