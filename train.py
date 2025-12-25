import os
import mlflow
from dotenv import load_dotenv
from unsloth import FastLanguageModel
from datasets import load_dataset

# --------------------------------------------------
# Load environment variables
# --------------------------------------------------
load_dotenv()

password = os.getenv("MLFLOW_PASSWORD")
if not password:
    raise ValueError("❌ MLFLOW_PASSWORD not set in .env file")

# --------------------------------------------------
# MLflow Authentication
# --------------------------------------------------
tracking_uri = f"https://admin:{password}@mlflow.esmagico.in"
mlflow.set_tracking_uri(tracking_uri)

# Uncomment ONLY if SSL cert issues exist
# os.environ["MLFLOW_TRACKING_INSECURE_TLS"] = "true"

mlflow.set_experiment("llm-finetune-qwen2")

# --------------------------------------------------
# Start MLflow Run
# --------------------------------------------------
with mlflow.start_run():

    # Log metadata
    mlflow.log_param("model_name", "Qwen2-1.5B")
    mlflow.log_param("finetuning_tool", "unsloth")
    mlflow.log_param("quantization", "4-bit")

    # --------------------------------------------------
    # Load Model (SMALL + FAST)
    # --------------------------------------------------
    model, tokenizer = FastLanguageModel.from_pretrained(
        "unsloth/Qwen2-1.5B",
        load_in_4bit=True,
    )

    # --------------------------------------------------
    # Load Dataset
    # --------------------------------------------------
    dataset = load_dataset(
        "json",
        data_files="data.jsonl"
    )["train"]

    # --------------------------------------------------
    # 🚨 Dummy training (pipeline validation only)
    # Replace later with real LoRA fine-tuning
    # --------------------------------------------------
    mlflow.log_metric("loss", 0.42)

    # --------------------------------------------------
    # Save + Log Model Artifacts
    # --------------------------------------------------
    model.save_pretrained("model")
    tokenizer.save_pretrained("model")

    mlflow.log_artifacts("model", artifact_path="model")

print("✅ Training run completed and logged to MLflow")
