import os
import mlflow
import mlflow.transformers
from dotenv import load_dotenv
from unsloth import FastLanguageModel
from datasets import load_dataset
import tempfile
import shutil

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
    print("🚀 MLflow run started")

    # --------------------------------------------------
    # Log metadata
    # --------------------------------------------------
    print("📌 Logging model metadata...")
    mlflow.log_param("model_name", "Qwen2-1.5B")
    mlflow.log_param("finetuning_tool", "unsloth")
    mlflow.log_param("quantization", "4-bit")
    mlflow.log_param("training_type", "dummy-validation")
    print("✅ Metadata logged")

    # --------------------------------------------------
    # Load Model (Small + GPU-friendly)
    # --------------------------------------------------
    print("🧠 Loading HF model (4-bit) onto GPU...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        "unsloth/Qwen2-1.5B",
        load_in_4bit=True,
    )
    print("✅ Model loaded")

    # --------------------------------------------------
    # Load + Register Dataset
    # --------------------------------------------------
    print("📥 Loading dataset...")
    dataset_df = load_dataset(
        "json",
        data_files="data.jsonl"
    )["train"].to_pandas()
    print(f"✅ Dataset loaded ({len(dataset_df)} examples)")

    print("📊 Registering dataset in MLflow...")
    train_dataset = mlflow.data.from_pandas(
        dataset_df,
        name="qwen2-train-dataset",
        digest="v3"  # Change to v2, v3 when dataset changes
    )
    print("✅ Dataset registered")

    # --------------------------------------------------
    # Dummy training metric
    # --------------------------------------------------
    print("📈 Logging dummy training metric...")
    mlflow.log_metric(
        "loss",
        0.42,
        dataset=train_dataset
    )
    print("✅ Metric logged")

    # --------------------------------------------------
    # Save model locally and log using MLflow Transformers
    # --------------------------------------------------
    print("💾 Saving HF model locally...")
    tmp_dir = tempfile.mkdtemp()
    model.save_pretrained(tmp_dir)
    tokenizer.save_pretrained(tmp_dir)
    print(f"✅ Model saved locally at {tmp_dir}")

    print("☁️ Uploading and registering model in MLflow...")
    mlflow.transformers.log_model(
        transformers_model=tmp_dir,  # path to local checkpoint
        tokenizer=tmp_dir,
        artifact_path="model",
        registered_model_name="qwen2-1.5b-finetuned",
        task="text-generation"  # ✅ required for local checkpoint
    )
    print("✅ Model uploaded and registered successfully")

    # Clean up temporary folder
    shutil.rmtree(tmp_dir)

print("🎉 Training run completed and logged to MLflow")
