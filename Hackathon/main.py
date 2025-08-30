import io
import json
from typing import Dict, Any
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from pydantic import BaseModel
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from artifact_db import ArtifactDBClient

# ------------------------
# ArtifactDB setup
# ------------------------
db_client = ArtifactDBClient(api_key="YOUR_API_KEY")  # Replace with your API key

# ------------------------
# FastAPI app
# ------------------------
app = FastAPI(title="LLaMA Project Scoring API", version="1.0")

# ------------------------
# Response model
# ------------------------
class ScoreOutput(BaseModel):
    project_id: str
    authenticity_confidence: float
    h2_score: float
    final_score: float
    status: str
    explanation: Dict[str, Any]

# ------------------------
# Load LLaMA model
# ------------------------
model_name = "meta-llama/Llama-2-7b-chat-hf"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
llm_pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_length=512)

# ------------------------
# Helper functions
# ------------------------
def compute_h2_score(h2_produced: float, max_h2: float = 100.0) -> float:
    if h2_produced <= 0:
        return 0.0
    return round(min(h2_produced / max_h2, 1.0), 3)

def combine_scores(auth_conf: float, h2_score: float, weights=(0.6, 0.4)) -> float:
    return round((auth_conf*weights[0] + h2_score*weights[1])*10, 3)

def llama_verify_text(text: str) -> Dict[str, Any]:
    """
    Ask LLaMA if the text seems authentic/original.
    Returns confidence 0..1 and reason string.
    """
    prompt = (
        f"Assess the authenticity and originality of this project description:\n\n{text}\n\n"
        "Respond with JSON format: {\"confidence\": 0..1, \"reason\": \"short explanation\"}"
    )
    try:
        response = llm_pipe(prompt, max_length=200, do_sample=False)
        content = response[0]['generated_text']
        result = json.loads(content)
        return {"confidence": float(result.get("confidence", 0.5)), "reason": result.get("reason","")}
    except Exception as e:
        return {"confidence": 0.5, "reason": f"LLaMA text check failed: {e}"}

def verify_image(img: Image.Image) -> Dict[str, Any]:
    # Placeholder image verification
    w, h = img.size
    return {"confidence": 0.6, "reason": "Placeholder image verification", "size": [w, h]}

# ------------------------
# Endpoint
# ------------------------
@app.post("/submit", response_model=ScoreOutput)
async def submit_project(
    project_id: str = Form(...),
    startup_name: str = Form(...),
    phase: str = Form(...),
    text: str = Form(...),
    h2_produced: float = Form(...),
    file: UploadFile = File(...)
):
    # 1️ Check if project already exists in ArtifactDB
    try:
        existing = db_client.find_one({"project_id": project_id})
        if existing:
            return ScoreOutput(
                project_id=existing["project_id"],
                authenticity_confidence=existing["authenticity_confidence"],
                h2_score=existing["h2_score"],
                final_score=existing["final_score"],
                status=existing["status"],
                explanation={"reason": "Project already submitted, returning stored results"}
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ArtifactDB query failed: {e}")

    # 2️ Load image
    try:
        img = Image.open(io.BytesIO(file.file.read())).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    # 3️ LLaMA text verification
    text_result = llama_verify_text(text)

    # 4️ Image verification (placeholder)
    image_result = verify_image(img)

    # 5️ Merge authenticity
    authenticity_conf = round((text_result["confidence"] + image_result["confidence"]) / 2, 3)

    # 6️ Compute H2 score
    h2_score = compute_h2_score(h2_produced)

    # 7️ Final score
    final_score = combine_scores(authenticity_conf, h2_score)

    # 8️ Status
    status = (
        "Approved for subsidy release" if final_score >= 6.5 and authenticity_conf >= 0.5
        else "Needs manual review" if authenticity_conf < 0.5
        else "Rejected"
    )

    # 9️ Store submission in ArtifactDB
    try:
        db_client.insert({
            "project_id": project_id,
            "startup_name": startup_name,
            "phase": phase,
            "text": text,
            "h2_produced": h2_produced,
            "image_filename": file.filename,
            "authenticity_confidence": authenticity_conf,
            "h2_score": h2_score,
            "final_score": final_score,
            "status": status
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to store in ArtifactDB: {e}")



    # See all the responses user has inputted using get method
    @app.get("/submissions")
    async def list_submissions():
        try:
            submissions = list(db_client.find({}))
            return {"count": len(submissions), "submissions": submissions}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error fetching submissions: {e}")


    # 10 Return response
    explanation = {
        "text_check": text_result,
        "image_check": image_result,
        "authenticity_confidence": authenticity_conf,
        "h2_normalized": h2_score,
        "weights_used": {"authenticity": 0.6, "h2": 0.4}
    }

    return ScoreOutput(
        project_id=project_id,
        authenticity_confidence=authenticity_conf,
        h2_score=h2_score,
        final_score=final_score,
        status=status,
        explanation=explanation
    )
