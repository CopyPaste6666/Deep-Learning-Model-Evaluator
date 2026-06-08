from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import os
import traceback
from evaluator import evaluate_model

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Create reports directory if it doesn't exist
REPORTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

# Mount static directory for reports
app.mount("/reports", StaticFiles(directory=REPORTS_DIR), name="reports")

@app.get("/")
async def root():
    return {"message": "DlModEva API is running"}

@app.post("/upload")
async def upload_files(model: UploadFile = File(...), dataset: UploadFile = File(...)):
    model_path = os.path.join(UPLOAD_DIR, model.filename)
    dataset_path = os.path.join(UPLOAD_DIR, dataset.filename)
    
    with open(model_path, "wb") as f:
        f.write(await model.read())
        
    with open(dataset_path, "wb") as f:
        f.write(await dataset.read())
        
    # Trigger evaluation with error handling
    try:
        results = evaluate_model(model_path, dataset_path)
        return {"message": "Files uploaded successfully", "results": results}
    except ValueError as e:
        return JSONResponse(
            status_code=400,
            content={"detail": str(e)}
        )
    except RuntimeError as e:
        return JSONResponse(
            status_code=400,
            content={"detail": str(e)}
        )
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"detail": f"Evaluation failed: {str(e)}"}
        )

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
