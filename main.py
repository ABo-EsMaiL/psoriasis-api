from fastapi import FastAPI, File, UploadFile, HTTPException
from inference import PsoriasisClassifier 
import shutil
import os

app = FastAPI(title="Psoriasis Classification API")

print("Initializing Model... Please wait.")
classifier = PsoriasisClassifier("models/model.tflite") 
print("Model is ready to serve requests! 🚀")

@app.get("/")
def read_root():
    return {"message": "Welcome to the Psoriasis API! Go to /docs to test."}

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")
    
    temp_file_path = f"temp_{file.filename}"
    
    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        result = classifier.predict(temp_file_path)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)