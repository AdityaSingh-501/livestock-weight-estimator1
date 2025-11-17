from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from PIL import Image
import io
import uvicorn
from .inference import run_inference

app = FastAPI(title="Livestock Weight Estimation API")

@app.post('/predict')
async def predict(image: UploadFile = File(...), ref_object_size_cm: float = Form(None)):
    contents = await image.read()
    pil_img = Image.open(io.BytesIO(contents)).convert('RGB')
    result = run_inference(pil_img, ref_object_size_cm=ref_object_size_cm)
    return JSONResponse(content=result)

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8000)
