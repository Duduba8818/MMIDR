from fastapi import FastAPI, File, Form, UploadFile, Response,Body
from fastapi.middleware.cors import CORSMiddleware
import io
import cv2
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def hello(hello: str = "Hello world!!!"):
    return hello

@app.post("/gps")
async def gps(latitude: str = Body(...), longitude: str = Body(...)):
    return f"latitude:{latitude},longitude:{longitude}"

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    latitude: str = Form(...),
    longitude: str = Form(...)
):

    print(f"Received coordinates: latitude={latitude}, longitude={longitude}")
    
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    cv2.imshow("Uploaded Image", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return Response(status_code=200)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)