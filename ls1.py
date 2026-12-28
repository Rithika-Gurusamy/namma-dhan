from fastapi import FastAPI, Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader

app = FastAPI(title="API Key Authentication Demo")

API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)
SECRET_API_KEY = "my-super-secret-key-123"

def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key != SECRET_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing API Key",
        )
    return api_key

@app.get("/public")
def public_route():
    return {"message": "Welcome! This endpoint is open to everyone."}

@app.get("/protected", dependencies=[Depends(verify_api_key)])
def protected_route():
    return {"message": "Access granted! You viewed secret data."}
