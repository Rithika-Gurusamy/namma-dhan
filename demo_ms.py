import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

user_app = FastAPI()

USERS = {
    1: {"id": 1, "name": "Aarav", "email": "aarav@example.com"},
    2: {"id": 2, "name": "Priya", "email": "priya@example.com"},
}

@user_app.get("/users/{user_id}")
async def get_user(user_id: int):
    user = USERS.get(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


order_app = FastAPI()

USER_SERVICE_URL = "http://127.0.0.1:8001"

class OrderRequest(BaseModel):
    user_id: int
    item: str
    amount: float

@order_app.post("/orders")
async def create_order(order: OrderRequest):
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(f"{USER_SERVICE_URL}/users/{order.user_id}")
        except httpx.RequestError:
            raise HTTPException(status_code=503, detail="User Service unavailable")

    if response.status_code == 404:
        raise HTTPException(status_code=400, detail="Invalid user_id")

    user_data = response.json()

    return {
        "order_status": "confirmed",
        "item": order.item,
        "amount": order.amount,
        "customer": user_data["name"],
    }
