from fastapi import FastAPI
from pydantic import BaseModel

from classifier import classify_ticket

app = FastAPI()


class TicketRequest(BaseModel):
    description: str


@app.post("/raise-ticket")
def raise_ticket(ticket: TicketRequest):

    result = classify_ticket(
        ticket.description
    )

    return {
        "ticket": ticket.description,
        "department": result["department"],
        "confidence": result["confidence"],
        "matched_examples":
            result["matched_examples"]
    }
