"""Generic API models used by the neutral backend shell."""

from pydantic import BaseModel


class HealthOut(BaseModel):
    status: str
    database_url: str
    storage_path: str
