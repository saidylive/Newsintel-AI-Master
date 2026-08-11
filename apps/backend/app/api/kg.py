from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.kg import KGGraph
from app.services.kg_service import DEFAULT_DIMENSIONS, build_graph

router = APIRouter(prefix="/kg", tags=["kg"])


@router.get("", response_model=KGGraph)
def knowledge_graph(
    db: Annotated[Session, Depends(get_db)],
    event_type: str | None = None,
    district: str | None = None,
    dimensions: Annotated[
        str | None,
        Query(description="CSV of node kinds: district,division,event_type,event_subtype,entities"),
    ] = None,
    min_incidents: Annotated[int, Query(ge=1, le=100)] = 2,
    min_cooccurrence: Annotated[int, Query(ge=1, le=100)] = 2,
    max_nodes: Annotated[int, Query(ge=10, le=500)] = 150,
    max_edges: Annotated[int, Query(ge=10, le=3000)] = 600,
) -> dict:
    dims = (
        tuple(d.strip() for d in dimensions.split(",") if d.strip())
        if dimensions
        else DEFAULT_DIMENSIONS
    )
    return build_graph(
        db,
        event_type=event_type,
        district=district,
        dimensions=dims,
        min_incidents=min_incidents,
        min_cooccurrence=min_cooccurrence,
        max_nodes=max_nodes,
        max_edges=max_edges,
    )
