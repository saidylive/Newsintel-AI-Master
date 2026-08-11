"""Knowledge-graph endpoint — heterogeneous co-occurrence graph over incidents."""

from app.models import EventEntity, NewsEvent


def _seed(session_factory) -> None:
    """3 Dhaka accidents each mentioning a truck; 2 Dhaka crimes each a knife."""
    with session_factory() as db:
        for i in range(3):
            ev = NewsEvent(event_type="accident", event_subtype="road_crash", district="Dhaka")
            db.add(ev)
            db.flush()
            db.add(EventEntity(event_id=ev.id, entity_type="vehicle", entity_name="truck"))
        for i in range(2):
            ev = NewsEvent(event_type="crime", event_subtype="assault", district="Dhaka")
            db.add(ev)
            db.flush()
            db.add(EventEntity(event_id=ev.id, entity_type="weapon", entity_name="knife"))
        db.commit()


def test_kg_builds_heterogeneous_cooccurrence_graph(api):
    _seed(api.session_factory)

    resp = api.client.get("/kg", params={"min_incidents": 2, "min_cooccurrence": 2})
    assert resp.status_code == 200, resp.text
    data = resp.json()

    node_ids = {n["id"] for n in data["nodes"]}
    assert "district:dhaka" in node_ids
    assert "event_type:accident" in node_ids
    assert "event_type:crime" in node_ids
    assert "vehicle:truck" in node_ids
    assert "weapon:knife" in node_ids

    by_id = {n["id"]: n for n in data["nodes"]}
    assert by_id["district:dhaka"]["incident_count"] == 5
    assert by_id["event_type:accident"]["incident_count"] == 3
    assert by_id["vehicle:truck"]["type"] == "vehicle"

    # Undirected edge (source < target); truck co-occurs with accident in 3 incidents.
    edges = {(e["source"], e["target"]): e["weight"] for e in data["edges"]}
    pair = tuple(sorted(("event_type:accident", "vehicle:truck")))
    assert edges[pair] == 3
    dhaka_accident = tuple(sorted(("district:dhaka", "event_type:accident")))
    assert edges[dhaka_accident] == 3

    assert data["meta"]["total_incidents"] == 5
    assert data["meta"]["node_count"] == len(data["nodes"])


def test_kg_event_type_filter_narrows_the_graph(api):
    _seed(api.session_factory)

    resp = api.client.get("/kg", params={"event_type": "accident", "min_incidents": 2, "min_cooccurrence": 2})
    assert resp.status_code == 200, resp.text
    node_ids = {n["id"] for n in resp.json()["nodes"]}

    assert "event_type:accident" in node_ids
    assert "weapon:knife" not in node_ids  # crimes are filtered out
    assert "event_type:crime" not in node_ids


def test_kg_thresholds_exclude_rare_nodes(api):
    _seed(api.session_factory)

    # Nothing appears in >=6 incidents, so the graph is empty.
    resp = api.client.get("/kg", params={"min_incidents": 6})
    assert resp.status_code == 200, resp.text
    assert resp.json()["nodes"] == []
