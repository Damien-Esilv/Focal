"""Favourites, groups, renaming and per-event selection of people."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.helpers import make_synthetic_jpeg

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def client(tmp_path: Path, monkeypatch):
    import app as app_mod
    import core.storage as st

    monkeypatch.setattr(st, "DATA_DIR", tmp_path)
    monkeypatch.setattr(st, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(st, "PEOPLE_DIR", tmp_path / "people")
    monkeypatch.setattr(st, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(st, "RESULTS_DIR", tmp_path / "results")
    st.save_state({"events": [], "people": [], "settings": {}})
    return TestClient(app_mod.app)


def _add(client, name, **fields):
    r = client.post("/api/people", json={"name": name, **fields})
    assert r.status_code == 200, r.text
    return r.json()


def _groups(client):
    return {p["name"]: p["groups"] for p in client.get("/api/people").json()}


def test_people_saved_by_an_older_version_have_no_group_and_are_not_favourites(client):
    import core.storage as st

    st.save_state({"events": [], "people": [{"id": "prs_old", "name": "Alex", "photos": []}], "settings": {}})
    person = client.get("/api/people").json()[0]
    assert person["favorite"] is False
    assert person["groups"] == []


def test_groups_are_cleaned_and_reuse_the_existing_spelling(client):
    _add(client, "Alex", groups=["Famille"])
    sam = _add(client, "Sam", groups=["  famille ", "FAMILLE", "", "Les  amis"])
    assert sam["groups"] == ["Famille", "Les amis"]


def test_favourite_groups_and_name_are_updated_separately(client):
    pid = _add(client, "Alex", groups=["Amis"])["id"]
    assert client.put(f"/api/people/{pid}", json={"favorite": True}).json()["favorite"] is True
    renamed = client.put(f"/api/people/{pid}", json={"name": "Alexis"}).json()
    assert (renamed["name"], renamed["favorite"], renamed["groups"]) == ("Alexis", True, ["Amis"])
    assert client.put(f"/api/people/{pid}", json={"groups": []}).json()["groups"] == []


def test_rename_merge_and_delete_a_group_keep_the_people(client):
    _add(client, "Alex", groups=["Famille", "Amis"])
    _add(client, "Sam", groups=["Amis"])

    r = client.post("/api/people-groups/rename", json={"name": "Amis", "new_name": "Copains"})
    assert r.status_code == 200
    assert _groups(client) == {"Alex": ["Famille", "Copains"], "Sam": ["Copains"]}

    # Renaming to a group that exists merges them, without a duplicate
    client.post("/api/people-groups/rename", json={"name": "Copains", "new_name": "famille"})
    assert _groups(client) == {"Alex": ["Famille"], "Sam": ["Famille"]}

    # Changing only the case is a real rename
    client.post("/api/people-groups/rename", json={"name": "Famille", "new_name": "FAMILLE"})
    assert _groups(client) == {"Alex": ["FAMILLE"], "Sam": ["FAMILLE"]}

    assert client.post("/api/people-groups/delete", json={"name": "FAMILLE"}).status_code == 200
    assert _groups(client) == {"Alex": [], "Sam": []}

    assert client.post("/api/people-groups/delete", json={"name": "Inconnu"}).status_code == 404
    assert client.post("/api/people-groups/rename", json={"name": "Amis", "new_name": " "}).status_code == 400


def test_new_person_is_selected_only_in_the_open_event(client):
    """Each event remembers its own selection: adding someone must not change past events."""
    past = client.post("/api/events", json={"name": "Passé", "source_type": "url", "source": ""}).json()
    current = client.post("/api/events", json={"name": "Actuel", "source_type": "url", "source": ""}).json()
    pid = _add(client, "Alex", event_id=current["id"])["id"]
    selected = {e["id"]: e["selected_person_ids"] for e in client.get("/api/events").json()}
    assert selected == {past["id"]: [], current["id"]: [pid]}


def _export(event, rows, photo_map, names):
    from core.pipeline import export_matches

    return export_matches(
        event=event, person_names=names, raw_matches=rows, photo_map=photo_map, total_photos=1, total_faces=1
    )


def test_export_after_a_rename_moves_to_the_new_folder(tmp_path: Path, monkeypatch):
    import core.pipeline as pipe

    src = tmp_path / "src"
    src.mkdir()
    make_synthetic_jpeg(src / "a.jpg")
    photo_map = {"a.jpg": src / "a.jpg"}
    event = {"id": "evt_rename", "name": "Gala", "output_dir": str(tmp_path / "out")}
    rows = {"p1": [{"filename": "a.jpg", "score": 0.9, "co_match_ids": []}]}

    first = _export(event, rows, photo_map, {"p1": "Alex"})
    old_dir = tmp_path / "out" / "Gala" / "Alex"
    (old_dir / "mine.txt").write_text("kept")
    monkeypatch.setattr(pipe, "load_event_results", lambda _eid: first)

    _export(event, rows, photo_map, {"p1": "Alexis"})
    assert (tmp_path / "out" / "Gala" / "Alexis" / "a.jpg").exists()
    assert not (old_dir / "a.jpg").exists(), "no duplicate copy under the old name"
    assert (old_dir / "mine.txt").exists(), "files that Focal did not export are never touched"


def test_export_after_a_rename_spares_a_folder_now_used_by_someone_else(tmp_path: Path, monkeypatch):
    import core.pipeline as pipe

    src = tmp_path / "src"
    src.mkdir()
    make_synthetic_jpeg(src / "a.jpg")
    photo_map = {"a.jpg": src / "a.jpg"}
    event = {"id": "evt_swap", "name": "Gala", "output_dir": str(tmp_path / "out")}
    row = {"filename": "a.jpg", "score": 0.9, "co_match_ids": []}

    first = _export(event, {"p1": [row]}, photo_map, {"p1": "Alex"})
    monkeypatch.setattr(pipe, "load_event_results", lambda _eid: first)
    _export(event, {"p2": [dict(row)], "p1": [dict(row)]}, photo_map, {"p2": "Alex", "p1": "Alexis"})
    assert (tmp_path / "out" / "Gala" / "Alex" / "a.jpg").exists()
    assert (tmp_path / "out" / "Gala" / "Alexis" / "a.jpg").exists()


def test_export_after_changing_only_the_case_of_a_name_keeps_the_photos(tmp_path: Path, monkeypatch):
    """On macOS and Windows, "alex" and "Alex" are the same folder."""
    import core.pipeline as pipe

    src = tmp_path / "src"
    src.mkdir()
    make_synthetic_jpeg(src / "a.jpg")
    photo_map = {"a.jpg": src / "a.jpg"}
    event = {"id": "evt_case", "name": "Gala", "output_dir": str(tmp_path / "out")}
    rows = {"p1": [{"filename": "a.jpg", "score": 0.9, "co_match_ids": []}]}

    first = _export(event, rows, photo_map, {"p1": "alex"})
    monkeypatch.setattr(pipe, "load_event_results", lambda _eid: first)
    _export(event, rows, photo_map, {"p1": "Alex"})
    assert (tmp_path / "out" / "Gala" / "Alex" / "a.jpg").exists()


ARRANGE = """
global.window = {};
require(process.argv[1]);
const { arrangePeople } = window.FFComponents;
const P = (id, name, favorite, groups) => ({ id, name, favorite, groups });
const people = [
  P("z", "Zoé", false, ["Famille"]), P("b", "Bob", false, []), P("e", "Élodie", true, ["Amis"]),
  P("a", "alex", false, ["Famille", "Amis"]), P("c", "Chloé", true, []),
];
const run = (o) => arrangePeople(people, { selectedIds: new Set(), query: "", filters: [], ...o }).map((p) => p.id).join("");
console.log(JSON.stringify({
  plain: run({}),
  selected: run({ selectedIds: new Set(["z", "e"]) }),
  query: run({ query: " elod" }),
  group: run({ filters: ["group:Famille"] }),
  union: run({ filters: ["favorite", "group:Famille"] }),
  none: run({ filters: ["ungrouped"] }),
}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_people_order_search_and_filters():
    out = subprocess.run(
        ["node", "-e", ARRANGE, str(ROOT / "static" / "js" / "components.js")],
        capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout
    assert json.loads(out) == {
        "plain": "ceabz",  # favourites first, then by name
        "selected": "ezcab",  # selected people before everyone else
        "query": "e",  # accents, case and spaces are ignored
        "group": "az",
        "union": "ceaz",
        "none": "cb",
    }
