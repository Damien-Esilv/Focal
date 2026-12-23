"""The user's sorting survives a new search: removed photos stay out, new ones are flagged."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from helpers import make_synthetic_jpeg

import core.storage as st
from app import app
from core.pipeline import export_matches

EV = "evt_review"


@pytest.fixture
def gala(tmp_path: Path, monkeypatch):
    for name, sub in {"PEOPLE_DIR": "people", "CACHE_DIR": "cache", "RESULTS_DIR": "results"}.items():
        (tmp_path / sub).mkdir()
        monkeypatch.setattr(st, name, tmp_path / sub)
    monkeypatch.setattr(st, "DATA_DIR", tmp_path)
    monkeypatch.setattr(st, "STATE_FILE", tmp_path / "state.json")
    src = tmp_path / "src"
    src.mkdir()
    for i, fn in enumerate(("a.jpg", "b.jpg", "c.jpg")):
        make_synthetic_jpeg(src / fn, size=(120 + 20 * i, 90))
    event = {
        "id": EV,
        "name": "Gala",
        "source_type": "folder",
        "source": str(src),
        "output_dir": str(tmp_path / "out"),
        "location": {"lat": 48.85, "lon": 2.35, "label": "Paris"},
    }
    st.save_state({"events": [event], "people": [], "settings": {}})
    return Gala(event, src, tmp_path / "out" / "Gala")


class Gala:
    def __init__(self, event, src, out):
        self.event, self.src, self.out = event, src, out
        self.client = TestClient(app)

    def search(self, names=None, **files):
        """Run the export of a search that found `files` = {person_id: "a b c"}."""
        names = names or {"p1": "Alex", "p2": "Bob"}
        wanted = {pid: [f"{x}.jpg" for x in files.get(pid, "").split()] for pid in names}
        rows = {
            pid: [
                {"filename": fn, "score": 0.9, "co_match_ids": [o for o in names if o != pid and fn in wanted[o]]}
                for fn in fns
            ]
            for pid, fns in wanted.items()
        }
        res = export_matches(
            event=self.event,
            person_names=names,
            raw_matches=rows,
            photo_map={p.name: p for p in sorted(self.src.iterdir())},
            total_photos=3,
            total_faces=3,
        )
        st.save_event_results(EV, res)
        return res

    def remove(self, pid, name):
        r = self.client.delete(f"/api/events/{EV}/matches/{pid}/{name}.jpg")
        assert r.status_code == 200
        return r.json()["results"]

    def restore(self, pid, name):
        return self.client.post(f"/api/events/{EV}/matches/{pid}/{name}.jpg/restore")


def _names(res, pid="p1"):
    return " ".join(sorted(Path(m["filename"]).stem for m in res["people"][pid]["matches"]))


def _new(res, pid="p1"):
    return " ".join(sorted(Path(m["filename"]).stem for m in res["people"][pid]["matches"] if m.get("is_new")))


def test_a_removed_photo_does_not_come_back(gala):
    gala.search(p1="a b", p2="a")
    gala.remove("p1", "a")
    res = gala.search(p1="a b c", p2="a")
    assert _names(res) == "b c"
    assert not (gala.out / "Alex" / "a.jpg").exists()
    assert _names(res, "p2") == "a", "removed for Alex only"
    assert res["people"]["p2"]["matches"][0]["shared_with"] == []
    # Even after a search that did not find it, or one without this person
    gala.search(p1="b")
    gala.search(names={"p2": "Bob"}, p2="a")
    assert _names(gala.search(p1="a b")) == "b"


def test_only_photos_never_shown_before_are_new(gala):
    assert _new(gala.search(p1="a")) == "", "nothing to compare a first search with"
    res = gala.search(p1="a b")
    assert _new(res) == "b"
    assert _new(gala.search(p1="a b c")) == "b c", "still to be reviewed"

    r = gala.client.post(f"/api/events/{EV}/results/seen", json={"person_id": "p1"})
    assert _new(r.json()["results"]) == ""
    gala.search(p1="a")
    assert _new(gala.search(p1="a b c")) == "", "already seen, even if absent in between"


def test_seen_applies_to_one_person_or_all(gala):
    gala.search(p1="a", p2="a")
    gala.search(p1="a b", p2="a c")
    res = gala.client.post(f"/api/events/{EV}/results/seen", json={"person_id": "p1"}).json()["results"]
    assert (_new(res), _new(res, "p2")) == ("", "c")
    res = gala.client.post(f"/api/events/{EV}/results/seen", json={"person_id": "all"}).json()["results"]
    assert _new(res, "p2") == ""


def test_results_of_an_older_version_are_compared_too(gala):
    res = gala.search(p1="a")
    res.pop("review")
    st.save_event_results(EV, res)
    assert _new(gala.search(p1="a b")) == "b"


def test_another_gallery_starts_afresh(gala):
    """IMG_0001.jpg of another gallery is not the photo that was removed."""
    gala.search(p1="a b")
    gala.remove("p1", "a")
    gala.event["source"] += "/."
    res = gala.search(p1="a b c")
    assert (_names(res), _new(res)) == ("a b c", "")


def test_restore_puts_the_photo_back_with_its_place(gala):
    import piexif

    gala.search(p1="a")
    res = gala.remove("p1", "a")
    assert [m["filename"] for m in res["review"]["removed"]["p1"]] == ["a.jpg"]
    assert not gala.out.exists()

    body = gala.restore("p1", "a").json()
    assert body["restored"] is True
    assert _names(body["results"]) == "a"
    assert body["results"]["review"]["removed"]["p1"] == []
    assert piexif.load(str(gala.out / "Alex" / "a.jpg"))["GPS"], "same place as the first export"
    assert _names(gala.search(p1="a")) == "a"
    assert gala.restore("p1", "a").status_code == 404


def test_restore_without_the_original_waits_for_the_next_search(gala):
    gala.search(p1="a b")
    gala.remove("p1", "a")
    hidden = gala.src.parent / "a.jpg"
    (gala.src / "a.jpg").rename(hidden)
    body = gala.restore("p1", "a").json()
    assert body["restored"] is False
    assert _names(body["results"]) == "b"
    hidden.rename(gala.src / "a.jpg")
    assert _names(gala.search(p1="a b")) == "a b"


def test_burst_choice_survives_a_new_search(gala, monkeypatch):
    """The three shots look alike; with the duplicate filter on, Focal keeps "a" and the user prefers "b"."""
    import core.pipeline as pipe

    monkeypatch.setattr(pipe, "_compute_image_quality_metrics", lambda p: ({"a.jpg": 300.0}.get(p.name, 100.0), 0b1011))
    gala.event["filter_duplicates"] = True
    res = gala.search(p1="a b c")
    assert _names(res) == "a"
    burst_id = next(iter(res["people"]["p1"]["burst_groups"]))
    r = gala.client.post(
        f"/api/events/{EV}/bursts/{burst_id}/select", json={"person_id": "p1", "keep_filenames": ["b.jpg"]}
    )
    assert _names(r.json()["results"]) == "b"
    res = gala.search(p1="a b c")
    assert (_names(res), _new(res)) == ("b", "")


def test_removing_a_photo_does_not_bring_in_its_duplicates(gala, monkeypatch):
    import core.pipeline as pipe

    monkeypatch.setattr(pipe, "_compute_image_quality_metrics", lambda p: ({"a.jpg": 300.0}.get(p.name, 100.0), 0b1011))
    gala.event["filter_duplicates"] = True
    gala.search(p1="a b c")
    gala.remove("p1", "a")
    assert _names(gala.search(p1="a b c")) == ""
