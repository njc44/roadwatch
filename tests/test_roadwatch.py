import numpy as np

from roadwatch.events import IncidentDetector, Lane, Rules
from roadwatch.report import build_agent

LANES = [Lane("lane 1", 0, 3.5, 1), Lane("lane 2", 3.5, 7, 1)]


def run(path, seconds, fps=25, noise=0.1, rules=None):
    rng = np.random.default_rng(0)
    d, out = IncidentDetector(LANES, rules), []
    for n in range(int(seconds * fps)):
        x, y = path(n / fps)
        out += d.update(1, n / fps, x + rng.normal(0, noise), y + rng.normal(0, noise))
    return out


def kinds(i):
    return {k.kind for k in i}


def test_normal_driving_is_not_flagged():
    assert run(lambda t: (1.7, 20 * t), 8) == []


def test_speeding_and_speed_is_accurate():
    i = run(lambda t: (1.7, 30 * t), 4)  # 108 km/h
    assert kinds(i) == {"speeding"} and abs(i[0].speed_kmh - 108) < 4


def test_wrong_way():
    assert kinds(run(lambda t: (1.7, 100 - 15 * t), 4)) == {"wrong_way"}


def test_sudden_but_not_gentle_lane_change():
    sudden = lambda t: (1.7 + 3.5 * np.clip(t - 3, 0, 1), 20 * t)
    gentle = lambda t: (1.7 + 3.5 * np.clip((t - 1) / 6, 0, 1), 20 * t)
    assert kinds(run(sudden, 6)) == {"sudden_lane_change"}
    assert run(gentle, 9) == []


def test_stopped_vehicle():
    assert kinds(run(lambda t: (1.7, 50), 7)) == {"stopped_vehicle"}


INC = {"kind": "speeding", "track_id": 7, "time_s": 3.2, "lane": "lane 1", "speed_kmh": 108.4,
       "detail": {"limit_kmh": 80.0}}


def test_agent_accepts_grounded_report():
    s = build_agent(lambda p: "Vehicle 7 drove at 108.4 km/h in lane 1. The limit is 80 km/h.").invoke({"incident": INC})
    assert s["source"] == "llm" and s["severity"] == "high"


def test_agent_rejects_invented_numbers():
    s = build_agent(lambda p: "Vehicle 7 drove at 140 km/h.").invoke({"incident": INC})
    assert s["source"] == "template" and "108.4" in s["draft"]


def test_agent_survives_model_outage():
    def down(p):
        raise ConnectionError
    assert build_agent(down).invoke({"incident": INC})["source"] == "template"


def make_pipeline(frames):
    """Real pipeline with a fake detector and tracker, so no model is needed."""
    import supervision as sv

    from roadwatch.config import CameraConfig
    from roadwatch.pipeline import Pipeline

    cam = CameraConfig([[0, 0], [100, 0], [100, 400], [0, 400]], 7, 40, LANES, Rules(speed_limit_kmh=50))
    it = iter(frames)

    class Tracker:
        def update(self, d):
            d.tracker_id = np.arange(len(d))
            return d

    return Pipeline(cam, lambda f: sv.Detections(np.array([next(it)], np.float32)), Tracker(), (640, 480))


def test_pipeline_turns_pixels_into_speed():
    boxes = [[15, 4 * n, 35, 20 + 4 * n] for n in range(50)]  # 4 px = 0.4 m per frame
    p = make_pipeline(boxes)
    results = [p.process(None, n / 25) for n in range(50)]
    assert abs(results[-1].vehicles[0].speed_kmh - 36) < 1
    assert not any(r.incidents for r in results)


def test_box_cut_off_by_frame_edge_is_not_measured():
    p = make_pipeline([[0, 100, 40, 160]])  # touches the left edge
    assert p.process(None, 0).vehicles[0].road is None


def test_old_vehicles_are_forgotten():
    d = IncidentDetector(LANES)
    d.update(1, 0.0, 1, 1)
    d.forget(60.0)
    assert not d.history


def test_slow_reports_do_not_block_submit():
    import time

    from roadwatch.events import Incident
    from roadwatch.worker import ReportWorker

    def slow(p):
        time.sleep(0.3)
        return "Vehicle 7 at 60 km/h."

    w = ReportWorker(build_agent(slow))
    start = time.time()
    w.submit(Incident("wrong_way", 7, 1.0, "lane 1", 60.0, {"distance_m": 8.0}))
    assert time.time() - start < 0.1
    assert w.close()[0]["severity"] == "critical"


def test_position_outside_measured_zone_is_not_measured():
    p = make_pipeline([[300, 100, 340, 160]])  # right of the 0-100 px zone, clear of the edge
    assert p.process(None, 0).vehicles[0].road is None


def test_every_gallery_scenario():
    from scripts.scenario_gallery import SCENARIOS, simulate

    for title, want, path in SCENARIOS:
        got = {i.kind for _, i in simulate(path)[1]}
        assert got == ({want} if want else set()), title
