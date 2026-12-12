import json
from dataclasses import replace

from conveyor_tracker import SimConfig, simulate
from conveyor_tracker.cli import main
from conveyor_tracker.report import render_markdown, run_simulation

CFG = SimConfig(frames=450, seed=3)


def test_simulation_is_deterministic():
    a, b = simulate(CFG), simulate(CFG)
    assert [len(f) for f in a.frames] == [len(f) for f in b.frames]
    assert a.frames[100] == b.frames[100]


def test_clean_detections_give_perfect_counts():
    cfg = replace(CFG, miss_rate=0, class_confusion=0, false_positives_per_frame=0, box_jitter_px=0)
    res, ev = run_simulation(cfg, line_x=320)
    assert ev.gt_count > 10
    assert ev.count_accuracy == 1.0
    assert ev.double_counted == 0 and ev.false_counts == 0
    assert ev.class_accuracy == 1.0
    assert ev.wrong_ejects == 0 and ev.missed_ejects == 0
    assert ev.mean_timing_error_ms < 5


def test_noisy_detections_stay_accurate():
    res, ev = run_simulation(replace(CFG, miss_rate=0.2), line_x=320)
    assert ev.count_accuracy >= 0.95
    assert ev.double_counted <= 1
    assert ev.class_accuracy >= 0.95
    assert ev.mean_timing_error_ms < 40  # well inside an 80 ms valve pulse


def test_report_contains_sections():
    res, ev = run_simulation(CFG, line_x=320)
    md = render_markdown(CFG, 320, res, ev)
    assert "## Counts by class" in md and "Modbus RTU ON frame" in md


def test_cli_simulate_writes_report(tmp_path):
    out = tmp_path / "r.md"
    assert main(["simulate", "--frames", "300", "--no-sweep", "--report", str(out)]) == 0
    assert out.read_text().startswith("# Conveyor tracking report")


def test_cli_track_jsonl(tmp_path, capsys):
    path = tmp_path / "d.jsonl"
    lines = [json.dumps({"frame": f, "detections": [
        {"box": [10 + 20 * f, 100, 60 + 20 * f, 150], "cls": "PET", "conf": 0.9}]})
        for f in range(25)]
    path.write_text("\n".join(lines))
    assert main(["track", str(path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["totals"] == {"PET": 1}
    assert out["commands"][0]["modbus_on"] == "01050000ff008c3a"
