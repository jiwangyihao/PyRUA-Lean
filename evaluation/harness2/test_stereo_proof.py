"""The extra view must be the exact native capture for this completed action."""
from copy import deepcopy

import pytest

from round2_system1 import stereo_frame_gate


def sample():
    images = [{"mimeType": "image/png", "sha256": h * 64} for h in "abc"]
    request = {"status": "pass", "inference_id": "judge-2", "current_step": 2,
               "current_camera_names": ["agentview", "wrist", "agentview_right"], "current_images": images}
    motion = {"step": 2, "started_monotonic_ns": 101, "ended_monotonic_ns": 151,
              "begin_ref": "bridge:5", "end_ref": "bridge:7"}
    capture = {"episode": "pair", "event": "snapshot_image", "camera": "agentview_right",
               "native_camera": "robot0_agentview_right", "step": 2, "width": 768, "height": 768,
               "sha256": "c" * 64, "physics_steps": 160, "monotonic_ns": 150}
    return request, motion, capture


def test_stereo_identity_records_exact_capture_and_motion_references():
    request, motion, capture = sample()
    result = stereo_frame_gate("pair", [request], [motion], [(capture, "bridge:6")])
    assert result["status"] == "pass"
    evidence = request["stereo_frame"]
    assert (evidence["capture_ref"], evidence["action_begin_ref"], evidence["action_end_ref"]) == (
        "bridge:6", "bridge:5", "bridge:7")
    assert evidence["physics_steps"] == 160 and evidence["sha256"] == "c" * 64


@pytest.mark.parametrize("mismatch", ["missing", "later-frame", "other-episode", "render-error", "after-action",
                                      "wrong-camera", "resized", "content", "swapped-views", "unverified-wire",
                                      "duplicate-frame", "duplicate-motion", "missing-step"])
def test_no_credit_for_unjoined_current_stereo_image(mismatch):
    request, motion, capture = sample()
    rows, motions = [(capture, "bridge:6")], [motion]
    if mismatch == "missing": rows.clear()
    elif mismatch == "later-frame": capture["step"] += 1
    elif mismatch == "other-episode": capture["episode"] = "other"
    elif mismatch == "render-error": capture["event"] = "snapshot_image_error"
    elif mismatch == "after-action": capture["monotonic_ns"] = 152
    elif mismatch == "wrong-camera": capture["native_camera"] = "robot0_agentview_left"
    elif mismatch == "resized": capture["width"] = 256
    elif mismatch == "content": request["current_images"][-1]["sha256"] = "b" * 64
    elif mismatch == "swapped-views": request["current_camera_names"][1:] = ["agentview_right", "wrist"]
    elif mismatch == "unverified-wire": request["status"] = "unobserved"
    elif mismatch == "duplicate-frame": rows.append((deepcopy(capture), "bridge:8"))
    elif mismatch == "duplicate-motion": motions.append(deepcopy(motion))
    elif mismatch == "missing-step": request.pop("current_step")
    assert stereo_frame_gate("pair", [request], motions, rows)["status"] != "pass"
