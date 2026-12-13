from harness import progress, vision


def band(name, reference, model):
    return {"band": name, "reference": reference, "model": model}


def metrics(bottom_model, bottom_ref=0.49, iou=0.65):
    return {"iou": iou, "ref_aspect": 0.74, "model_aspect": 0.75,
            "bands": [band("top", 0.3, 0.3), band("upper-middle", 0.5, 0.5), band("middle", 0.6, 0.6),
                      band("lower-middle", 0.5, 0.52), band("bottom", bottom_ref, bottom_model)]}


def test_findings_have_stable_keys():
    found = vision.silhouette_findings(metrics(0.29))
    assert [f["key"] for f in found] == ["bottom:narrower"] and abs(found[0]["gap"] - 0.20) < 1e-6
    assert vision.silhouette_findings(metrics(0.70))[0]["key"] == "bottom:wider"
    assert vision.silhouette_findings(metrics(0.47)) == [] and vision.silhouette_findings(None) == []


def test_a_hint_that_never_changes_is_marked_and_then_dropped():
    """What happened with the bear: 'bottom is narrower (0.29 vs 0.49)' in every single step, because the
    reference outline contained the cast shadow. The model moved the legs back and forth for ten steps."""
    tracker = progress.Tracker()
    texts = []
    for value in (0.29, 0.29, 0.28, 0.31, 0.28, 0.30, 0.29):
        m = metrics(value)
        texts.append(vision.silhouette_text(m, tracker.repeats(vision.silhouette_findings(m)),
                                            progress.STALE_AFTER, progress.DROP_AFTER))
    assert all("bottom is narrower" in t for t in texts[:5])
    assert all("told" not in t for t in texts[:3])
    assert "[told 3 times, your edits did not change it]" in texts[3] and "judge that part by eye" in texts[3]
    assert "[told 4 times" in texts[4]
    assert all("bottom" not in t and "By height band" not in t for t in texts[5:]), texts[5:]
    assert all(t.startswith("SILHOUETTE vs reference") and "overlap 65%" in t for t in texts)


def test_a_hint_that_gets_better_keeps_being_reported():
    tracker = progress.Tracker()
    counts = []
    for value in (0.20, 0.27, 0.33, 0.37, 0.40, 0.42):          # the gap shrinks: 0.29, 0.22, 0.16, 0.12, 0.09, 0.07
        counts.append(tracker.repeats(vision.silhouette_findings(metrics(value))).get("bottom:narrower"))
    assert max(c for c in counts if c is not None) < progress.STALE_AFTER, counts


def test_a_hint_that_went_away_starts_from_zero_when_it_comes_back():
    tracker = progress.Tracker()
    for _ in range(4):
        tracker.repeats(vision.silhouette_findings(metrics(0.29)))
    assert tracker.repeats(vision.silhouette_findings(metrics(0.48))) == {}
    assert tracker.repeats(vision.silhouette_findings(metrics(0.29))) == {"bottom:narrower": 0}


def test_the_tracker_survives_a_restart():
    tracker = progress.Tracker()
    for _ in range(3):
        tracker.repeats(vision.silhouette_findings(metrics(0.29)))
    assert tracker.state()["boxes"] == {}
    again = progress.Tracker(tracker.state())
    assert again.repeats(vision.silhouette_findings(metrics(0.29))) == {"bottom:narrower": 3}
    assert progress.Tracker({"hints": "nonsense"}).repeats([]) == {} and progress.Tracker(None).state()["moved"] == {}


def part(name, x, size=0.1):
    return {"name": name, "min": [x - size / 2, 0.0, 0.0], "max": [x + size / 2, size, size]}


def scene(leg_x):
    return [part("body", 0.0, 0.3), part("leg_L", -leg_x), part("leg_R", leg_x)]


def test_parts_moved_back_and_forth_are_reported():
    tracker = progress.Tracker()
    notes, prev = [], scene(0.15)
    for x, iou in ((0.20, 0.67), (0.13, 0.72), (0.18, 0.66), (0.21, 0.55), (0.14, 0.71), (0.19, 0.64)):
        cur = scene(x)
        notes.append(tracker.churn(prev, cur, iou))
        prev = cur
    assert notes[:3] == [None, None, None]
    assert notes[3] and "'leg_L', 'leg_R' have been changed in each of the last 4 steps, one way and then back again" in notes[3]
    assert "did not improve (67% -> 72% -> 66% -> 55%)" in notes[3] and "going back and forth" in notes[3]
    assert "Keep the version you have now" in notes[3] and "'body'" not in notes[3]
    assert notes[4] is None, "not repeated every single step"
    assert notes[5] and "last 6 steps" in notes[5] and "going back and forth" in notes[5]


def test_a_part_that_is_being_worked_on_is_not_called_going_back_and_forth():
    """From a real job: a vest in the middle of the body was a sphere, then wider, then a cylinder, then cut out.
    Nothing done to it can change the outline, so the overlap stayed where it was - and the model was told it was
    going back and forth."""
    def vest(width, depth, height):
        return [part("body", 0.0, 0.5),
                {"name": "vest", "min": [-width / 2, -depth / 2, 0.2], "max": [width / 2, depth / 2, 0.2 + height]}]

    tracker = progress.Tracker()
    prev, notes = vest(0.20, 0.20, 0.20), []
    for shape, iou in (((0.26, 0.20, 0.20), 0.85), ((0.30, 0.24, 0.20), 0.86), ((0.30, 0.24, 0.26), 0.85),
                       ((0.34, 0.26, 0.28), 0.85)):
        cur = vest(*shape)
        notes.append(tracker.churn(prev, cur, iou))
        prev = cur
    assert notes[:3] == [None, None, None]
    assert notes[3] and "'vest' has been changed in each of the last 4 steps" in notes[3]
    assert "back and forth" not in notes[3] and "did not improve" not in notes[3], notes[3]
    assert "the overlap with the reference went 85% -> 86% -> 85% -> 85% meanwhile" in notes[3]
    assert "If the views do not show it getting better, leave it as it is now" in notes[3]


def test_both_kinds_of_change_get_their_own_sentence():
    tracker = progress.Tracker()

    def both(leg_x, hat):
        return scene(leg_x) + [{"name": "hat", "min": [-hat, -hat, 0.5], "max": [hat, hat, 0.5 + hat]}]

    prev, note = both(0.15, 0.05), None
    for x, hat in ((0.20, 0.07), (0.13, 0.09), (0.18, 0.11), (0.12, 0.13)):
        cur = both(x, hat)
        note = tracker.churn(prev, cur, 0.6)
        prev = cur
    assert note and "'leg_L', 'leg_R' have been changed" in note and "That is going back and forth." in note
    assert "'hat' has been changed in each of the last 4 steps. If the views do not show it getting better" in note
    assert note.count("overlap") == 1, "the overlap is quoted once"


def test_steady_improvement_is_not_called_going_in_circles():
    tracker = progress.Tracker()
    prev, notes = scene(0.10), []
    for x, iou in ((0.12, 0.50), (0.14, 0.58), (0.16, 0.66), (0.18, 0.74), (0.20, 0.80)):
        cur = scene(x)
        notes.append(tracker.churn(prev, cur, iou))
        prev = cur
    assert notes == [None] * 5


def test_a_part_left_alone_for_a_step_starts_again():
    tracker = progress.Tracker()
    prev = scene(0.15)
    for x in (0.20, 0.13, 0.18):
        cur = scene(x)
        assert tracker.churn(prev, cur, None) is None
        prev = cur
    assert tracker.churn(prev, prev, None) is None                      # nothing moved
    for x in (0.20, 0.13, 0.18):
        cur = scene(x)
        assert tracker.churn(prev, cur, None) is None
        prev = cur
    note = tracker.churn(prev, scene(0.22), None)
    assert note and "each of the last 4 steps, one way and then back again. That is" in note and "overlap" not in note


def test_tiny_shifts_and_new_parts_do_not_count():
    tracker = progress.Tracker()
    prev = scene(0.15)
    for k in range(6):
        cur = scene(0.15 + 0.0005 * k) + [part(f"button_{k}", 0.0, 0.01)]
        assert tracker.churn(prev, cur, 0.6) is None
        prev = cur
    assert tracker.churn(None, scene(0.3), 0.6) is None and tracker.churn(scene(0.3), [], None) is None


# --------------------------------------------------------------------------- steps that make it worse

def figure(cap_z=0.92, cap_h=0.58, arm_x=0.35, extra=()):
    """A body with a big cap on top and two arms: the boxes the spatial report gives."""
    def box(name, cx, cz, w, h, d=0.3):
        return {"name": name, "min": [cx - w / 2, -d / 2, cz - h / 2], "max": [cx + w / 2, d / 2, cz + h / 2]}
    return [box("body", 0.0, 0.35, 0.5, 0.7), box("cap", 0.0, cap_z, 1.0, cap_h),
            box("arm_L", -arm_x, 0.4, 0.2, 0.1), box("arm_R", arm_x, 0.4, 0.2, 0.1)] + list(extra)


def test_a_step_that_makes_the_outline_worse_says_what_it_changed_and_where_it_was():
    """From a real job: at step 6 the model lifted and flattened the biggest part 'so that the forehead shows'.
    The overlap fell from 85% to 80%, nothing was said, and twenty steps of detail were built on top of it."""
    tracker = progress.Tracker()
    assert tracker.worse(4, 0.84, figure(), figure()) is None
    assert tracker.worse(5, 0.85, figure(), figure()) is None
    note = tracker.worse(6, 0.80, figure(), figure(cap_z=0.95, cap_h=0.52))
    assert note and note.startswith("This step made the outline fit the reference WORSE: overlap 85% -> 80%.")
    assert "It changed 'cap' (height 0.58 -> 0.52, centre z 0.92 -> 0.95)." in note
    assert "put those parts back where they were" in note and "the OTHER part involved" in note
    assert "'body'" not in note and "arm" not in note
    assert tracker.best() == {"overlap": 0.85, "step": 5}


def test_a_step_that_goes_on_sliding_also_names_the_best_there_was():
    tracker = progress.Tracker()
    tracker.worse(5, 0.85, figure(), figure())
    tracker.worse(6, 0.80, figure(), figure(cap_z=0.95, cap_h=0.52))
    note = tracker.worse(7, 0.77, figure(cap_z=0.95, cap_h=0.52), figure(cap_z=0.99, cap_h=0.52))
    assert note and "overlap 80% -> 77% (the best so far was 85% after step 5)." in note
    assert "It changed 'cap' (centre z 0.95 -> 0.99)." in note


def test_new_parts_that_made_the_outline_worse_are_named():
    tracker = progress.Tracker()
    tracker.worse(1, 0.80, [], figure())
    horn = {"name": "horn", "min": [0.5, -0.1, 0.9], "max": [0.9, 0.1, 1.1]}
    note = tracker.worse(2, 0.74, figure(), figure(extra=[horn]))
    assert note and "overlap 80% -> 74%." in note and "New in this step: 'horn'." in note and "against tile 1" in note
    assert "put those parts back" not in note
    plain = progress.Tracker()
    plain.worse(1, 0.80, [], figure())
    assert plain.worse(2, 0.74, figure(), figure()).endswith("Compare tile 2 with tile 1 before you go on.")


def test_a_slow_slide_below_the_best_is_recalled_a_few_times_and_no_more():
    tracker = progress.Tracker()
    tracker.worse(5, 0.85, figure(), figure())
    slid, notes = figure(cap_z=0.96, cap_h=0.50), {}
    for step, overlap in enumerate([0.84, 0.83, 0.815] + [0.80] * 12, start=6):
        notes[step] = tracker.worse(step, overlap, slid, slid)
    assert [step for step, note in notes.items() if note] == [9, 12, 15], "every third step, three times"
    assert notes[9].startswith("The outline fitted the reference better after step 5 (overlap 85%) than it does now (80%).")
    assert "Since then: 'cap' (height 0.58 -> 0.50, centre z 0.92 -> 0.96)." in notes[9]
    assert "sizes and positions come before details" in notes[9]
    assert progress.REMIND_GAP == 3 and progress.REMIND_TIMES == 3


def test_getting_back_to_the_best_ends_the_reminders_and_moves_the_mark():
    tracker = progress.Tracker()
    tracker.worse(1, 0.85, figure(), figure())
    assert tracker.worse(2, 0.78, figure(), figure(cap_z=0.99))
    assert tracker.worse(3, 0.86, figure(cap_z=0.99), figure()) is None, "back, and better than it has ever been"
    assert tracker.best() == {"overlap": 0.86, "step": 3}
    assert tracker.worse(4, 0.857, figure(), figure()) is None, "within half a percent of the best is as good"
    assert tracker.best() == {"overlap": 0.86, "step": 4}
    assert all(tracker.worse(step, 0.85, figure(), figure()) is None for step in range(5, 12)), "one percent is no slide"


def test_a_mirrored_pair_is_one_entry_and_small_changes_are_only_counted():
    def button(z):
        return {"name": "button", "min": [-0.015, -0.16, z], "max": [0.015, -0.13, z + 0.03]}

    tracker = progress.Tracker()
    before = figure(extra=[button(0.30)])
    tracker.worse(1, 0.80, before, before)
    note = tracker.worse(2, 0.70, before, figure(arm_x=0.45, extra=[button(0.35)]))
    assert "It changed 'arm_L', 'arm_R' (centre x -0.35 -> -0.45); and 1 smaller change." in note, note


def test_without_a_measurement_there_is_no_verdict():
    tracker = progress.Tracker()
    assert tracker.worse(1, None, figure(), figure()) is None and tracker.worse(1, 0.5, figure(), []) is None
    assert tracker.best() is None


def test_the_best_outline_survives_a_restart():
    import json
    tracker = progress.Tracker()
    tracker.worse(5, 0.85, figure(), figure())
    tracker.worse(6, 0.80, figure(), figure(cap_z=0.95, cap_h=0.52))
    again = progress.Tracker(json.loads(json.dumps(tracker.state())))
    assert again.best() == {"overlap": 0.85, "step": 5}
    now = figure(cap_z=0.95, cap_h=0.52)
    assert again.worse(7, 0.80, now, now) is None and again.worse(8, 0.80, now, now) is None
    note = again.worse(9, 0.80, now, now)
    assert note and "better after step 5 (overlap 85%)" in note
    assert "Since then: 'cap' (height 0.58 -> 0.52, centre z 0.92 -> 0.95)." in note
    assert progress.Tracker({"best": "nonsense", "last": "x", "told": 3}).best() is None


def test_a_difference_the_model_did_not_work_on_is_not_called_unchangeable():
    """From a real job: 'the middle is narrower' was true. The model was busy with the face for three steps, was
    then told 'your edits did not change it - stop adjusting for it', and the hint was dropped for good."""
    tracker = progress.Tracker()
    finding = {"key": "upper-middle:narrower", "gap": 0.15}
    idle = [tracker.repeats([dict(finding, tried=False)])["upper-middle:narrower"] for _ in range(6)]
    assert idle == [0] * 6, "steps that did not touch the parts at that height say nothing about it"
    tried = [tracker.repeats([dict(finding, tried=True)])["upper-middle:narrower"] for _ in range(3)]
    assert tried == [1, 2, 3]
    assert tracker.repeats([dict(finding)])["upper-middle:narrower"] == 4, "without the flag every step counts"
