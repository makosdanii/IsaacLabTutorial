import torch

from isaaclab_tutorial.tasks.place_vial.mdp.progress import PlacementProgress

T = torch.tensor([True])
F = torch.tensor([False])


def _update(state, step, holding=F, cleared=F, released=F, inside=F, outside=F):
    return state.update(holding, cleared, released, inside, outside, torch.tensor([step]))


def test_milestones_latch_and_success_requires_stability():
    state = PlacementProgress(1, "cpu", grasp_steps=2, release_steps=2, stable_steps=3)

    _update(state, 0, holding=T)
    assert not state.grasped.item(), "one holding sample is not a grasp"
    _update(state, 1, holding=T, cleared=T)
    assert state.grasped.item() and state.lifted.item() and not state.released.item()

    _update(state, 2, released=T)
    assert not state.released.item(), "one contact-free sample is not a release"
    _update(state, 3, released=T)
    assert state.released.item()
    assert state.grasped.item() and state.lifted.item(), "milestones stay latched after the jaws open"

    for step in (4, 5):
        assert not _update(state, step, inside=T).item()
    assert _update(state, 6, inside=T).item()
    assert state.time_to_success.item() == 6


def test_single_settled_sample_is_neither_success_nor_miss():
    state = PlacementProgress(1, "cpu", stable_steps=3)
    _update(state, 0, cleared=T)
    _update(state, 1, inside=T)
    _update(state, 2, outside=T)
    _update(state, 3, inside=T)
    assert not state.success.item() and not state.missed.item()
    assert state.stable_count.item() == 1


def test_miss_requires_stability_and_lift():
    state = PlacementProgress(1, "cpu", stable_steps=2)
    _update(state, 0, outside=T)
    _update(state, 1, outside=T)
    assert not state.missed.item(), "an unlifted vial cannot be missed"
    _update(state, 2, cleared=T, outside=T)
    assert not state.missed.item()
    _update(state, 3, outside=T)
    assert state.missed.item()


def test_partial_reset_does_not_touch_other_environments():
    state = PlacementProgress(3, "cpu", grasp_steps=1, release_steps=1, stable_steps=1)
    ones = torch.ones(3, dtype=torch.bool)
    state.update(ones, ones, ones, ones, ~ones, torch.ones(3, dtype=torch.long))
    state.reset(torch.tensor([1]))
    assert state.grasped.tolist() == [True, False, True]
    assert state.lifted.tolist() == [True, False, True]
    assert state.released.tolist() == [True, False, True]
    assert state.success.tolist() == [True, False, True]
    assert state.stable_count.tolist() == [1, 0, 1]
    assert state.time_to_success.tolist() == [1, -1, 1]
