"""Episode-local task milestones with safe partial-reset semantics."""

from collections.abc import Sequence

import torch


class PlacementProgress:
    """Per-episode milestones, each latched once its physical condition has held for consecutive steps.

    * ``grasped``: both jaws hold the vial off the desk for ``grasp_steps`` consecutive steps,
    * ``lifted``: the vial's lowest point has cleared the basket rim,
    * ``released``: after the lift, the jaws stay off the vial over the basket interior for ``release_steps``,
    * ``success``: after the lift, the released vial rests with its lowest point inside the basket, in any
      orientation, for ``stable_steps`` consecutive steps,
    * ``missed``: after the lift, the released vial rests outside the basket for ``stable_steps`` (a failure).

    Single-step samples are not trusted: a contact sensor can read zero for one step while the jaws still carry the
    vial, which would otherwise latch release, success or a miss in mid-transport.
    """

    def __init__(
        self,
        num_envs: int,
        device: str | torch.device,
        grasp_steps: int = 2,
        release_steps: int = 3,
        stable_steps: int = 10,
    ):
        self.grasp_steps = grasp_steps
        self.release_steps = release_steps
        self.stable_steps = stable_steps
        self.grasped = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.lifted = torch.zeros_like(self.grasped)
        self.released = torch.zeros_like(self.grasped)
        self.success = torch.zeros_like(self.grasped)
        self.missed = torch.zeros_like(self.grasped)
        self.grasp_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.release_count = torch.zeros_like(self.grasp_count)
        self.stable_count = torch.zeros_like(self.grasp_count)
        self.outside_count = torch.zeros_like(self.grasp_count)
        self.time_to_success = torch.full((num_envs,), -1, dtype=torch.long, device=device)

    def reset(self, env_ids: Sequence[int] | slice | torch.Tensor | None = None) -> None:
        """Reset only the requested environments."""
        ids = slice(None) if env_ids is None else env_ids
        self.grasped[ids] = False
        self.lifted[ids] = False
        self.released[ids] = False
        self.success[ids] = False
        self.missed[ids] = False
        self.grasp_count[ids] = 0
        self.release_count[ids] = 0
        self.stable_count[ids] = 0
        self.outside_count[ids] = 0
        self.time_to_success[ids] = -1

    @staticmethod
    def _count(counter: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Advance a consecutive-step counter in place, restarting it wherever the condition fails."""
        counter.copy_(torch.where(condition, counter + 1, torch.zeros_like(counter)))
        return counter

    def update(
        self,
        holding: torch.Tensor,
        cleared: torch.Tensor,
        released_over_basket: torch.Tensor,
        settled_in_basket: torch.Tensor,
        settled_outside: torch.Tensor,
        step: torch.Tensor,
    ) -> torch.Tensor:
        """Latch milestones from the current physical state and return confirmed success."""
        self.grasped |= self._count(self.grasp_count, holding) >= self.grasp_steps
        self.lifted |= cleared
        self.released |= self._count(self.release_count, self.lifted & released_over_basket) >= self.release_steps
        stable_in = self._count(self.stable_count, self.lifted & settled_in_basket) >= self.stable_steps
        stable_out = self._count(self.outside_count, self.lifted & settled_outside) >= self.stable_steps
        self.missed |= stable_out & ~self.success
        newly_successful = ~self.success & stable_in
        self.time_to_success.copy_(torch.where(newly_successful, step, self.time_to_success))
        self.success |= newly_successful
        return self.success.clone()


def placement_progress(env) -> PlacementProgress:
    """Return the episode progress shared by the success termination, rewards and observations."""
    if not hasattr(env, "_so101_placement_progress"):
        env._so101_placement_progress = PlacementProgress(env.num_envs, env.device)
    return env._so101_placement_progress
