"""Episode-local task milestones with safe partial-reset semantics."""

from collections.abc import Sequence

import torch


class PlacementProgress:
    """Per-episode milestones, each latched the first time it is observed.

    * ``grasped``: both jaws hold the vial off the desk for ``grasp_steps`` consecutive steps,
    * ``lifted``: the vial's lowest point has cleared the basket rim,
    * ``released``: after the lift, the jaws let go of the vial over the basket interior,
    * ``success``: after the lift, the released vial is at rest with its lowest point inside the basket, in any
      orientation,
    * ``missed``: after the lift, the released vial came to rest outside the basket (a failure).
    """

    def __init__(self, num_envs: int, device: str | torch.device, grasp_steps: int = 2):
        self.grasp_steps = grasp_steps
        self.grasped = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.lifted = torch.zeros_like(self.grasped)
        self.released = torch.zeros_like(self.grasped)
        self.success = torch.zeros_like(self.grasped)
        self.missed = torch.zeros_like(self.grasped)
        self.grasp_count = torch.zeros(num_envs, dtype=torch.long, device=device)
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
        self.time_to_success[ids] = -1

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
        self.grasp_count.copy_(torch.where(holding, self.grasp_count + 1, torch.zeros_like(self.grasp_count)))
        self.grasped |= self.grasp_count >= self.grasp_steps
        self.lifted |= cleared
        self.released |= self.lifted & released_over_basket
        self.missed |= self.lifted & settled_outside & ~self.success
        newly_successful = ~self.success & self.lifted & settled_in_basket
        self.time_to_success.copy_(torch.where(newly_successful, step, self.time_to_success))
        self.success |= newly_successful
        return self.success.clone()


def placement_progress(env) -> PlacementProgress:
    """Return the episode progress shared by the success termination, rewards and observations."""
    if not hasattr(env, "_so101_placement_progress"):
        env._so101_placement_progress = PlacementProgress(env.num_envs, env.device)
    return env._so101_placement_progress
