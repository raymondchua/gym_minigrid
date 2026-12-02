from gymnasium.envs.registration import register
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Floor, Goal, Lava, Wall
from minigrid.minigrid_env import MiniGridEnv

from ._farama_goal import HiddenGoal
from .wallholecenter import WallHoleCenterLayout


class FaramaWallHoleCenterEnv(WallHoleCenterLayout, MiniGridEnv):
    _grid_type = Grid
    _lava_type = Lava
    _floor_type = Floor

    @staticmethod
    def _mission():
        return "get to the green box"

    def _make_goal(self):
        return Goal() if self.show_goal else HiddenGoal()

    def __init__(
        self,
        *,
        size=12,
        obstacles_coverage=0.0,
        obstacles_seed=194,
        agent_start_pos=None,
        agent_start_dir=0,
        obstacle_type=Wall,
        max_steps=None,
        show_goal=True,
        wall_in_center=True,
        random_goal=False,
        **kwargs,
    ):
        self._configure_layout(
            size, obstacles_coverage, obstacles_seed, agent_start_pos, agent_start_dir,
            obstacle_type, max_steps, show_goal, wall_in_center, random_goal,
        )
        super().__init__(
            mission_space=MissionSpace(mission_func=self._mission),
            grid_size=size,
            max_steps=self.max_steps,
            see_through_walls=False,
            **kwargs,
        )
        self._init_obstacles()


large = {"size": 22, "obstacles_coverage": 0.3}
for name, kwargs in (
    ("WallHoleCenter", {}),
    ("WallHoleCenter-RandomGoal", {"random_goal": True}),
    ("WallHoleCenter-NoGoalVis", {"show_goal": False}),
    ("WallHoleCenter-20x20", large),
    ("WallHoleCenter-RandomGoal-20x20", {**large, "random_goal": True}),
    ("Center-20x20", {**large, "wall_in_center": False}),
    ("Center-RandomGoal-20x20", {**large, "wall_in_center": False, "random_goal": True}),
):
    register(
        id=f"MiniGrid-Gridworld-{name}-v0",
        entry_point=f"{__name__}:FaramaWallHoleCenterEnv",
        kwargs=kwargs,
        reward_threshold=0.95,
    )
