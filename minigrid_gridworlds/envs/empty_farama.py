from gymnasium.envs.registration import register
from minigrid.core.constants import OBJECT_TO_IDX
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Goal
from minigrid.minigrid_env import MiniGridEnv


class HiddenGoal(Goal):
    def encode(self):
        # Preserve the legacy observation's black color index.
        return OBJECT_TO_IDX["goal"], 6, 0

    def render(self, img):
        # Leave the tile background visible.
        pass


class FaramaEmptyEnv1(MiniGridEnv):
    @staticmethod
    def _mission():
        return "get to the green goal square"

    def __init__(self, *, show_goal=True, max_steps=36, **kwargs):
        self.show_goal = show_goal
        super().__init__(
            mission_space=MissionSpace(mission_func=self._mission),
            grid_size=7,
            max_steps=max_steps,
            see_through_walls=True,
            **kwargs,
        )

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)
        self.put_obj(Goal() if self.show_goal else HiddenGoal(), 1, 1)
        self.place_agent()
        self.mission = self._mission()

    def _reward(self):
        return 1.0


register(
    id="MiniGrid-Empty-5x5-env1-v0",
    entry_point=f"{__name__}:FaramaEmptyEnv1",
    reward_threshold=0.95,
)

register(
    id="MiniGrid-Empty-Random-5x5-env1-NoGoalVis-v0",
    entry_point=f"{__name__}:FaramaEmptyEnv1",
    kwargs={"show_goal": False},
    reward_threshold=0.95,
)
