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


class FaramaEmptyEnv(MiniGridEnv):
    @staticmethod
    def _mission():
        return "get to the green goal square"

    def __init__(
        self,
        *,
        size=7,
        goal_pos=(1, 1),
        agent_start_pos=None,
        show_goal=True,
        max_steps=36,
        **kwargs,
    ):
        self.goal_pos = goal_pos
        self.agent_start_pos = agent_start_pos
        self.show_goal = show_goal
        super().__init__(
            mission_space=MissionSpace(mission_func=self._mission),
            grid_size=size,
            max_steps=max_steps,
            see_through_walls=True,
            **kwargs,
        )

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)
        self.put_obj(Goal() if self.show_goal else HiddenGoal(), *self.goal_pos)
        if self.agent_start_pos is None:
            self.place_agent()
        else:
            self.agent_pos = self.agent_start_pos
            self.agent_dir = 0
        self.mission = self._mission()

    def _reward(self):
        return 1.0


# Preserve direct imports from the pilot.
FaramaEmptyEnv1 = FaramaEmptyEnv

for number, small_goal, large_goal in ((1, (1, 1), (1, 1)), (2, (5, 5), (10, 10))):
    small = {"goal_pos": small_goal}
    large = {"size": 12, "goal_pos": large_goal, "max_steps": 10000}
    for name, kwargs in (
        (f"5x5-env{number}", small),
        (f"Random-5x5-env{number}-NoGoalVis", {**small, "show_goal": False}),
        (f"env{number}", {**large, "agent_start_pos": (1, 1)}),
        (f"Random-env{number}", large),
        (f"Random-NoGoalVis-env{number}", {**large, "show_goal": False}),
    ):
        register(
            id=f"MiniGrid-Empty-{name}-v0",
            entry_point=f"{__name__}:FaramaEmptyEnv",
            kwargs=kwargs,
            reward_threshold=0.95,
        )

# The original IDs resolve to Farama's standard Empty environments in Gymnasium.
for name, size in (
    ("Random-5x5", 5),
    ("6x6", 6),
    ("Random-6x6", 6),
    ("8x8", 8),
    ("16x16", 16),
):
    register(
        id=f"MiniGrid-Gridworld-Empty-{name}-v0",
        entry_point=f"{__name__}:FaramaEmptyEnv",
        kwargs={
            "size": size,
            "goal_pos": (size - 2, size - 2),
            "max_steps": 4 * (size - 4) ** 2,
        },
        reward_threshold=0.95,
    )
