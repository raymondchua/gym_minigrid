from gymnasium.envs.registration import register
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Goal, Wall
from minigrid.minigrid_env import MiniGridEnv

from ._farama_goal import HiddenGoal
from .custom import _custom_wall_positions


class FaramaCustomEnv(MiniGridEnv):
    def __init__(
        self, *, layout, goal_pos, size=12, show_goal=True, max_steps=10000,
        agent_start_pos=None, agent_start_dir=0, **kwargs,
    ):
        self.goal_pos = goal_pos
        self.show_goal = show_goal
        self.obstacles = _custom_wall_positions(layout, size)
        self.agent_start_pos = agent_start_pos
        self.agent_start_dir = agent_start_dir
        super().__init__(
            mission_space=MissionSpace(mission_func=lambda: "get to the green goal square"),
            grid_size=size,
            max_steps=max_steps,
            **kwargs,
        )

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)
        for x, y in self.obstacles:
            self.put_obj(Wall(), x, y)
        self.put_obj(Goal() if self.show_goal else HiddenGoal(), *self.goal_pos)

        if self.agent_start_pos is None:
            # Match legacy starts by excluding the top-left cell during sampling.
            self.agent_pos, self.agent_dir = (1, 1), 0
            self.place_agent()
        else:
            self.agent_pos, self.agent_dir = self.agent_start_pos, self.agent_start_dir

    def _reward(self):
        return 1.0


left, right = (1, 6), (10, 6)
for layout, suffix, goal_pos, show_goal in (
    (2, "", left, True),
    (3, "", right, True),
    (4, "-GoalLeft", left, True),
    (4, "-GoalRight", right, True),
    (5, "", left, True),
    (5, "-NoGoalVis", left, False),
    (6, "", right, True),
    (6, "-GoalLeft", left, True),
    (6, "-NoGoalVis-GoalLeft", left, False),
    (7, "-GoalLeft", left, True),
    (7, "-GoalRight", right, True),
    (7, "-NoGoalVis-GoalLeft", left, False),
    (7, "-NoGoalVis-GoalRight", right, False),
):
    register(
        id=f"MiniGrid-GridworldEnv{layout}{suffix}-v0",
        entry_point=f"{__name__}:FaramaCustomEnv",
        kwargs={"layout": layout, "goal_pos": goal_pos, "show_goal": show_goal},
        reward_threshold=0.95,
    )

fixed_start = {"agent_start_pos": (5, 1), "agent_start_dir": 1}
for layout in (8, 9):
    for suffix, size, options in (
        ("", 12, {}),
        ("-NoGoalVis", 12, {"show_goal": False}),
        ("-5x5", 7, {}),
        ("-5x5-NoGoalVis", 7, {"show_goal": False}),
        ("-FixStartPos-5x5", 7, fixed_start),
        ("-FixStartPos-5x5-NoGoalVis", 7, {**fixed_start, "show_goal": False}),
    ):
        corner = 1 if layout == 8 else size - 2
        register(
            id=f"MiniGrid-GridworldEnv{layout}{suffix}-v0",
            entry_point=f"{__name__}:FaramaCustomEnv",
            kwargs={"layout": layout, "size": size, "goal_pos": (corner, corner), **options},
            reward_threshold=0.95,
        )

for name, layout in (("TMaze", 10), ("SquareArena", 11)):
    for suffix, show_goal in (("", True), ("-NoGoalVis", False)):
        register(
            id=f"MiniGrid-{name}{suffix}-v0",
            entry_point=f"{__name__}:FaramaCustomEnv",
            kwargs={"layout": layout, "goal_pos": (1, 1), "show_goal": show_goal},
            reward_threshold=0.95,
        )

register(
    id="MiniGrid-3x3-v0",
    entry_point=f"{__name__}:FaramaCustomEnv",
    kwargs={"layout": 8, "size": 5, "goal_pos": (1, 1)},
    reward_threshold=0.95,
)

register(
    id="MiniGrid-FourRooms-v1",
    entry_point="minigrid.envs:FourRoomsEnv",
    kwargs={"agent_pos": (1, 1), "goal_pos": (17, 17)},
    reward_threshold=0.95,
)

register(
    id="MiniGrid-LavaGapS12-v0",
    entry_point="minigrid.envs:LavaGapEnv",
    kwargs={"size": 12},
    reward_threshold=0.95,
)
