import numpy as np
from gymnasium.envs.registration import register
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Floor, Goal, Lava, Wall
from minigrid.minigrid_env import MiniGridEnv

from ._farama_goal import HiddenGoal
from .twoLwalls import _TwoLWallsObstacles


SINGLE_WALL_LAVA = (
    (8, 6), (8, 7), (8, 8), (3, 10), (4, 10), (5, 10), (4, 9),
    (7, 1), (8, 1), (9, 1), (8, 2),
)
TWO_WALL_LAVA = ((2, 4), (2, 5), (3, 5), (3, 9), (4, 9), (9, 2), (9, 8), (9, 9))


class FaramaLWallsEnv(_TwoLWallsObstacles, MiniGridEnv):
    def __init__(
        self, *, walls, goals, size=12, show_goal=True, max_steps=None,
        obstacles_coverage=0.0, obstacles_seed=194, **kwargs,
    ):
        self.walls = walls
        self.size = size
        self.size_without_walls = size - 2
        self.show_goal = show_goal
        mid = size // 2
        left = [(x, mid + 1) for x in range(1, mid - 1)]
        left.extend((mid - 1, y) for y in range(3, mid + 2))
        right = [(x, mid - 1) for x in range(mid + 1, size)]
        right.extend((mid + 1, y) for y in range(mid, size - 3))
        self.obstacles = {"left": left, "right": right, "both": left + right}[walls]
        self.goal_pos = [{"x": 1 if side == "left" else size - 2, "y": mid} for side in goals]
        self.obstacles_coverage = obstacles_coverage
        self.obstacles_init = []
        self.obstacles_colors = []
        self.obstacles_coverage_colors = ["blue", "red", "yellow"]
        self.rng = np.random.RandomState(obstacles_seed)
        self._init_obstacles()

        if max_steps is None:
            max_steps = 10000 if size == 12 else 4 * (size - 4) ** 2
        super().__init__(
            mission_space=MissionSpace(mission_func=lambda: "get to the green goal square"),
            grid_size=size,
            max_steps=max_steps,
            **kwargs,
        )

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        if self.walls == "left":
            self._put_lava(SINGLE_WALL_LAVA)
        for x, y in self.obstacles:
            self.put_obj(Wall(), x, y)
        if self.walls == "right":
            self._put_lava(SINGLE_WALL_LAVA)
        elif self.walls == "both":
            if self.size <= 12:
                self._put_lava(TWO_WALL_LAVA)
            else:
                for (x, y), color in zip(self.obstacles_init, self.obstacles_colors):
                    self.put_obj(Floor(color), x, y)

        for goal in self.goal_pos:
            self.put_obj(Goal() if self.show_goal else HiddenGoal(), goal["x"], goal["y"])

        # Preserve the legacy exclusion of the top-left cell during random starts.
        self.agent_pos, self.agent_dir = (1, 1), 0
        self.place_agent()

    def _put_lava(self, positions):
        for x, y in positions:
            self.put_obj(Lava(), x, y)

    def _reward(self):
        return 1.0


for name, walls, goals, show_goal in (
    ("LWallOnLeft", "left", ("left",), True),
    ("LWallOnLeft-NoGoalVis", "left", ("left",), False),
    ("InvertedLWallOnRight", "right", ("right",), True),
    ("InvertedLWallOnRight-GoalLeft", "right", ("left",), True),
    ("InvertedLWallOnRight-NoGoalVis-GoalLeft", "right", ("left",), False),
):
    register(
        id=f"MiniGrid-Gridworld-{name}-v0",
        entry_point=f"{__name__}:FaramaLWallsEnv",
        kwargs={"walls": walls, "goals": goals, "show_goal": show_goal},
        reward_threshold=0.95,
    )

for name, goals in (
    ("GoalLeft", ("left",)),
    ("GoalRight", ("right",)),
    ("GoalLeftAndRight", ("left", "right")),
):
    for prefix, suffix, options in (
        ("", "", {}),
        ("NoGoalVis-", "", {"show_goal": False}),
        ("", "-20x20", {"size": 22, "obstacles_coverage": 0.3}),
    ):
        register(
            id=f"MiniGrid-GridworldTwoLWalls-{prefix}{name}{suffix}-v0",
            entry_point=f"{__name__}:FaramaLWallsEnv",
            kwargs={"walls": "both", "goals": goals, **options},
            reward_threshold=0.95,
        )
