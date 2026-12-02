import numpy as np
from gymnasium.envs.registration import register
from minigrid.core.constants import OBJECT_TO_IDX
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Box, Floor, Goal, Lava, Wall
from minigrid.minigrid_env import MiniGridEnv

from ._farama_goal import HiddenGoal
from .vertwalltop4 import _VertWallTopObstacles


LEFT_LAVA = ((2, 4), (2, 5), (3, 5), (3, 8), (4, 8))
BOX_COLORS = {1: ("yellow", "green"), 2: ("yellow", "green"), 3: ("yellow", "yellow")}


class HiddenBox(Box):
    def __init__(self):
        super().__init__("yellow")

    def encode(self):
        return OBJECT_TO_IDX["box"], 6, 0

    def render(self, img):
        pass


class FaramaVertWallTopEnv(_VertWallTopObstacles, MiniGridEnv):
    def __init__(
        self, *, layout, size=12, show_goal=True, random_goal=False,
        agent_start_pos=None, agent_start_dir=0, obstacles_coverage=0.0,
        obstacles_seed=194, max_steps=None, **kwargs,
    ):
        self.layout = layout
        self.size = size
        self.size_without_walls = size - 2
        self.show_goal = show_goal
        self.random_goal = random_goal
        self.agent_start_pos = agent_start_pos
        self.agent_start_dir = agent_start_dir
        self.goal_pos = {"x": 1, "y": 1}
        self.box_positions = ((1, 1), (size - 2, size - 2))
        self.obstacles = [(size // 2, y) for y in range(1, size - 2)]
        self.obstacles_coverage = obstacles_coverage
        self.obstacles_init = []
        self.obstacles_colors = []
        self.obstacles_coverage_colors = ["blue", "red", "yellow"]
        self.bottleneck_state = (size // 2, size - 2)
        self.rng = np.random.RandomState(obstacles_seed)
        self._init_obstacles()

        mission = "get to the green box" if layout in (2, 4, 7) else "get to the yellow box"
        super().__init__(
            mission_space=MissionSpace(mission_func=lambda: mission),
            grid_size=size,
            max_steps=4 * (size - 4) ** 2 if max_steps is None else max_steps,
            **kwargs,
        )
        if layout in BOX_COLORS:
            self.reward_range = (-1, 1)

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)
        for x, y in self.obstacles:
            self.put_obj(Wall(), x, y)

        # Legacy random starts exclude the top-left cell even before a goal is placed.
        self.agent_pos, self.agent_dir = (1, 1), 0
        if self.layout in BOX_COLORS:
            for pos, color in zip(self.box_positions, BOX_COLORS[self.layout]):
                self.put_obj(Box(color) if self.show_goal else HiddenBox(), *pos)
        elif self.layout != 7 and not self.random_goal:
            self._put_goal(1, 1)

        self._place_terrain()
        if self.agent_start_pos is None:
            self.place_agent()
        else:
            self.agent_pos, self.agent_dir = self.agent_start_pos, self.agent_start_dir

        if self.random_goal:
            self._place_random_goal()
        elif self.layout == 7:
            self._put_goal(1, 1)
            self._put_goal(self.size - 2, 1)

    def _put_goal(self, x, y):
        self.put_obj(Goal() if self.show_goal else HiddenGoal(), x, y)

    def _place_terrain(self):
        if self.layout == 4 and self.obstacles_coverage:
            for pos, color in zip(self.obstacles_init, self.obstacles_colors):
                self.put_obj(Floor(color), *pos)
        elif self.layout in (4, 7):
            size = self.size
            right_lava = ((size - 3, 2), (size - 4, size - 6),
                          (size - 4, size - 5), (size - 4, size - 4))
            for x, y in LEFT_LAVA + right_lava:
                self.put_obj(Lava(), x, y)
        elif self.layout == 5:
            self.put_obj(Lava(), 4, 2)
            self.put_obj(Lava(), 1, 3)
        elif self.layout == 6:
            for x in range(2, self.size - 1, 2):
                for y in range(2, self.size - 2, 2):
                    if self.grid.get(x, y) is None:
                        self.put_obj(Lava(), x, y)

    def _place_random_goal(self):
        if self.layout == 7:
            # Keep the legacy candidate rule while using Gymnasium's episode RNG.
            end = self.size - 1
            x, y = self._rand_int(1, end), self._rand_int(1, end)
            while (x, y) in self.obstacles:
                x, y = self._rand_int(1, end), self._rand_int(1, end)
        else:
            positions = [
                (x, y)
                for x in range(1, self.width - 1)
                for y in range(1, self.height - 1)
                if self.grid.get(x, y) is None and (x, y) != tuple(self.agent_pos)
            ]
            if not positions:
                raise ValueError("No empty cell available for a random goal")
            x, y = positions[self._rand_int(0, len(positions))]
        self.goal_pos = {"x": x, "y": y}
        self._put_goal(x, y)

    def _reward(self):
        return 1.0

    def step(self, action):
        if self.layout not in BOX_COLORS or action != self.actions.forward:
            return super().step(action)

        position = tuple(self.front_pos)
        box = self.grid.get(*position)
        obs, reward, terminated, truncated, info = super().step(action)
        if box is not None and box.type == "box":
            if self.layout == 2:
                if box.color in BOX_COLORS[2]:
                    return obs, 1.0 if box.color == "green" else -1.0, True, truncated, info
            elif position in self.box_positions:
                return obs, 1.0 if position == self.box_positions[0] else -1.0, True, truncated, info
        return obs, reward, terminated, truncated, info


fixed_start = {"agent_start_pos": (7, 5), "agent_start_dir": 1}
for layout, variants in (
    (1, (("", {}), ("-NoGoalVis", {"show_goal": False}))),
    (2, (("", {}),)),
    (3, (("", {}), ("-NoGoalVis", {"show_goal": False}))),
    (4, (
        ("", {}),
        ("-NoGoalVis", {"show_goal": False}),
        ("-SameStartPos", fixed_start),
        ("-NoGoalVis-SameStartPos", {**fixed_start, "show_goal": False}),
        ("-RandomGoal", {"random_goal": True}),
        ("-RandomGoal-NoGoalVis", {"random_goal": True, "show_goal": False}),
        ("-20x20", {"size": 22, "obstacles_coverage": 0.2}),
    )),
    (5, (("", {"size": 7}), ("-NoGoalVis", {"size": 7, "show_goal": False}))),
    (6, (
        ("", {}),
        ("-NoGoalVis", {"show_goal": False}),
        ("View5", {"agent_view_size": 5}),
        ("View5-NoGoalVis", {"agent_view_size": 5, "show_goal": False}),
    )),
    (7, (
        ("", {}),
        ("-NoGoalVis", {"show_goal": False}),
        ("-SameStartPos", fixed_start),
        ("-NoGoalVis-SameStartPos", {**fixed_start, "show_goal": False}),
        ("-RandomGoal", {"random_goal": True}),
        ("-RandomGoal-NoGoalVis", {"random_goal": True, "show_goal": False}),
    )),
):
    for suffix, options in variants:
        register(
            id=f"MiniGrid-Gridworld-VertWallTop{layout}{suffix}-v0",
            entry_point=f"{__name__}:FaramaVertWallTopEnv",
            kwargs={"layout": layout, **options},
            reward_threshold=0.95,
        )
