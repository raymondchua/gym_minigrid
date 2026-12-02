import numpy as np
from gymnasium.envs.registration import register
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Box, Floor, Goal, Lava, Wall
from minigrid.minigrid_env import MiniGridEnv

from ._farama_goal import HiddenBox, HiddenGoal
from .vertwalltop4 import _VertWallTopObstacles


BOX_COLORS = {1: ("yellow", "green"), 2: ("yellow", "yellow")}
LAVA_POSITIONS = {
    3: ((2, 4), (2, 5), (3, 5), (3, 8), (4, 8), (9, 2), (8, 6), (8, 7), (8, 8)),
    4: ((4, 2), (1, 3)),
}


class FaramaVertWallBottomEnv(_VertWallTopObstacles, MiniGridEnv):
    def __init__(
        self,
        *,
        layout,
        size=12,
        show_goal=True,
        random_goal=False,
        agent_start_pos=None,
        agent_start_dir=0,
        obstacles_coverage=0.0,
        obstacles_seed=194,
        max_steps=None,
        **kwargs,
    ):
        self.layout = layout
        self.size = size
        self.show_goal = show_goal
        self.random_goal = random_goal
        self.agent_start_pos = agent_start_pos
        self.agent_start_dir = agent_start_dir
        last = size - 2
        self.size_without_walls = last
        self.goal_pos = {"x": last, "y": last}
        self.box_positions = ((1, 1), (last, last))
        self.obstacles = [(size // 2, y) for y in range(2, size - 1)]
        self.obstacles_coverage = obstacles_coverage
        self.obstacles_init = []
        self.obstacles_colors = []
        if obstacles_coverage:
            self.bottleneck_state = (size // 2, last)
            self.obstacles_coverage_colors = ["blue", "red", "yellow"]
            self.rng = np.random.RandomState(obstacles_seed)
            self._init_obstacles()

        mission = "get to the yellow box" if layout in (2, 5) else "get to the green box"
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

        # Match the legacy exclusion of the top-left cell for random starts.
        self.agent_pos, self.agent_dir = (1, 1), 0
        last = self.size - 2
        if self.layout in BOX_COLORS:
            for pos, color in zip(self.box_positions, BOX_COLORS[self.layout]):
                self.put_obj(Box(color) if self.show_goal else HiddenBox(), *pos)
        elif self.layout == 5:
            self._put_goal(last, last)

        self._place_terrain()
        if self.layout == 4:
            self._put_goal(last, last)

        if self.agent_start_pos is None:
            self.place_agent()
        else:
            self.agent_pos, self.agent_dir = self.agent_start_pos, self.agent_start_dir

        if self.layout == 3:
            if self.random_goal:
                # Preserve the legacy candidate rule with Gymnasium's episode RNG.
                x, y = self._rand_int(1, last + 1), self._rand_int(1, last + 1)
                while (x, y) in self.obstacles:
                    x, y = self._rand_int(1, last + 1), self._rand_int(1, last + 1)
                self._put_goal(x, y)
            else:
                self._put_goal(last, last)

    def _put_goal(self, x, y):
        self.goal_pos = {"x": x, "y": y}
        self.put_obj(Goal() if self.show_goal else HiddenGoal(), x, y)

    def _place_terrain(self):
        if self.layout == 4 and self.obstacles_coverage:
            for pos, color in zip(self.obstacles_init, self.obstacles_colors):
                self.put_obj(Floor(color), *pos)
        elif self.layout in LAVA_POSITIONS:
            for x, y in LAVA_POSITIONS[self.layout]:
                self.put_obj(Lava(), x, y)
        elif self.layout == 5:
            for x in range(2, self.size - 1, 2):
                for y in range(2, self.size - 2, 2):
                    if self.grid.get(x, y) is None:
                        self.put_obj(Lava(), x, y)

    def _reward(self):
        return 1.0

    def step(self, action):
        if self.layout not in BOX_COLORS or action != self.actions.forward:
            return super().step(action)

        position = tuple(self.front_pos)
        box = self.grid.get(*position)
        obs, reward, terminated, truncated, info = super().step(action)
        if box is not None and box.type == "box" and position in self.box_positions:
            reward = 1.0 if position == self.box_positions[self.layout - 1] else -1.0
            terminated = True
        return obs, reward, terminated, truncated, info


fixed_start = {"agent_start_pos": (5, 6), "agent_start_dir": 1}
visibility = (("", {}), ("-NoGoalVis", {"show_goal": False}))
for layout, variants in (
    (1, visibility),
    (2, visibility),
    (3, (
        *visibility,
        ("-SameStartPos", fixed_start),
        ("-NoGoalVis-SameStartPos", {**fixed_start, "show_goal": False}),
        ("-RandomGoal", {"random_goal": True}),
        ("-RandomGoal-NoGoalVis", {"random_goal": True, "show_goal": False}),
    )),
    (4, (
        ("", {"size": 7}),
        ("-NoGoalVis", {"size": 7, "show_goal": False}),
        ("-20x20", {"size": 22, "obstacles_coverage": 0.2}),
    )),
    (5, (
        *visibility,
        ("View5", {"agent_view_size": 5}),
        ("View5-NoGoalVis", {"agent_view_size": 5, "show_goal": False}),
    )),
):
    for suffix, options in variants:
        register(
            id=f"MiniGrid-Gridworld-VertWallBottom{layout}{suffix}-v0",
            entry_point=f"{__name__}:FaramaVertWallBottomEnv",
            kwargs={"layout": layout, **options},
            reward_threshold=0.95,
        )
