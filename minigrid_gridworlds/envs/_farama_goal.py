from minigrid.core.constants import OBJECT_TO_IDX
from minigrid.core.world_object import Box, Goal


class HiddenGoal(Goal):
    def encode(self):
        # Preserve the legacy observation's black color index.
        return OBJECT_TO_IDX["goal"], 6, 0

    def render(self, img):
        # Leave the tile background visible.
        pass


class HiddenBox(Box):
    def __init__(self):
        super().__init__("yellow")

    def encode(self):
        return OBJECT_TO_IDX["box"], 6, 0

    def render(self, img):
        pass
