"""Register the project's Farama MiniGrid environments with Gymnasium."""

# These modules register their environments when imported.
from .envs import custom_farama, empty_farama, lwalls_farama
from .envs import vertwallbottom_farama, vertwalltop_farama, wallholecenter_farama
