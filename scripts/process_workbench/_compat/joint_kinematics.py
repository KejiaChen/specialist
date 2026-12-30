import sys

from .training import joint_kinematics as implementation

sys.modules[__name__] = implementation
