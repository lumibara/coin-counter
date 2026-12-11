"""
Data structures shared by the pipeline stages.
"""

from typing import NamedTuple


class Ellipse(NamedTuple):
    """
    Ellipse in image pixels.
    """

    xc: float  # centre, x
    yc: float  # centre, y
    a: float  # semi-major axis
    b: float  # semi-minor theta
    theta: float  # angle, radians
