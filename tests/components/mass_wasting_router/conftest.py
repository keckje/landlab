"""Fixtures for the LandslideMapper tests. Grid builders are in landslide_mapper_test_grids.py."""

import itertools

import pytest

from .landslide_mapper_test_grids import ASPECTS
from .landslide_mapper_test_grids import TERRAINS
from .landslide_mapper_test_grids import load_kunamaskt
from .landslide_mapper_test_grids import make_terrain_grid


@pytest.fixture(
    params=list(itertools.product(TERRAINS, ASPECTS)),
    ids=lambda p: f"{p[0]}-{p[1]}",
)
def terrain_grid(request):
    """Each of the 24 test grids in turn: (terrain, aspect, grid)."""
    terrain, aspect = request.param
    return terrain, aspect, make_terrain_grid(terrain, aspect)


@pytest.fixture
def make_grid():
    """Build a specific test grid, e.g. make_grid("convergent", "NE")."""
    return make_terrain_grid


@pytest.fixture(scope="module")
def kunamaskt_data():
    """Saved Kunamaskt Creek mapper inputs and expected outputs."""
    return load_kunamaskt()
