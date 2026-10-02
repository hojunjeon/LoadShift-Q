"""Closing an env must forget Newton's class-level view caches, or every closed Model stays on the GPU."""
import functools
import runpy
import sys
import types
from pathlib import Path

WORKFLOW = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/delivery_workflow.py"))


def test_release_view_caches_forgets_every_memoized_view(monkeypatch):
    class View:
        @functools.lru_cache(maxsize=None)
        def _get_attribute_array(self, name, source, _slice=None):return (name, source)

        @functools.cache
        def _get_actuator_dof_mapping(self, actuator):return actuator

    model = object()
    view = View();view._get_attribute_array("joint_q", model);view._get_actuator_dof_mapping("legs")
    assert View._get_attribute_array.cache_info().currsize == 1 and View._get_actuator_dof_mapping.cache_info().currsize == 1
    selection = types.ModuleType("newton._src.utils.selection");selection.ArticulationView = View
    monkeypatch.setitem(sys.modules, "newton._src.utils.selection", selection)
    WORKFLOW["release_view_caches"]()
    assert View._get_attribute_array.cache_info().currsize == 0 and View._get_actuator_dof_mapping.cache_info().currsize == 0


def test_the_installed_newton_still_memoizes_the_views_we_clear():
    from newton._src.utils.selection import ArticulationView
    for name in ("_get_attribute_array", "_get_actuator_dof_mapping"):
        assert hasattr(getattr(ArticulationView, name), "cache_clear"), f"{name} is no longer cached; release_view_caches can be revisited"
