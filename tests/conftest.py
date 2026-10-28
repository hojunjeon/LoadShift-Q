"""Test-session defaults (2026-10-28).

The production defaults moved to terrain v13 and the planned-stepping 1136 layout. The existing suite pins the configuration it was written
for (terrain v11, the 1114 onboard layout) before any project module reads the environment; the planned-stepping pieces have their own tests
(test_route_field, test_planned_stepping, test_apron_v13) and the GPU smoke runs. A caller's explicit setting wins."""
import os

os.environ.setdefault('LOADSHIFT_TERRAIN_VARIANT', 'v11')
os.environ.setdefault('LOADSHIFT_PLANNED', '0')
