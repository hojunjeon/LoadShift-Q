"""Translucent glass walls for the delivery tray in Newton's GL viewer.

Newton's GL pass ignores USD opacity and skips guide prims, so the four clear tray panels (colliders in the USD) never show; only
the cyan rims do. attach_glass wraps one renderer's opaque pass with a single alpha-blended draw of four quads on the tray walls of
the world on screen. The window and ViewerGL.get_frame (the MP4 capture) read the same render(), so recordings carry the glass.
Limits: the viewer must not offset worlds (Isaac Lab's world_spacing default is zero), no refraction (that needs RTX), and the
quads are not sorted against any other translucent object (there is none).
"""
from __future__ import annotations

import contextlib
import ctypes
import logging

import numpy as np

log = logging.getLogger(__name__)

# Wall planes and height in the robot root frame: the same numbers as the walls in scripts/build_asset.py (a test compares them).
HALF_X, HALF_Y, Z_LOW, Z_HIGH = .24, .17, .25, .45
ALPHA = .20  # opacity of a face-on panel; the grazing-angle reflection, sun glint and rims add to it (.15-.25 reads as clear glass)

_VERTEX = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec4 aEdge;   // metres from this point to the panel's left, right, bottom and top edge
uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
out vec3 worldPos;
out vec3 worldNormal;
out vec4 panelEdge;
void main()
{
    vec4 p = model * vec4(aPos, 1.0);
    worldPos = p.xyz;
    worldNormal = mat3(model) * aNormal;
    panelEdge = aEdge;
    gl_Position = projection * view * p;
}
"""

# Display-space colours: the viewer's frame buffer is already tone mapped and gamma encoded.
_FRAGMENT = """
#version 330 core
in vec3 worldPos;
in vec3 worldNormal;
in vec4 panelEdge;
uniform vec3 view_pos;
uniform vec3 sun_dir;
uniform float alpha;
out vec4 FragColor;
void main()
{
    vec3 v = normalize(view_pos - worldPos);
    vec3 n = normalize(worldNormal);
    if (dot(n, v) < 0.0) n = -n;
    float fresnel = pow(clamp(1.0 - dot(n, v), 0.0, 1.0), 4.0);
    float glint = pow(max(dot(n, normalize(sun_dir + v)), 0.0), 40.0);
    float d = min(min(panelEdge.x, panelEdge.y), min(panelEdge.z, panelEdge.w));
    float w = max(0.006, 1.5 * fwidth(d));
    float rim = 1.0 - smoothstep(0.0, w, d);
    float lip = 1.0 - smoothstep(0.0, w, panelEdge.w);
    float lit = clamp(fresnel + glint + 0.6 * rim + 0.4 * lip, 0.0, 1.0);
    vec3 color = mix(vec3(0.62, 0.86, 0.93), vec3(0.96, 1.0, 1.0), lit);
    FragColor = vec4(color, clamp(alpha + 0.10 * fresnel + 0.30 * glint + 0.30 * rim + 0.20 * lip, 0.0, 0.65));
}
"""


def _panels():
    """24 vertices (4 walls x 2 triangles) as float32 rows: position xyz, normal xyz, metres to left/right/bottom/top edge."""
    height, rows = Z_HIGH - Z_LOW, []
    for x, y, dx, dy, length in ((HALF_X, -HALF_Y, 0, 1, 2*HALF_Y), (-HALF_X, HALF_Y, 0, -1, 2*HALF_Y),
                                 (HALF_X, HALF_Y, -1, 0, 2*HALF_X), (-HALF_X, -HALF_Y, 1, 0, 2*HALF_X)):
        for s, t in ((0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)):
            s, t = s*length, t*height
            rows.append((x + dx*s, y + dy*s, Z_LOW + t, dy, -dx, 0, s, length - s, t, height - t))
    return np.array(rows, np.float32)


def _root_to_world(position, quat):
    """4x4 transform of the robot root: position [m] and quaternion (x, y, z, w), the Isaac Lab order."""
    x, y, z, w = np.asarray(quat, float)/np.linalg.norm(quat)
    m = np.eye(4)
    m[:3, :3] = ((1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)),
                 (2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)),
                 (2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)))
    m[:3, 3] = position
    return m


@contextlib.contextmanager
def _glass_state(gl):
    """Depth-tested, depth-write off, two-sided, alpha-blended; everything touched is put back afterwards."""
    caps = (gl.GL_BLEND, gl.GL_CULL_FACE, gl.GL_DEPTH_TEST)
    was = [gl.glIsEnabled(cap) for cap in caps]
    program, mask, func = gl.GLint(), gl.GLboolean(), [gl.GLint() for _ in range(4)]
    gl.glGetIntegerv(gl.GL_CURRENT_PROGRAM, program)
    gl.glGetBooleanv(gl.GL_DEPTH_WRITEMASK, mask)
    for query, value in zip((gl.GL_BLEND_SRC_RGB, gl.GL_BLEND_DST_RGB, gl.GL_BLEND_SRC_ALPHA, gl.GL_BLEND_DST_ALPHA), func):
        gl.glGetIntegerv(query, value)
    try:
        gl.glEnable(gl.GL_DEPTH_TEST)  # the cargo and the robot still hide what is behind them
        gl.glDepthMask(gl.GL_FALSE)  # and the glass hides nothing
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        yield
    finally:
        gl.glBindVertexArray(0)
        gl.glUseProgram(program.value)
        gl.glDepthMask(mask.value)
        gl.glBlendFuncSeparate(*(value.value for value in func))
        for cap, on in zip(caps, was):
            (gl.glEnable if on else gl.glDisable)(cap)


class _Glass:
    """One renderer's glass: the env whose selected world it follows, and the GL objects once the first frame built them."""

    def __init__(self, renderer):
        self.renderer, self.env, self.failed, self.vao = renderer, None, False, None

    def pose(self):
        """Root position [m] and quaternion (x, y, z, w) of the world on screen, the env's gui_env_index."""
        data, index = self.env.scene["robot"].data, getattr(self.env, "gui_env_index", 0)
        return data.root_link_pos_w.torch[index].tolist(), data.root_link_quat_w.torch[index].tolist()

    def _build(self, gl):
        from pyglet.graphics.shader import Shader, ShaderProgram  # the same shader front end Newton uses
        program = ShaderProgram(Shader(_VERTEX, "vertex"), Shader(_FRAGMENT, "fragment"))
        vertices, vao, vbo = _panels(), gl.GLuint(), gl.GLuint()
        gl.glGenVertexArrays(1, vao)
        gl.glBindVertexArray(vao)
        gl.glGenBuffers(1, vbo)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, vertices.nbytes, vertices.ctypes.data, gl.GL_STATIC_DRAW)
        for index, (size, first) in enumerate(((3, 0), (3, 3), (4, 6))):
            gl.glVertexAttribPointer(index, size, gl.GL_FLOAT, gl.GL_FALSE, 40, ctypes.c_void_p(4*first))
            gl.glEnableVertexAttribArray(index)
        gl.glBindVertexArray(0)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        self.loc = {name: gl.glGetUniformLocation(program.id, ctypes.c_char_p(name.encode()))
                    for name in ("model", "view", "projection", "view_pos", "sun_dir", "alpha")}
        self.program, self.vertices, self.vao = program, vertices, vao  # last: a failed build leaves vao None

    def draw(self):
        """Runs inside ViewerGL's render() right after the opaque scene; a failure disables the glass, never the frame."""
        if self.failed or self.env is None:
            return
        renderer, gl = self.renderer, self.renderer.gl
        try:
            position, quat = self.pose()
            with _glass_state(gl):
                if self.vao is None:
                    self._build(gl)
                gl.glUseProgram(self.program.id)
                for name, matrix in (("model", _root_to_world(position, quat).T), ("view", renderer._view_matrix),
                                     ("projection", renderer._projection_matrix)):  # raw memory is column-major, as Newton passes them
                    pointer = np.ascontiguousarray(matrix, np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                    gl.glUniformMatrix4fv(self.loc[name], 1, gl.GL_FALSE, pointer)
                gl.glUniform3f(self.loc["view_pos"], *renderer.camera.pos)
                gl.glUniform3f(self.loc["sun_dir"], *renderer._sun_direction)
                gl.glUniform1f(self.loc["alpha"], ALPHA)
                gl.glBindVertexArray(self.vao)
                gl.glDrawArrays(gl.GL_TRIANGLES, 0, len(self.vertices))
            if error := gl.glGetError():  # render() asserts a clean GL error flag at its end
                raise RuntimeError(f"GL error {error:#x}")
        except Exception:
            self.failed = True
            log.exception("Tray glass disabled until the next attach_glass")


def attach_glass(viewer, env):
    """Draw the tray's glass panels of env's selected world (env.gui_env_index) in `viewer`; call after every model bind.

    Idempotent: the first call wraps the renderer's opaque pass, later calls only point the glass at the current env (and
    re-arm it after a failure). Returns the glass, or None when the viewer has no GL renderer.
    """
    renderer = getattr(viewer, "renderer", None)
    if renderer is None:
        return None
    glass = getattr(renderer, "_loadshift_glass", None)
    if glass is None:
        glass = renderer._loadshift_glass = _Glass(renderer)
        opaque = renderer._render_scene

        def render_scene(objects):
            opaque(objects)
            glass.draw()
        renderer._render_scene = render_scene
    glass.env, glass.failed = env, False
    return glass
