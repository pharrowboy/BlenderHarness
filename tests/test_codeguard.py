import pytest

from harness.codeguard import check_code

GOOD = """
import math
import bpy, bmesh
from mathutils import Vector
import numpy as np
seat = hh.box('seat', size=(0.4, 0.4, 0.05), at=(0, 0, 0.45))
for i in range(4):
    hh.limb(f'leg_{i}', (0, 0, 0), (0, 0, 0.45), radius=0.02)
me = bpy.data.meshes.new('m')
print(hh.bounds('seat').size, math.pi, Vector((0, 0, 1)), np.zeros(3))
"""


def messages(code: str) -> str:
    return " | ".join(str(v) for v in check_code(code))


def test_ordinary_modeling_code_passes():
    assert check_code(GOOD) == []


def test_unused_os_import_is_tolerated_but_using_it_is_not():
    assert check_code("import os\nhh.box('a', size=(1, 1, 1))") == []
    assert check_code("import os\nos.remove('x')")


@pytest.mark.parametrize("code", [
    "import subprocess\nsubprocess.run(['calc'])",
    "import socket",
    "open('C:/x.txt', 'w').write('hi')",
    "eval('1+1')",
    "exec('x = 1')",
    "__import__('os').system('dir')",
    "bpy.ops.wm.save_mainfile(filepath='x.blend')",
    "bpy.ops.wm.quit_blender()",
    "bpy.ops.export_scene.gltf(filepath='x.glb')",
    "bpy.ops.render.render(write_still=True)",
    "bpy.app.handlers.frame_change_pre.append(print)",
    "bpy.data.libraries.load('x.blend')",
    "bpy.utils.execfile('x.py')",
    "np.save('x.npy', np.zeros(3))",
    "x = ().__class__.__bases__[0].__subclasses__()",
    "getattr(bpy.ops, 'wm').quit_blender()",
    "getattr(hh, '_state')",
    "hh._remove_object(hh.obj('a'))",
    "import importlib\nimportlib.import_module('os')",
    "import ctypes",
    "bpy.context.preferences.filepaths.temporary_directory",
])
def test_dangerous_code_is_rejected(code):
    assert check_code(code), code


def test_syntax_errors_are_left_to_blender():
    # Blender reports them with the line and a caret, which is more useful to the model than a guard message.
    assert check_code("hh.box('a', size=(1, 1, 1)\nprint(1)") == []


def test_violation_message_names_the_line():
    v = check_code("x = 1\nimport socket\n")
    assert v[0].line == 2 and "socket" in v[0].message
