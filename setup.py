import sys

from setuptools import Extension, setup

is_msvc = sys.platform == "win32"

extra_compile_args = (
    ["/O2", "/DNDEBUG"]
    if is_msvc
    else ["-O3", "-DNDEBUG", "-std=c99", "-pthread", "-Wall", "-Wextra"]
)
extra_link_args = [] if is_msvc else ["-pthread"]
libraries = [] if is_msvc else ["m"]

ext = Extension(
    "bpath_py._bpath_py",
    sources=[
        "src/bpath_py/_bpath_py.c",
        "deps/bpath/src/bpath.c",
        "deps/bpath/src/bpath_astar.c",
        "deps/bpath/src/bpath_routing.c",
        "deps/bpath/src/bpath_compact.c",
        "deps/bpath/src/bpath_dial.c",
        "deps/bpath/src/common.c",
        "deps/bpath/src/workspace.c",
    ],
    include_dirs=["deps/bpath/include"],
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
    libraries=libraries,
)

setup(ext_modules=[ext])
