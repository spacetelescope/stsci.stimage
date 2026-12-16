#!/usr/bin/env python

import os
import sys
import sysconfig
from fnmatch import fnmatch

from numpy import get_include as numpy_includes
from setuptools import Extension, setup

BEFORE_PYTHON_315 = sys.version_info < (3, 15, 0, "final", 0)
WITH_LIMITED_API = sys.version_info >= (3, 11, 0, "final", 0) and not (
    BEFORE_PYTHON_315 and bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
)


def c_sources(parent):
    sources = []
    for root, _, files in os.walk(parent):
        for f in files:
            fn = os.path.join(root, f)
            if fnmatch(fn, "*.c"):
                sources.append(fn)
    return sources


def c_includes(parent, depth=1):
    includes = [parent]
    for root, dirs, _ in os.walk(parent):
        for d in dirs:
            dn = os.path.join(root, d)
            if len(dn.split(os.sep)) - 1 > depth:
                continue
            includes.append(dn)
    return includes


SOURCES = c_sources("src")
INCLUDES = c_includes("include") + c_includes("src") + [numpy_includes()]

cfg = {
    "libraries": [],
    "define_macros": [],
    "extra_compile_args": [],
}
if WITH_LIMITED_API:
    cfg["define_macros"].append(
        (
            "Py_LIMITED_API",
            0x030B0000  # PY_VERSION_HEX for 3.11
            if BEFORE_PYTHON_315
            else 0x030F0000,  # PY_VERSION_HEX for 3.15
        )
    )
    cfg["py_limited_api"] = True

if sys.platform == "win32":
    cfg["define_macros"].append(("__STDC__", 1))
    cfg["define_macros"].append(("_CRT_SECURE_NO_WARNINGS", None))
else:
    cfg["define_macros"].append(("NDEBUG", None))
    cfg["libraries"].append("m")
    cfg["extra_compile_args"] += [
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wpedantic",
        "-Wno-unused-parameter",
        "-Wincompatible-pointer-types",
    ]

    cfg["extra_compile_args"] += [
        "-Wconversion",
        "-Wsign-conversion",
        "-Wshadow",
        "-Wuninitialized",
        # "-Wconditional-uninitialized",
        # "-Wsometimes-uninitialized",
        "-Wnull-dereference",
        "-Warray-bounds",
        "-Wformat=2",
        "-Wcast-align",
        # "-Wcast-qual",
        "-Wwrite-strings",
        "-Wstrict-prototypes",
        "-Wmissing-prototypes",
        "-Wmissing-declarations",
        "-Wimplicit-fallthrough",
        # "-Wswitch-enum",
        "-Wundef",
        "-Wvla",
        # "-Wdocumentation",
    ]

# importing these extension modules is tested in `.github/workflows/build.yml`;
# when adding new modules here, make sure to add them to the `test_command` entry there
ext_modules = [
    Extension(
        "stsci.stimage._stimage",
        sources=SOURCES,
        include_dirs=INCLUDES,
        **cfg,
    ),
]

SETUPTOOLS_OPTIONS = {}
if WITH_LIMITED_API:
    SETUPTOOLS_OPTIONS["bdist_wheel"] = {
        "py_limited_api": "cp311" if BEFORE_PYTHON_315 else "cp315"
    }

setup(
    ext_modules=ext_modules,
    options=SETUPTOOLS_OPTIONS,
)
