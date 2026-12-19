"""Unit tests for crossrepo license filter and language parsers."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crossrepo.licenses import LicensePolicy, classify_file_license
from crossrepo.parsers import (
    is_go_stdlib,
    parse_cargo_toml,
    parse_go_file,
    parse_go_mod,
    parse_jsts_file,
    parse_package_json,
    parse_pyproject_toml,
    parse_python_file,
    parse_rust_file,
    resolve_python_relative_module,
)


def test_license_policy() -> None:
    assert classify_file_license({"license_type": "permissive", "detected_licenses": ["MIT"]}) == (True, "MIT")
    assert classify_file_license({"license_type": "permissive", "detected_licenses": ["Apache-2.0", "MIT"]}) == (
        True,
        "Apache-2.0+MIT",
    )
    assert classify_file_license({"license_type": "no_license", "detected_licenses": []})[0] is False
    assert classify_file_license(
        {"license_type": "no_license", "detected_licenses": []},
        policy=LicensePolicy.STACK_V3_PRETRAINING,
    ) == (True, "no_license")
    assert (
        classify_file_license(
            {"license_type": "permissive", "detected_licenses": ["GPL-3.0"]},
            policy=LicensePolicy.STACK_V3_PRETRAINING,
        )[0]
        is False
    )
    assert classify_file_license({"license_type": "permissive", "detected_licenses": ["GPL-3.0"]})[0] is False
    assert classify_file_license({"license_type": "permissive", "detected_licenses": ["CC-BY-NC-4.0"]})[0] is False
    assert classify_file_license({"license_type": "permissive", "detected_licenses": []})[0] is False


def test_go_parsers() -> None:
    mod = parse_go_mod(
        """
module github.com/acme/service

go 1.22

require (
    github.com/gin-gonic/gin v1.9.1
    go.uber.org/zap v1.26.0 // indirect
)
"""
    )
    assert mod is not None
    assert mod.module_path == "github.com/acme/service"
    assert mod.requires == ("github.com/gin-gonic/gin", "go.uber.org/zap")

    f = parse_go_file(
        """
package main

import (
    "fmt"
    "github.com/acme/service/internal/auth"
    z "go.uber.org/zap"
)

func HandleRequest() {
    fmt.Println(auth.CheckToken())
    z.NewProduction()
}
""",
        extract_symbols=True,
    )
    assert f.package_name == "main"
    assert ("", "fmt") in f.imports
    assert ("z", "go.uber.org/zap") in f.imports
    assert is_go_stdlib("fmt") is True
    assert is_go_stdlib("net/http") is True
    assert is_go_stdlib("go.uber.org/zap") is False
    assert "HandleRequest" in f.exported_symbols
    assert ("z", "NewProduction") in f.referenced_qualified
    assert ("auth", "CheckToken") in f.referenced_qualified


def test_python_parsers() -> None:
    manifest = parse_pyproject_toml(
        """
[project]
name = "My_Cool_Pkg"
dependencies = ["requests>=2.31", "PyYAML"]
"""
    )
    assert manifest.dist_name == "my-cool-pkg"
    assert manifest.dependencies == ("requests", "pyyaml")

    pf = parse_python_file(
        """
import os
import requests
from .utils import helper
from ..core.engine import Runner

class App:
    pass

def main():
    return Runner()
""",
        extract_symbols=True,
    )
    assert pf.parse_ok is True
    assert ("App" in pf.defined_symbols) and ("main" in pf.defined_symbols)
    assert resolve_python_relative_module("src/mypkg/sub/app.py", 1, "utils") == "mypkg.sub.utils"
    assert resolve_python_relative_module("src/mypkg/sub/app.py", 2, "core.engine") == "mypkg.core.engine"


def test_rust_parsers() -> None:
    cargo = parse_cargo_toml(
        """
[package]
name = "my-crate"

[dependencies]
serde = "1.0"
tokio = { version = "1", features = ["full"] }
"""
    )
    assert cargo.crate_name == "my_crate"
    assert cargo.dependencies == ("serde", "tokio")

    rf = parse_rust_file(
        """
mod config;
use std::collections::HashMap;
use crate::config::Settings;
use serde::Deserialize;
use tokio::runtime::Runtime;
"""
    )
    assert "mod:config" in rf.local_refs
    assert "crate" in rf.local_refs
    assert "std" in rf.stdlib_refs
    assert rf.external_crates == ("serde", "tokio")


def test_jsts_parsers() -> None:
    pj = parse_package_json('{"name": "@acme/web", "dependencies": {"react": "^18.0.0", "lodash": "^4.17.21"}}')
    assert pj.package_name == "@acme/web"
    assert pj.dependencies == ("react", "lodash")

    jf = parse_jsts_file(
        """
import fs from 'node:fs';
import path from 'path';
import React from 'react';
import { Button } from '@acme/ui/button';
import { helper } from './helper';
const lodash = require('lodash/fp');
"""
    )
    assert jf.relative_imports == ("./helper",)
    assert jf.package_imports == ("react", "@acme/ui", "lodash")
    assert set(jf.stdlib_imports) == {"node:fs", "path"}
