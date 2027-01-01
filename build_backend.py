"""Setuptools backend with normalized ownership for distributable source archives."""

import gzip
import tarfile
import tempfile
from pathlib import Path

from setuptools import build_meta

build_wheel = build_meta.build_wheel
build_editable = build_meta.build_editable
get_requires_for_build_wheel = build_meta.get_requires_for_build_wheel
get_requires_for_build_editable = build_meta.get_requires_for_build_editable
get_requires_for_build_sdist = build_meta.get_requires_for_build_sdist
prepare_metadata_for_build_wheel = build_meta.prepare_metadata_for_build_wheel
prepare_metadata_for_build_editable = build_meta.prepare_metadata_for_build_editable


def build_sdist(sdist_directory, config_settings=None):
    """Strip local owner, group, timestamps and extended attributes."""
    with tempfile.TemporaryDirectory() as work:
        name = build_meta.build_sdist(work, config_settings)
        with (
            tarfile.open(Path(work) / name, "r:gz") as source,
            (Path(sdist_directory) / name).open("wb") as target,
            gzip.GzipFile(
                filename="", fileobj=target, mode="wb", mtime=0
            ) as compressed,
            tarfile.open(mode="w", fileobj=compressed) as archive,
        ):
            for member in source:
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unexpected source archive entry {member.name}")
                member.uid = member.gid = member.mtime = 0
                member.uname = member.gname = ""
                member.pax_headers = {}
                member.mode = 0o755 if member.isdir() else 0o644
                archive.addfile(
                    member, source.extractfile(member) if member.isfile() else None
                )
    return name
