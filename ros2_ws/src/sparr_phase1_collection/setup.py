# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the NVIDIA License.
# See the LICENSE file in the repository root for the full license text.

from glob import glob
import os

from setuptools import find_packages, setup


PACKAGE_NAME = "sparr_phase1_collection"


setup(
    name=PACKAGE_NAME,
    version="0.1.0",
    packages=find_packages(exclude=("test", "test.*")),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            [os.path.join("resource", PACKAGE_NAME)],
        ),
        (os.path.join("share", PACKAGE_NAME), ["package.xml"]),
        (os.path.join("share", PACKAGE_NAME, "docs"), glob("docs/*.md")),
        (os.path.join("share", PACKAGE_NAME, "schema"), glob("schema/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="SPARR Maintainers",
    maintainer_email="sparr-maintainers@example.com",
    description="SPARR Phase 1 data collection for Flexiv.",
    license="NVIDIA License",
    entry_points={
        "console_scripts": [
            "sparr_phase1_collector = sparr_phase1_collection.main:collector_main",
            "sparr_phase1_preflight = sparr_phase1_collection.preflight:main",
            "sparr_phase1_validate = sparr_phase1_collection.validation:main",
            "sparr_phase1_recover = sparr_phase1_collection.recover:main",
            "sparr_phase1_summary = sparr_phase1_collection.summary:main",
            "sparr_phase1_replay = sparr_phase1_collection.replay:main",
            "sparr_demo_replay = sparr_phase1_collection.demo_replay_node:replay_main",
            "sparr_free_motion = sparr_phase1_collection.free_motion_node:main",
            "sparr_phase1_camera = sparr_phase1_collection.camera_node:main",
            "sparr_latency_report = sparr_phase1_collection.latency_report:main",
            "sparr_experiment_metrics = sparr_phase1_collection.experiment_metrics:main",
        ],
    },
)
