# This file is part of the DiscoPoP software (http://www.discopop.tu-darmstadt.de)
#
# Copyright (c) 2020, Technische Universitaet Darmstadt, Germany
#
# This software may be modified and distributed under the terms of
# the 3-Clause BSD License.  See the LICENSE file in the package base
# directory for details.

import json
import queue
import threading
from pathlib import Path
from typing import Any, List

import pytest

from discopop_library.ProjectManager.ProjectManagerArguments import ProjectManagerArguments
from discopop_library.ProjectManager.services import ai_tasks
from discopop_library.ProjectManager.services.ai_tasks import AutomatedAISetupTask, run_ai_task
from discopop_library.ProjectManager.services.jobs import WorkContext, WorkEvent

SEQ_SETTINGS = {"CC": "clang", "CXX": "clang++", "CFLAGS": "-O2", "CXXFLAGS": "-O2"}


@pytest.fixture
def arguments(tmp_path: Path) -> ProjectManagerArguments:
    configs = tmp_path / ".discopop" / "project" / "configs"
    configs.mkdir(parents=True)
    (configs / "seq_settings.json").write_text(json.dumps(SEQ_SETTINGS))
    return ProjectManagerArguments(
        log_level="WARNING",
        write_log=False,
        project_root=str(tmp_path),
        full_execute=False,
        list=False,
        execute_configurations="",
        execute_inplace=False,
        skip_cleanup=True,
        generate_report=False,
        show_report=False,
        initialize_directory=False,
        apply_suggestions="1",
        reset=False,
        reset_execution_results=False,
        gui=False,
        label_prefix="x",
        timeout_execution=None,
        timeout_compilation=None,
        timeout_validation=None,
    )


def configs_dir(arguments: ProjectManagerArguments) -> Path:
    return Path(arguments.project_config_dir)


class FakeAssistant:
    """Stands in for the model: the turn does nothing, as the setup tools only write seq_settings.json."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def run_turn(self, message: str, work: WorkContext) -> None:
        pass


def run_setup(monkeypatch: pytest.MonkeyPatch, arguments: ProjectManagerArguments, cancel: bool = False) -> None:
    monkeypatch.setattr(ai_tasks, "Assistant", FakeAssistant)
    monkeypatch.setattr(AutomatedAISetupTask, "load_tools", lambda self: [])
    events: "queue.Queue[WorkEvent]" = queue.Queue()
    cancel_event = threading.Event()
    if cancel:
        cancel_event.set()
    run_ai_task(AutomatedAISetupTask(), arguments, lambda: None, WorkContext(events, cancel_event))  # type: ignore


def test_setup_derives_the_settings_of_all_modes(
    monkeypatch: pytest.MonkeyPatch, arguments: ProjectManagerArguments
) -> None:
    run_setup(monkeypatch, arguments)

    hd = json.loads((configs_dir(arguments) / "hd_settings.json").read_text())
    assert hd == {
        "CC": "discopop_hotspot_cc",
        "CXX": "discopop_hotspot_cxx",
        "CFLAGS": "-O2 -fopenmp",
        "CXXFLAGS": "-O2 -fopenmp",
    }
    derived: List[str] = ["dp_settings.json", "par_settings.json"]
    assert all((configs_dir(arguments) / name).exists() for name in derived)


def test_setup_keeps_edited_derived_settings(
    monkeypatch: pytest.MonkeyPatch, arguments: ProjectManagerArguments
) -> None:
    edited = {"CC": "my_cc", "CXX": "my_cxx", "CFLAGS": "", "CXXFLAGS": ""}
    (configs_dir(arguments) / "hd_settings.json").write_text(json.dumps(edited))

    run_setup(monkeypatch, arguments)

    assert json.loads((configs_dir(arguments) / "hd_settings.json").read_text()) == edited


def test_cancelled_setup_derives_nothing(monkeypatch: pytest.MonkeyPatch, arguments: ProjectManagerArguments) -> None:
    run_setup(monkeypatch, arguments, cancel=True)

    assert not (configs_dir(arguments) / "hd_settings.json").exists()


CMAKE_COMPILE_SH = (
    "#!/bin/bash\n"
    'cmake -S program -B program/build -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_CXX_FLAGS="$CXXFLAGS"\n'
    "cmake --build program/build\n"
)


def finish_setup(arguments: ProjectManagerArguments) -> None:
    events: "queue.Queue[WorkEvent]" = queue.Queue()
    AutomatedAISetupTask().finish(arguments, WorkContext(events, threading.Event()))


def test_finish_proposes_an_incremental_script_from_compile_sh(arguments: ProjectManagerArguments) -> None:
    (configs_dir(arguments) / "compile.sh").write_text(CMAKE_COMPILE_SH)

    finish_setup(arguments)

    incremental = (configs_dir(arguments) / "compile_incremental.sh").read_text()
    assert "cmake --build program/build" in incremental
    assert "cmake -S" not in incremental


def test_finish_keeps_an_existing_incremental_script(arguments: ProjectManagerArguments) -> None:
    (configs_dir(arguments) / "compile.sh").write_text(CMAKE_COMPILE_SH)
    own = "#!/bin/bash\nmake -C program/build my_target\n"
    (configs_dir(arguments) / "compile_incremental.sh").write_text(own)

    finish_setup(arguments)

    assert (configs_dir(arguments) / "compile_incremental.sh").read_text() == own
