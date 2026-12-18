import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Callable

from discopop_library.ProjectManager.ProjectManagerArguments import ProjectManagerArguments
from discopop_library.ProjectManager.services import assistant, callpath_pruning_advisor, incremental_script, wizard
from discopop_library.ProjectManager.services import callpath_pruning
from discopop_library.ProjectManager.services.assistant import Assistant, LocalTool, ModelSession, ToolModule
from discopop_library.ProjectManager.services.callpath_pruning_advisor import PruningDecision
from discopop_library.ProjectManager.services.configurations import (
    existing_shared_incremental_script,
    has_real_configuration,
    write_shared_incremental_script,
)
from discopop_library.ProjectManager.services.jobs import WorkContext
from discopop_library.ProjectManager.services.project_state import CallpathPruningChanged, ConfigurationsChanged
from discopop_library.ProjectManager.services.wizard import compilation_work
from discopop_library.ProjectManager.utilities.deriveSettingsFiles import derive_settings_files


class PredefinedAITask(ABC):
    """A predefined, fixed job for the AI based on a prompt, the associated tools and a check of the result."""

    title: str
    running_message: str
    success_message: str = "The task was completed successfully."
    requires_edits: bool
    # whether the model may set the compilers and flags (``set_compiler_settings``)
    compiler_settings: bool = True

    @abstractmethod
    def load_tools(self) -> List[ToolModule]:
        ...

    def local_tools(self, arguments: ProjectManagerArguments) -> List[LocalTool]:
        """Tools the task implements itself (beyond the MCP tool modules of ``load_tools``)."""
        return []

    def report(self, arguments: ProjectManagerArguments) -> str:
        """The message shown to the user after a successful run/"""
        return self.success_message

    @abstractmethod
    def system_prompt(self, arguments: ProjectManagerArguments) -> str:
        ...

    def user_message(self) -> str:
        return "Execute the task."

    def source_dir(self) -> str:
        return "."

    def precondition_error(self, arguments: ProjectManagerArguments) -> Optional[str]:
        """Checked on the main thread before anything starts.
        The returned string informs the user why it cannot start."""
        return None

    @abstractmethod
    def verify(self, arguments: ProjectManagerArguments, work: WorkContext) -> None:
        """Called once AI has finished its work, verifies the result and raises in case of invalid result."""
        ...

    @abstractmethod
    def finish(self, arguments: ProjectManagerArguments, work: WorkContext) -> None:
        """Called after successful ``verify`` execution and is responsible for every missing part, the AI does not do
        by itself."""
        ...

    def changes(self) -> List[object]:
        """The ProjectState events which needs to be published afterward."""
        return []


class AutomatedAISetupTask(PredefinedAITask):
    title = "Automated AI Setup"
    success_message = "The project has been setup successfully."
    running_message = "AI is currently setting up the project."
    # no review of proposed edits during the setup: the AI must not change the user's files
    requires_edits = False

    def load_tools(self) -> List[ToolModule]:
        return assistant.load_setup_tools()

    def system_prompt(self, arguments: ProjectManagerArguments) -> str:
        return assistant.SETUP_PROMPT

    def user_message(self) -> str:
        return "Set up this project automatically using AI."

    def source_dir(self) -> str:
        return assistant.SETUP_DIRECTORY

    def precondition_error(self, arguments: ProjectManagerArguments) -> Optional[str]:
        return self._setup_directory_error(arguments.project_root)

    def verify(self, arguments: ProjectManagerArguments, work: WorkContext) -> None:
        if not has_real_configuration(arguments.project_config_dir):
            raise RuntimeError("The AI did not create a configuration.")
        result = wizard.compilation_work(arguments)(work)
        if result is None or result[0] != 0:
            raise RuntimeError("The compile script written by AI does not build the project.")
        return None

    def finish(self, arguments: ProjectManagerArguments, work: WorkContext) -> None:
        derive_settings_files(arguments.project_config_dir, overwrite=True)
        work.output("Derived 'dp_settings.json', 'hd_settings.json' and 'par_settings.json' from 'seq_settings.json'.\n")
        # an existing compile_incremental.sh (e.g. written by the user) is kept: it may hold more than a draft
        if existing_shared_incremental_script(arguments.project_config_dir) is not None:
            work.output("Kept the existing compile_incremental.sh.\n")
            return
        compile_sh_path = os.path.join(arguments.project_config_dir, "compile.sh")
        with open(compile_sh_path, "r") as compile_sh_file:
            draft, found = incremental_script.incremental_draft(compile_sh_file.read())
        if found:
            write_shared_incremental_script(arguments.project_config_dir, draft)
            work.output("Populated compile_incremental.sh from compile.sh.\n")

    def changes(self) -> List[object]:
        return [ConfigurationsChanged()]

    def _setup_directory_error(self, project_root: str) -> Optional[str]:
        directory = Path(project_root, assistant.SETUP_DIRECTORY)
        if not directory.is_dir() or not any(directory.iterdir()):
            return f"Put your source, build and input files into the {directory} directory first."
        return None


class CallpathPruningTask(PredefinedAITask):
    """The AI decides whether the profiling build of ``config`` prunes call path states, and with which parameters
    (``services/callpath_pruning_advisor.py``). The user gets the decision and its reason."""

    title = "Call Path Pruning"
    running_message = "AI is deciding about call path pruning."
    requires_edits = False
    compiler_settings = False

    def __init__(self, config: Optional[str]) -> None:
        self.config = config
        self.decisions: List[PruningDecision] = []

    def load_tools(self) -> List[ToolModule]:
        return []

    def local_tools(self, arguments: ProjectManagerArguments) -> List[LocalTool]:
        return callpath_pruning_advisor.local_tools(arguments, self.config, self.decisions)

    def system_prompt(self, arguments: ProjectManagerArguments) -> str:
        return callpath_pruning_advisor.PROMPT

    def user_message(self) -> str:
        return "Decide about call path pruning for this project."

    def precondition_error(self, arguments: ProjectManagerArguments) -> Optional[str]:
        any_class = ",".join(callpath_pruning.HOTNESS_CHOICES)
        if callpath_pruning.current_hotspots_file(arguments, self.config, hotness=any_class) is None:
            return (
                "Call path pruning needs current hotspot detection results, but "
                + callpath_pruning.why_no_hotspots_file(arguments, self.config, any_class)
                + ". Run the Hotspots stage first."
            )
        return None

    def verify(self, arguments: ProjectManagerArguments, work: WorkContext) -> None:
        if not self.decisions:
            raise RuntimeError("The AI did not store a decision.")
        if callpath_pruning.load_callpath_pruning(arguments.project_dir) != self.decisions[-1].setting:
            raise RuntimeError("The stored call path pruning setting differs from the AI's decision.")

    def finish(self, arguments: ProjectManagerArguments, work: WorkContext) -> None:
        if not self.decisions:
            return
        work.output(callpath_pruning_advisor.describe(self.decisions[-1].setting) + ".\n")

    def report(self, arguments: ProjectManagerArguments) -> str:
        if not self.decisions:
            return self.success_message
        decision = self.decisions[-1]
        return callpath_pruning_advisor.describe(decision.setting) + ".\n\n" + decision.reason

    def changes(self) -> List[object]:
        return [CallpathPruningChanged()] if self.decisions else []


def run_ai_task(
    task: PredefinedAITask,
    arguments: ProjectManagerArguments,
    model_factory: Optional[Callable[[], ModelSession]],
    work: WorkContext
) -> None:
    """Generic wrapper around AI task execution."""
    assistant = Assistant(
        arguments.project_root,
        arguments.project_config_dir,
        model_factory(),
        task.load_tools(),
        task.requires_edits,
        task.system_prompt(arguments),
        task.source_dir(),
        local_tools=task.local_tools(arguments),
        compiler_settings=task.compiler_settings,
    )
    assistant.run_turn(task.user_message(), work)
    if not work.cancel_event.is_set():
        task.finish(arguments, work)
        task.verify(arguments, work)
