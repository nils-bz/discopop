from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Callable

from discopop_library.ProjectManager.ProjectManagerArguments import ProjectManagerArguments
from discopop_library.ProjectManager.services import assistant
from discopop_library.ProjectManager.services.assistant import ToolModule, ModelSession, Assistant
from discopop_library.ProjectManager.services.jobs import WorkContext
from discopop_library.ProjectManager.services.project_state import ConfigurationsChanged
from discopop_library.ProjectManager.utilities.deriveSettingsFiles import derive_settings_files


class PredefinedAITask(ABC):
    """A predefined, fixed job for the AI based on a prompt, the associated tools and a check of the result."""

    title: str
    running_message: str
    success_message: str = "The task was completed successfully."
    requires_edits: bool

    @abstractmethod
    def load_tools(self) -> List[ToolModule]:
        ...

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
    requires_edits = True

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
        ...

    def finish(self, arguments: ProjectManagerArguments, work: WorkContext) -> None:
        # Derives dp, hd and par settings from the automatically created seq_settings.json.
        derive_settings_files(arguments.project_config_dir, overwrite=False)
        work.output("Derived 'dp_settings.json', 'hd_settings.json' and 'par_settings.json' from 'seq_settings.json'.\n")

    def changes(self) -> List[object]:
        return [ConfigurationsChanged()]

    def _setup_directory_error(self, project_root: str) -> Optional[str]:
        directory = Path(project_root, assistant.SETUP_DIRECTORY)
        if not directory.is_dir() or not any(directory.iterdir()):
            return f"Put your source, build and input files into the {directory} directory first."
        return None


def run_ai_task(
    task: PredefinedAITask,
    arguments: ProjectManagerArguments,
    model_factory: Optional[Callable[[], ModelSession]],
    work: WorkContext
) -> None:
    """Generic wrapper around AI task execution."""
    assistant = Assistant(
        arguments.project_root,
        model_factory(),
        task.load_tools(),
        task.requires_edits,
        task.system_prompt(arguments),
        task.source_dir()
    )
    assistant.run_turn(task.user_message(), work)
    if not work.cancel_event.is_set():
        task.verify(arguments, work)
        task.finish(arguments, work)
