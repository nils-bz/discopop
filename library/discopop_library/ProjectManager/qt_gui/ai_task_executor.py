import traceback
from collections.abc import Callable
from typing import Optional

from PySide6.QtWidgets import QWidget, QMessageBox

from discopop_library.ProjectManager.ProjectManagerArguments import ProjectManagerArguments
from discopop_library.ProjectManager.gui import widgets
from discopop_library.ProjectManager.qt_gui import dialogs, widgets
from discopop_library.ProjectManager.qt_gui.job_adapter import start_work
from discopop_library.ProjectManager.qt_gui.dialogs import ProgressBox
from discopop_library.ProjectManager.qt_gui.status import StatusLine
from discopop_library.ProjectManager.services.ai_tasks import PredefinedAITask, run_ai_task
from discopop_library.ProjectManager.services.assistant import ModelSession
from discopop_library.ProjectManager.services.jobs import WorkRunner, WorkEvent, WorkOutput, WorkStatus, WorkFinished
from discopop_library.ProjectManager.services.project_lock import ProjectLock
from discopop_library.ProjectManager.services.project_state import ProjectState


class PredefinedAITaskExecutor:
    """Runs a PredefinedAITask, locks the project, shows the progress box and unlocks the project."""

    def __init__(
            self,
            parent: QWidget,
            arguments: ProjectManagerArguments,
            project_state: ProjectState,
            status: StatusLine,
            project_lock: ProjectLock,
            model_factory: Callable[[], ModelSession]
    ):
        self._parent = parent
        self._arguments = arguments
        self._project_state = project_state
        self._status = status
        self._lock = project_lock
        self._model_factory = model_factory

        self._runner: Optional[WorkRunner] = None
        self._box: Optional[ProgressBox] = None
        self._task: Optional[PredefinedAITask] = None

    def run(self, task: PredefinedAITask) -> bool:
        error = task.precondition_error(self._arguments)
        if error is not None:
            dialogs.show_error(self._parent, task.title, error)
            return False
        lock_holder = self._lock.try_acquire(task.title)
        if lock_holder is not None:
            dialogs.show_error(self._parent, task.title, f"The project is currently used by {lock_holder.owner}.")
            return False
        return self._run_task(task)

    def _run_task(self, task: PredefinedAITask) -> bool:
        try:
            self._task = task
            self._output = []
            self._box: ProgressBox = dialogs.show_progress(self._parent, task.title, task.running_message, self.cancel)
            arguments, model_factory = self._arguments, self._model_factory
            self._runner = start_work(
                self._parent, lambda work: run_ai_task(task, arguments, model_factory, work), self._handle
            )
        except Exception:
            if self._box is not None:
                self._box.finish(f"{task.title}: {traceback.format_exc()}", QMessageBox.Icon.Critical)
            self._task = self._box = self._runner = None
            self._lock.release(task.title)
            raise
        self._status.set(task.running_message, widgets.STATUS_BUSY)
        return True

    def _handle(self, event: WorkEvent) -> None:
        if isinstance(event, WorkOutput):
            self._output.append(event.text)
        if isinstance(event, WorkStatus):
            self._status.set(event.text, widgets.STATUS_BUSY)
        if isinstance(event, WorkFinished):
            self._finish(event)

    def _finish(self, event: WorkFinished) -> None:
        task, box, runner = self._task, self._box, self._runner
        self._task = self._box = self._runner = None

        self._lock.release(task.title)

        if runner is not None and runner.cancel_requested:
            icon, message = QMessageBox.Icon.Warning, f"{task.title} was cancelled."
        elif event.error is not None:
            icon, message = QMessageBox.Icon.Critical, f"{task.title} failed. Error: {event.error}."
        else:
            icon, message = (QMessageBox.Icon.Information, task.success_message)
        for change in task.changes():
            self._project_state.publish(change)
        self._status.set(message, widgets.STATUS_OK if event.error is None else widgets.STATUS_FAIL, reset_ms=5000)
        if box is not None:
            box.setDetailedText("\n".join(self._output))
            box.finish(message)


    def cancel(self) -> None:
        if self._runner is not None:
            self._runner.cancel()


