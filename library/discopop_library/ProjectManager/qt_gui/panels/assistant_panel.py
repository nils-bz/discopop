# This file is part of the DiscoPoP software (http://www.discopop.tu-darmstadt.de)
#
# Copyright (c) 2020, Technische Universitaet Darmstadt, Germany
#
# This software may be modified and distributed under the terms of
# the 3-Clause BSD License.  See the LICENSE file in the package base
# directory for details.

"""The Assistant panel -- chats with an LLM that can drive DiscoPoP (``services/assistant.py``).

Every tab (:class:`ChatTab`) is a conversation of its own with its assistant, its own history, prompt and tools, so the
topics of two tabs do not mix. A turn runs on a ``WorkRunner`` and its text and tool calls arrive as ``WorkOutput``
lines.
"""

from typing import Callable, Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QPlainTextEdit,
    QTabBar,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from discopop_library.ProjectManager.ProjectManagerArguments import ProjectManagerArguments
from discopop_library.ProjectManager.qt_gui import dialogs, widgets
from discopop_library.ProjectManager.qt_gui.job_adapter import start_work
from discopop_library.ProjectManager.qt_gui.panel import Panel
from discopop_library.ProjectManager.qt_gui.status import StatusLine
from discopop_library.ProjectManager.services import assistant
from discopop_library.ProjectManager.services.assistant import (
    Assistant,
    ModelSession,
    ToolModule,
    TurnResult,
    load_mcp_tools,
)
from discopop_library.ProjectManager.services.assistant_backends import make_session, resolve_backend
from discopop_library.ProjectManager.services.jobs import (
    WorkEvent,
    WorkFinished,
    WorkOutput,
    WorkRunner,
    WorkStatus,
)
from discopop_library.ProjectManager.services.project_state import ProjectState, SuggestionExplanationRequested

CHAT_TITLE = "Chat"
BUSY_PREFIX = "● "


def model_factory_from_arguments() -> Callable[[], ModelSession]:
    """The backend as chosen by the environment variables (``services/assistant_backends.py``).

    Resolved when a session is created (on the initializer's thread), so a wrong setting is reported in the panel.
    """
    return lambda: make_session(resolve_backend())


TEXT_STYLES: Dict[str, Dict[str, str]] = {
    "You": {"who": "font-weight:bold", "text": "font-weight:bold"},
    "tool": {"who": "color:gray", "text": "color:gray"},
    "error": {"who": "color:#b00", "text": "color:gray"},
    "thinking": {"who": "", "text": "font-style:italic"},
}


class ChatTab(QWidget):
    """One conversation with its assistant, its transcript, its input and the turn that runs.

    ``create_assistant`` runs on a worker thread, so it must not touch widgets. ``first_message`` is sent as soon as
    the assistant exists. The transcript shows ``first_message_label`` in its place, if there is one.
    """


    busy_changed = Signal(bool) # True when a turn starts, False when it ended (any way)

    def __init__(
        self,
        create_assistant: Callable[[], Assistant],
        project_state: ProjectState,
        status: StatusLine,
        first_message: Optional[str] = None,
        first_message_label: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.project_state = project_state
        self.status = status
        self._assistant: Optional[Assistant] = None
        self._assistant_init_error: Optional[str] = None
        self._first_message = first_message
        self._first_message_label = first_message_label
        self._runner: Optional[WorkRunner] = None
        self._thinking_shown = False

        self.transcript = QTextBrowser()
        self.input = QPlainTextEdit()
        self.input.setPlaceholderText("e.g. Where does the program spend its time, and what can be parallelized?")
        self.input.setMaximumHeight(90)
        self.send_button = widgets.primary_button("Send", self.send)
        self.stop_button = widgets.create_button("Stop", self.cancel)

        layout = QVBoxLayout(self)
        layout.addWidget(self.transcript, 1)
        row = QHBoxLayout()
        row.addWidget(self.input, 1)
        row.addWidget(self.send_button)
        row.addWidget(self.stop_button)
        layout.addLayout(row)
        self._update_buttons()

        # the assistant is created in the background (importing the SDK and the MCP tools takes a moment).Until then,
        # Send is disabled. On a plain worker thread, not a QThread owned by the tab: deleting the tab while the work
        # still runs would destroy a running QThread, thereby aborting the process leading to the adapter's timer just
        # dying with it
        self._init_runner: Optional[WorkRunner] = start_work(
            self, lambda _work: create_assistant(), self._on_assistant_created
        )

    def is_running(self) -> bool:
        return self._runner is not None

    def send(self) -> None:
        """Send the text of the input field."""
        text = self.input.toPlainText().strip()
        if not text or self.is_running():
            return
        if self._assistant is None:
            dialogs.show_error(self, "Assistant", self._init_error_message())
            return
        self.input.clear()
        self._start_turn(self._assistant, text)

    def cancel(self) -> None:
        """Stop the turn that runs, and do not wait for an assistant that is still being created."""
        if self._runner is not None:
            self._runner.cancel()
            self.status.set("Stopping the assistant ...", widgets.STATUS_STOP)
        if self._init_runner is not None:
            self._init_runner.cancel()

    def _start_turn(self, assistant: Assistant, text: str, label: Optional[str] = None) -> None:
        self._runner = start_work(self, lambda work: assistant.run_turn(text, work), self._handle)
        self._append("You", text if label is None else f"[{label}]")
        self.status.set("Assistant working ...", widgets.STATUS_BUSY)
        self._update_buttons()
        self.busy_changed.emit(True)

    def _handle(self, event: WorkEvent) -> None:
        if isinstance(event, WorkOutput):
            if event.text.startswith("▶ "):
                self._append("tool", event.text[2:])
            else:
                self._append("Assistant", event.text)
        elif isinstance(event, WorkStatus):
            self.status.set(event.text, widgets.STATUS_BUSY)
        elif isinstance(event, WorkFinished):
            self._runner = None
            self._update_buttons()
            self.busy_changed.emit(False)
            if event.error is not None:
                self._append("error", event.error)
                self.status.set("Assistant failed", widgets.STATUS_FAIL, reset_ms=5000)
                return
            self._hide_thinking()
            self.status.set("Assistant done", widgets.STATUS_OK, reset_ms=3000)
            self._publish_results(event.result)

    def _publish_results(self, result: TurnResult) -> None:
        for event_type in result.changes:
            self.project_state.publish(event_type())

    def _append(self, who: str, text: str) -> None:
        self._hide_thinking()
        self._append_entry(who, text, who)
        if self.is_running():
            self._show_thinking()

    def _append_entry(self, who: str, text: str, kind: str) -> None:
        style = TEXT_STYLES.get(kind, "")
        who_style = style.get("who", "") if style != "" else ""
        text_style = style.get("text", "") if style != "" else ""
        escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
        entry = (f'<p style="{who_style}">'
                    f'<b>{who}:</b> <span style="{text_style}">{escaped}</span>'
                 f'</p>')
        self.transcript.append(entry)

    def _show_thinking(self) -> None:
        if self._thinking_shown:
            return
        self._append_entry("Assistant", "Thinking...", "thinking")
        self._thinking_shown = True

    def _hide_thinking(self) -> None:
        if not self._thinking_shown:
            return
        self._remove_last_entry()
        self._thinking_shown = False

    def _remove_last_entry(self) -> None:
        cursor = QTextCursor(self.transcript.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.movePosition(QTextCursor.MoveOperation.StartOfBlock, QTextCursor.MoveMode.KeepAnchor)
        cursor.removeSelectedText()
        cursor.deletePreviousChar()  # paragraph break to avoid empty line remaining

    def _on_assistant_created(self, event: WorkEvent) -> None:
        if not isinstance(event, WorkFinished):
            return
        cancelled = self._init_runner is not None and self._init_runner.cancel_requested
        self._init_runner = None
        if event.error is not None:
            self._assistant_init_error = event.error
        else:
            self._assistant = event.result
        self._update_buttons()
        if self._first_message is None or cancelled:
            return
        if self._assistant is None:
            self._append("error", self._init_error_message())
        else:
            self._start_turn(self._assistant, self._first_message, self._first_message_label)

    def _init_error_message(self) -> str:
        if self._assistant_init_error is not None:
            return f"Could not start assistant: {self._assistant_init_error}"
        return "Could not start assistant."

    def _update_buttons(self) -> None:
        is_init_done = self._assistant is not None or self._assistant_init_error is not None
        self.send_button.setEnabled(not self.is_running() and is_init_done)
        self.stop_button.setEnabled(self.is_running())


class AssistantPanel(Panel):
    """The chats as tabs. User's chat, which stays, and those :meth:`open_chat` adds for a new topic."""

    def __init__(
        self,
        arguments: ProjectManagerArguments,
        project_state: ProjectState,
        status: StatusLine,
        model_factory: Optional[Callable[[], ModelSession]] = None,
        tool_loader: Callable[[], List[ToolModule]] = load_mcp_tools,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(arguments, project_state, status, parent)
        self._model_factory: Callable[[], ModelSession] = model_factory or model_factory_from_arguments()
        self._tool_loader = tool_loader

        self.tabs = QTabWidget()
        self.tabs.setTabsClosable(True)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setElideMode(Qt.TextElideMode.ElideRight)
        self.tabs.tabCloseRequested.connect(self._close_tab)

        self.setObjectName(widgets.ASSISTANT_PANEL_NAME)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QVBoxLayout(self)
        self.header = widgets.PanelHeader(
            "AI Assistant", "A chat that can run certain DiscoPoP tasks for you and explain the tasks outputs."
        )
        layout.addWidget(self.header)
        layout.addWidget(self.tabs, 1)

        self.main_chat = self.open_chat(CHAT_TITLE, self._create_assistant)
        # remove close button, main chat should not be closable
        for side in (QTabBar.ButtonPosition.LeftSide, QTabBar.ButtonPosition.RightSide):
            self.tabs.tabBar().setTabButton(0, side, None)

        self.project_state.subscribe(
            SuggestionExplanationRequested,
            lambda _event: self._handle_suggestion_explanation_requested(_event)
        )

    def open_chat(
        self,
        title: str,
        create_assistant: Callable[[], Assistant],
        first_message: Optional[str] = None,
        first_message_label: Optional[str] = None,
    ) -> ChatTab:
        """Open a tab with a conversation of its own and show it (see :class:`ChatTab` for the arguments).

        The tabs run independently of each other meaning that an assistant of a new tab should only get tools that do
        not write to ``.discopop``, as the user's chat may be running the pipeline (``gather_data``) at the same time.
        """
        chat = ChatTab(create_assistant, self.project_state, self.status, first_message, first_message_label)
        self.tabs.setCurrentIndex(self.tabs.addTab(chat, title))
        self.tabs.setTabToolTip(self.tabs.indexOf(chat), title)
        chat.busy_changed.connect(lambda busy: self._show_busy(chat, title, busy))
        return chat

    def cancel_jobs(self) -> None:
        for index in range(self.tabs.count()):
            chat = self.tabs.widget(index)
            if isinstance(chat, ChatTab):
                chat.cancel()

    def _show_busy(self, chat: ChatTab, title: str, busy: bool) -> None:
        self.tabs.setTabText(self.tabs.indexOf(chat), (BUSY_PREFIX if busy else "") + title)

    def _close_tab(self, index: int) -> None:
        chat = self.tabs.widget(index)
        if not isinstance(chat, ChatTab) or chat is self.main_chat:
            return
        was_running = chat.is_running()
        chat.cancel()
        self.tabs.removeTab(index)
        chat.deleteLater()
        if was_running:
            self.status.set("Assistant stopped", widgets.STATUS_STOP, reset_ms=3000)

    def _create_assistant(self) -> Assistant:
        return Assistant(
            self.arguments.project_root, self.arguments.project_config_dir, self._model_factory(), self._tool_loader()
        )

    def _create_explain_assistant(self) -> Assistant:
        return Assistant(
            self.arguments.project_root,
            self.arguments.project_config_dir,
            self._model_factory(),
            assistant.load_explain_tools(),
            system_prompt=assistant.EXPLAIN_PROPOSAL_PROMPT,
            compiler_settings=False,
        )

    def _handle_suggestion_explanation_requested(self, event: SuggestionExplanationRequested) -> None:
        self.open_chat(
            f"Suggestion {event.suggestion.id}",
            self._create_explain_assistant,
            assistant.build_explain_message(event.suggestion, event.corresponding_patch),
            f"Explain suggestion {event.suggestion.id}",
        )
