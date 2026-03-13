import asyncio
import json
import logging
import re

from textual.app import App, ComposeResult
from textual.command import Provider, Hit, Hits
from textual.containers import Horizontal, Vertical
from rich.text import Text
from textual.widgets import Header, Footer, Input, RichLog, Static, Button


class NoFocusLog(RichLog):
    can_focus = False


class TuiLogHandler(logging.Handler):
    """Routes Python log records into a NoFocusLog widget."""

    LEVEL_STYLES = {
        logging.DEBUG: "dim",
        logging.INFO: "cyan",
        logging.WARNING: "yellow",
        logging.ERROR: "bold red",
        logging.CRITICAL: "bold red reverse",
    }

    def __init__(self, widget: "NoFocusLog") -> None:
        super().__init__()
        self._widget = widget

    def emit(self, record: logging.LogRecord) -> None:
        style = self.LEVEL_STYLES.get(record.levelno, "")
        msg = self.format(record)
        try:
            self._widget.write(f"[{style}]{msg}[/{style}]" if style else msg)
        except Exception:
            pass  # never raise from a log handler


import main as server


class CrosswordCommands(Provider):
    async def search(self, query: str) -> Hits:
        app = self.app
        if "debug" in query.lower() or not query:
            yield Hit(
                score=1,
                match_display="Toggle debug log",
                command=app.action_toggle_debug,
                help="Show/hide the debug log panel",
            )


class CrosswordApp(App):
    TITLE = "Crossword Solver"
    COMMANDS = App.COMMANDS | {CrosswordCommands}
    CSS = """
    Screen { layers: base overlay; }
    #main { height: 1fr; }

    #left {
        width: auto;
        min-width: 40;
        max-width: 40%;
        border-right: solid $primary-darken-2;
    }
    #grid {
        height: auto;
        padding: 1 2;
    }
    #clues {
        height: 1fr;
        padding: 0 1;
    }
    #right {
        width: 1fr;
    }
    #chat {
        height: 1fr;
        padding: 0 1;
    }
    #puzzle-select {
        height: auto;
        padding: 0 1;
        border-bottom: solid $primary-darken-2;
    }
    #puzzle-select Button {
        margin: 0 1;
    }
    #debug-container {
        layer: overlay;
        dock: bottom;
        height: 35%;
        border-top: solid $warning-darken-2;
    }
    #debug-container.hidden { display: none; }
    #debug {
        width: 1fr;
        padding: 0 1;
        border-right: solid $primary-darken-2;
    }
    #possibilities-pane {
        width: 1fr;
        padding: 0 1;
    }
    Input { margin-top: 1; }
    """

    def __init__(self):
        super().__init__()
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._runner = None

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="main"):
            with Vertical(id="left"):
                yield Static(id="grid", markup=False)
                yield NoFocusLog(id="clues", markup=True, highlight=False, wrap=True)
            with Vertical(id="right"):
                with Horizontal(id="puzzle-select"):
                    yield Button("Easy", id="easy", variant="success")
                    yield Button("Medium", id="medium", variant="primary")
                    yield Button("Hard", id="hard", variant="warning")
                    yield Button("Cryptic", id="cryptic", variant="error")
                yield NoFocusLog(id="chat", markup=True, highlight=False, wrap=True)
        with Horizontal(id="debug-container"):
            yield NoFocusLog(id="debug", markup=True, highlight=False, wrap=True)
            yield NoFocusLog(id="possibilities-pane", markup=True, highlight=False, wrap=False)
        yield Input(placeholder="Chat with the solver...", id="input")
        yield Footer()

    def on_mount(self) -> None:
        for noisy in ("httpx", "httpcore", "openai", "asyncio", "urllib3", "mcp", "fastmcp"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

        self._refresh_puzzle()
        self.query_one("#input", Input).focus()
        self.run_worker(self._agent_loop(), exclusive=True)

    def action_toggle_debug(self) -> None:
        self.query_one("#debug-container").toggle_class("hidden")

    def _refresh_possibilities(self) -> None:
        if not server.current_possibilities:
            return
        pane = self.query_one("#possibilities-pane", NoFocusLog)
        pane.clear()
        for clue_id, words in server.current_possibilities.items():
            clue = server.puzzle.get_clue(clue_id)
            answered = clue and clue.answered
            id_style = "dim" if answered else "yellow"
            label = f"[{id_style}]{clue_id}[/{id_style}]"
            if clue:
                label += f" [dim]({clue.length}) {clue.text}[/dim]"
            pane.write(label)
            if words:
                word_str = ", ".join(words)
                pane.write(f"  [dim]{word_str}[/dim]" if answered else f"  {word_str}")

    def _refresh_all(self) -> None:
        self._refresh_puzzle()
        self._refresh_possibilities()

    def _refresh_puzzle(self) -> None:
        puzzle = server.puzzle
        self.query_one("#grid", Static).update(self._colored_grid(puzzle))
        clues_log = self.query_one("#clues", RichLog)
        clues_log.clear()
        across = [c for c in puzzle.clues if c.direction.value == "across"]
        down = [c for c in puzzle.clues if c.direction.value == "down"]
        clues_log.write("[bold]Across[/bold]")
        for c in across:
            clues_log.write(self._clue_line(puzzle, c))
        clues_log.write("")
        clues_log.write("[bold]Down[/bold]")
        for c in down:
            clues_log.write(self._clue_line(puzzle, c))


    def _colored_grid(self, puzzle) -> "Text":
        color_map = {}
        for clue in puzzle.clues:
            if clue.answered:
                clue_color = "green" if (clue.answer and puzzle.validate_clue_chars(clue)) else "red"
            else:
                clue_color = "default"
            for row, col in clue.cells():
                if color_map.get((row, col)) == "red" or clue_color == "red":
                    color_map[(row, col)] = "red"
                else:
                    color_map[(row, col)] = clue_color

        clue_cells = {(r, c) for clue in puzzle.clues for r, c in clue.cells()}
        H, V = "\u2500", "\u2502"
        text = Text()
        text.append("\u250c" + H * 3 * puzzle.width + "\u2510" + "\n")
        for row in range(puzzle.height):
            text.append(V)
            for col in range(puzzle.width):
                cell = puzzle.current_grid.cells[row][col]
                if cell.value is None and (row, col) not in clue_cells:
                    text.append(" \u2591 ")
                else:
                    char = cell.value or " "
                    text.append(f" {char} ", style=color_map.get((row, col), "default"))
            text.append(V + "\n")
        text.append("\u2514" + H * 3 * puzzle.width + "\u2518")
        return text

    def _clue_line(self, puzzle, clue) -> str:
        current = "".join(ch or "_" for ch in puzzle.get_current_clue_chars(clue))
        if clue.answered:
            correct = clue.answer and puzzle.validate_clue_chars(clue)
            color = "green" if correct else "red"
            conf = puzzle._confidence.get(clue.id)
            conf_str = f" [dim]{'★' * conf}{'☆' * (5 - conf)}[/dim]" if conf else ""
            suffix = f"  {current}{conf_str} [dim]{clue.answer}[/dim]"
        else:
            color = "white"
            suffix = f"  [dim]{clue.answer}[/dim]" if clue.answer else ""
        return f"[{color}]{clue.id}. {clue.text} ({clue.length})[/{color}]{suffix}"

    def _log(self, msg: str) -> None:
        self.query_one("#chat", RichLog).write(msg)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        puzzle_type = event.button.id
        server.puzzle = server.load_puzzle(f"data/{puzzle_type}.json")
        server.current_possibilities = {}

        # Clear all log panes.
        self.query_one("#chat", NoFocusLog).clear()
        self.query_one("#debug", NoFocusLog).clear()
        self.query_one("#possibilities-pane", NoFocusLog).clear()

        # Reset LLM message history to just the system prompt.
        if self._runner:
            self._runner.reset()

        self._refresh_puzzle()
        self._log(f"[bold green]Loaded {puzzle_type} puzzle — starting solver...[/bold green]")
        self.query_one("#input", Input).focus()
        self.call_later(self._queue.put_nowait, f"solve the {puzzle_type} puzzle")

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.clear()
        event.input.focus()
        if text:
            self._log(f"[bold cyan]You:[/bold cyan] {text}")
            await self._queue.put(text)

    def _dlog(self, msg: str) -> None:
        self.query_one("#debug", NoFocusLog).write(msg)

    def _flog(self, text: str) -> None:
        from datetime import datetime
        with open("solver.log", "a") as f:
            f.write(f"[{datetime.now().strftime('%H:%M:%S')}] {text}\n")

    def _apilog(self, label: str, payload) -> None:
        from datetime import datetime

        def _serialize(obj):
            if hasattr(obj, "model_dump"):
                return obj.model_dump()
            if hasattr(obj, "__dict__"):
                return vars(obj)
            return str(obj)

        with open("api.log", "a") as f:
            f.write(f"\n{'='*60}\n[{datetime.now().strftime('%H:%M:%S')}] {label}\n{'='*60}\n")
            f.write(json.dumps(payload, default=_serialize, indent=2))
            f.write("\n")

    def _on_tool_call(self, name: str, args: dict) -> None:
        """Log tool invocation to the chat pane before it executes."""
        if name in ("delete_answer", "undo", "reset"):
            clue_id = args.get("clue_id", "")
            self._log(f"  [red]{name}[/red]{f' {clue_id}' if clue_id else ''}")
        elif name not in ("guess_clue", "get_group", "solve_fragment"):
            self._log(f"  [dim]{name}({', '.join(f'{k}={v}' for k, v in args.items())})[/dim]")

    def _on_tool_result(self, name: str, args: dict, result_text: str) -> None:
        """Log the human-readable result for each tool to the chat/debug panes."""
        if name == "get_group":
            clue_id = args.get("clue_id", "")
            ids = [i[0] or i[1] for i in re.findall(r"'id':\s*'([^']+)'|\"id\":\s*\"([^\"]+)\"", result_text)]
            self._log(f"  [dim]get_group({clue_id}) → {', '.join(ids)}[/dim]")

        elif name == "solve_fragment":
            for cid, cands in args.get("candidates", {}).items():
                clue = server.puzzle.get_clue(cid)
                clue_hint = f" ({clue.text})" if clue else ""
                words = cands if isinstance(cands, list) else [str(cands)]
                self._dlog(f"[yellow]{cid}{clue_hint}:[/yellow] {', '.join(words)}")
            try:
                rd = json.loads(result_text)
                if rd.get("error"):
                    self._log(f"  [red]solve_fragment: {rd['error']}[/red]")
                    self._dlog(f"[red]solve_fragment error: {rd['error']}[/red]")
                else:
                    for d in rd.get("replaced", []):
                        self._log(f"  [yellow]↩ replaced {d['id']}[/yellow] [dim]{d['old']} → {d['new']}[/dim]")
                    for p in rd.get("placed", []):
                        clue = server.puzzle.get_clue(p["id"])
                        self._log(f"  [green]✓ {p['id']}[/green] [dim]{clue.text if clue else ''}[/dim] → [green]{p['answer']}[/green]")
                    placed = rd.get("placed", [])
                    self._dlog(f"[cyan]solve_fragment:[/cyan] {rd.get('solution_count', 0)} solution(s), placed {len(placed)}: " +
                               "  ".join(f"{p['id']}={p['answer']}" for p in placed))
                    for i, sol in enumerate(rd.get("alternatives", []), 2):
                        self._dlog(f"[dim]Alt {i}: {'  '.join(f'{k}={v}' for k, v in sol.items())}[/dim]")
            except Exception:
                self._log(f"  [dim]solve_fragment → {result_text[:80]}[/dim]")

        elif name == "guess_clue":
            clue_id = args.get("clue_id", "")
            answer = args.get("answer", "")
            clue = server.puzzle.get_clue(clue_id)
            m = re.search(r"'error':\s*'([^']+)'|\"error\":\s*\"([^\"]+)\"", result_text)
            if m:
                self._log(f"  [red]✗ {clue_id}[/red] [dim]{clue.text if clue else ''}[/dim] → [red]{answer}[/red] [dim]({m.group(1) or m.group(2)})[/dim]")
            else:
                self._log(f"  [green]✓ {clue_id}[/green] [dim]{clue.text if clue else ''}[/dim] → [green]{answer}[/green]")

    async def _agent_loop(self) -> None:
        from datetime import datetime
        callbacks = server.AgentCallbacks(
            log=self._log,
            debug=self._dlog,
            file_log=self._flog,
            api_log=self._apilog,
            on_refresh=self._refresh_all,
            on_possibilities_changed=self._refresh_possibilities,
            on_tool_call=self._on_tool_call,
            on_tool_result=self._on_tool_result,
        )
        async with server.AgentRunner(callbacks) as runner:
            self._runner = runner
            self._log("[bold green]Ready — select a puzzle type to begin.[/bold green]")
            self._flog(f"\n{'='*60}\nSESSION {datetime.now().isoformat()}\n{'='*60}")
            while True:
                user_input = await self._queue.get()
                await runner.run_turn(user_input)
