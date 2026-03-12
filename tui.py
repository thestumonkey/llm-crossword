import asyncio
import json
import logging
import os

from openai import AsyncOpenAI
from textual.app import App, ComposeResult
from textual.command import Provider, Hit, Hits
from textual.containers import Horizontal, Vertical
from rich.text import Text
from textual.widgets import Header, Footer, Input, RichLog, Static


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
    #debug {
        layer: overlay;
        dock: bottom;
        height: 12;
        border-top: solid $warning-darken-2;
        padding: 0 1;
        display: none;
    }
    #debug.visible { display: block; }
    Input { margin-top: 1; }
    """

    def __init__(self):
        super().__init__()
        self._queue: asyncio.Queue[str] = asyncio.Queue()

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="main"):
            with Vertical(id="left"):
                yield Static(id="grid", markup=False)
                yield NoFocusLog(id="clues", markup=True, highlight=False, wrap=True)
            with Vertical(id="right"):
                yield NoFocusLog(id="chat", markup=True, highlight=False, wrap=True)
        yield NoFocusLog(id="debug", markup=True, highlight=False, wrap=True)
        yield Input(placeholder="Chat with the solver...", id="input")
        yield Footer()

    def on_mount(self) -> None:
        # Attach TuiLogHandler to the root logger so all log output appears in the debug panel
        debug_widget = self.query_one("#debug", NoFocusLog)
        handler = TuiLogHandler(debug_widget)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        logging.getLogger().addHandler(handler)
        logging.getLogger().setLevel(logging.DEBUG)
        for noisy in ("httpx", "httpcore", "openai", "asyncio", "urllib3"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

        self._refresh_puzzle()
        self.query_one("#input", Input).focus()
        self.run_worker(self._agent_loop(), exclusive=True)

    def action_toggle_debug(self) -> None:
        debug = self.query_one("#debug", NoFocusLog)
        debug.toggle_class("visible")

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

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.clear()
        event.input.focus()
        if text:
            self._log(f"[bold cyan]You:[/bold cyan] {text}")
            await self._queue.put(text)

    async def _agent_loop(self) -> None:
        openai_client = AsyncOpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
        model = os.getenv("OPENAI_MODEL_NAME")

        async with server.Client(server.mcp) as client:
            mcp_tools = await client.list_tools()
            openai_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description or "",
                        "parameters": t.inputSchema,
                    },
                }
                for t in mcp_tools
            ]
            messages = [{"role": "system", "content": server.SYSTEM_PROMPT}]
            self._log("[bold green]Ready — select a puzzle type to begin.[/bold green]")

            while True:
                user_input = await self._queue.get()
                messages.append({"role": "user", "content": user_input})

                tool_calls_total = 0
                MAX_TOOL_CALLS = 200
                while tool_calls_total < MAX_TOOL_CALLS:
                    puzzle_incomplete = (
                        bool(server.puzzle.clues)
                        and not all(c.answered for c in server.puzzle.clues)
                    )
                    answered = sum(1 for c in server.puzzle.clues if c.answered)
                    total = len(server.puzzle.clues)
                    self._log(f"[dim]⟳ thinking... ({answered}/{total} clues answered, {tool_calls_total} tool calls so far)[/dim]")
                    try:
                        response = await openai_client.chat.completions.create(
                            model=model,
                            messages=messages,
                            tools=openai_tools,
                            tool_choice="required" if puzzle_incomplete else "auto",
                        )
                    except Exception as e:
                        self._log(f"[bold red]API error: {e}[/bold red]")
                        break
                    msg = response.choices[0].message
                    messages.append(msg)

                    if msg.content:
                        self._log(f"[bold yellow]Assistant:[/bold yellow] {msg.content}")
                    if not msg.tool_calls:
                        break

                    tool_calls_total += len(msg.tool_calls)
                    first_guess_failed = False
                    seen_guess = False
                    for tc in msg.tool_calls:
                        args = json.loads(tc.function.arguments or "{}")
                        name = tc.function.name

                        if first_guess_failed and name == "guess_clue":
                            clue_id = args.get("clue_id", "")
                            result_text = json.dumps({"error": "Skipped: the target guess_clue failed. Fix the target answer before placing crossings."})
                            self._log(f"  [dim]skipped {clue_id} (target failed)[/dim]")
                            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_text})
                            continue

                        if name in ("delete_answer", "undo", "reset"):
                            clue_id = args.get("clue_id", "")
                            self._log(f"  [red]{name}[/red]{f' {clue_id}' if clue_id else ''}")
                        elif name not in ("guess_clue", "get_group", "get_clues"):
                            self._log(f"  [dim]{name}({', '.join(f'{k}={v}' for k, v in args.items())})[/dim]")

                        try:
                            result = await client.call_tool(name, args)
                            result_text = "\n".join(c.text for c in result.content if hasattr(c, "text")) or str(result)
                        except Exception as e:
                            result_text = f"Error: {e}"
                            self._log(f"  [red]Error: {e}[/red]")

                        if name == "guess_clue":
                            if not seen_guess and '"error"' in result_text:
                                first_guess_failed = True
                            seen_guess = True

                        if name == "get_group":
                            import re as _re
                            clue_id = args.get("clue_id", "")
                            ids = [i[0] or i[1] for i in _re.findall(r"'id':\s*'([^']+)'|\"id\":\s*\"([^\"]+)\"", result_text)]
                            self._log(f"  [dim]get_group({clue_id}) → {', '.join(ids)}[/dim]")

                        if name == "guess_clue":
                            import re as _re
                            clue_id = args.get("clue_id", "")
                            words = args.get("words", [])
                            clue = server.puzzle.get_clue(clue_id)
                            clue_text = clue.text if clue else ""
                            word_str = " ".join(words)
                            m = _re.search(r"'error':\s*'([^']+)'|\"error\":\s*\"([^\"]+)\"", result_text)
                            if m:
                                err = m.group(1) or m.group(2)
                                self._log(f"  [red]✗ {clue_id}[/red] [dim]{clue_text}[/dim] → [red]{word_str}[/red] [dim]({err})[/dim]")
                            else:
                                self._log(f"  [green]✓ {clue_id}[/green] [dim]{clue_text}[/dim] → [green]{word_str}[/green]")

                        try:
                            self._refresh_puzzle()
                        except Exception as e:
                            self._log(f"  [red]UI error: {e}[/red]")
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result_text,
                        })
                else:
                    self._log(f"[bold yellow]Reached {MAX_TOOL_CALLS} tool calls — stopping.[/bold yellow]")
