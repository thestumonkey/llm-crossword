import asyncio
import json
import logging
import os
import time

from openai import AsyncOpenAI
from textual.app import App, ComposeResult
from textual.command import Provider, Hit, Hits
from textual.containers import Horizontal, Vertical
from rich.text import Text
from textual.widgets import Header, Footer, Input, RichLog, Static, Button

import main_v4 as server


class NoFocusLog(RichLog):
    can_focus = False


class TuiLogHandler(logging.Handler):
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
            pass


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
    TITLE = "Crossword Solver v4"
    COMMANDS = App.COMMANDS | {CrosswordCommands}
    CSS = """
    #main { height: 1fr; }

    #left {
        width: auto;
        min-width: 40;
        max-width: 40%;
        border-right: solid $primary-darken-2;
    }
    #grid { height: auto; padding: 1 2; }
    #clues { height: 1fr; padding: 0 1; }
    #right { width: 1fr; }
    #chat { height: 1fr; padding: 0 1; }
    #puzzle-select {
        height: auto;
        padding: 0 1;
        border-bottom: solid $primary-darken-2;
    }
    #puzzle-select Button { margin: 0 1; }
    #debug {
        height: 10;
        border-top: solid $warning-darken-2;
        padding: 0 1;
    }
    #debug.hidden { display: none; }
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
                with Horizontal(id="puzzle-select"):
                    yield Button("Easy", id="easy", variant="success")
                    yield Button("Medium", id="medium", variant="primary")
                    yield Button("Hard", id="hard", variant="warning")
                    yield Button("Cryptic", id="cryptic", variant="error")
                yield NoFocusLog(id="chat", markup=True, highlight=False, wrap=True)
        yield NoFocusLog(id="debug", markup=True, highlight=False, wrap=True)
        yield Input(placeholder="Chat with the solver...", id="input")
        yield Footer()

    def on_mount(self) -> None:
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
        self.query_one("#debug", NoFocusLog).toggle_class("hidden")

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

    def _flog(self, text: str) -> None:
        from datetime import datetime
        with open("solver_v4.log", "a") as f:
            f.write(f"[{datetime.now().strftime('%H:%M:%S')}] {text}\n")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        puzzle_type = event.button.id
        server.puzzle = server.load_puzzle(f"data/{puzzle_type}.json")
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

    async def _agent_loop(self) -> None:
        openai_client = AsyncOpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
        model = os.getenv("OPENAI_MODEL_NAME")

        self._log("[bold green]Ready — select a puzzle type to begin.[/bold green]")
        from datetime import datetime
        self._flog(f"\n{'='*60}\nSESSION {datetime.now().isoformat()} model={model}\n{'='*60}")

        async def llm_call(system: str, user: str) -> tuple[str, int]:
            response = await openai_client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
            )
            tokens = response.usage.total_tokens if response.usage else 0
            return response.choices[0].message.content or "", tokens

        while True:
            user_input = await self._queue.get()
            self._flog(f"USER: {user_input}")

            session_tokens = 0
            round_num = 0
            MAX_ROUNDS = 10
            solve_start = time.monotonic()
            prev_length_failures: set = set()  # fed back into build_state annotations

            while round_num < MAX_ROUNDS:
                unanswered = [c for c in server.puzzle.clues if not c.answered]
                if not unanswered:
                    break

                round_num += 1
                answered = len(server.puzzle.clues) - len(unanswered)
                total = len(server.puzzle.clues)
                self._log(f"[dim]⟳ round {round_num} — call 1 ({answered}/{total} answered, {session_tokens:,} tokens)[/dim]")

                # ── Call 1: generate candidates ───────────────────────────
                state = server.build_state(server.puzzle, prev_length_failures or None)
                self._flog(f"ROUND {round_num} STATE:\n{state}")
                try:
                    raw1, tok1 = await llm_call(server.CANDIDATE_PROMPT, state)
                except Exception as e:
                    self._log(f"[bold red]API error: {e}[/bold red]")
                    break
                session_tokens += tok1
                self._flog(f"TOKENS call1={tok1} session={session_tokens}\nRESPONSE1:\n{raw1}")

                try:
                    raw_candidates = server.parse_json(raw1)
                except Exception as e:
                    self._log(f"[bold red]Parse error (call 1): {e}[/bold red]")
                    self._flog(f"PARSE_ERROR1: {e}")
                    break

                for item in raw_candidates:
                    cid = item.get("id", "?")
                    cands = item.get("candidates", [])
                    self._log(f"  [dim]{cid}: {' | '.join(cands)}[/dim]")

                # ── Build domains + AC-3 ──────────────────────────────────
                domains, length_failures = server.build_domains(server.puzzle, raw_candidates)
                prev_length_failures = length_failures  # feed back into next round's state
                domains_raw = {k: list(v) for k, v in domains.items()}  # pre-AC3 snapshot

                # Fix 4: AC-3 guard — if most domains are empty from length failures,
                # the LLM is miscounting. Skip AC-3 (which would cascade-empty valid domains)
                # and retry next round with annotations in build_state.
                total_clues = len(unanswered)
                deleted = []
                if length_failures and len(length_failures) > total_clues * 0.5:
                    self._log(f"[bold yellow]  {len(length_failures)}/{total_clues} length failures — skipping AC-3[/bold yellow]")
                    self._flog(f"LENGTH_GUARD: {len(length_failures)}/{total_clues} failures={length_failures}")
                else:
                    empty = server.ac3(server.puzzle, domains)
                    self._log(f"[dim]  AC-3: { {k: len(v) for k, v in domains.items()} } empty={empty}[/dim]")
                    self._flog(f"AC3 domains={domains} empty={empty}")

                    # Delete blockers for empty domains (blacklist=False so correct answers
                    # aren't poisoned by conflict-based deletion)
                    for clue_id in empty:
                        blocker_id = server.find_blocker(server.puzzle, clue_id)
                        if blocker_id:
                            blocker = server.puzzle.get_clue(blocker_id)
                            if blocker:
                                try:
                                    server.puzzle.delete_answer(blocker, blacklist=False)
                                    deleted.append(blocker_id)
                                    self._log(f"  [red]deleted {blocker_id}[/red] (blocked {clue_id})")
                                    self._flog(f"DELETED {blocker_id} to unblock {clue_id}")
                                except Exception as e:
                                    self._log(f"  [red]delete error: {e}[/red]")

                # Drop empty domains; if AC-3 emptied everything, fall back to pre-AC3
                for cid in [k for k, v in domains.items() if not v]:
                    del domains[cid]

                if not domains and domains_raw:
                    self._log("[yellow]  AC-3 emptied all domains — falling back to pre-AC3 candidates[/yellow]")
                    self._flog("AC3_FALLBACK: using raw domains")
                    domains = domains_raw

                if not domains:
                    self._log("[bold yellow]No valid candidates — stopping.[/bold yellow]")
                    break

                # ── Backtrack to find consistent solutions (partial ok) ───
                solutions = server.backtrack_solve(server.puzzle, domains, max_solutions=5)
                self._log(f"[dim]  backtrack: {len(solutions)} solution(s)[/dim]")
                self._flog(f"SOLUTIONS: {solutions}")

                if not solutions:
                    self._log("[bold yellow]No solutions found — stopping.[/bold yellow]")
                    break

                # ── Unique solution: skip call 2 ──────────────────────────
                if len(solutions) == 1:
                    self._log(f"[dim]  unique solution — skipping call 2[/dim]")
                    chosen = solutions[0]
                    selections = [{"id": k, "answer": v} for k, v in chosen.items()]
                else:
                    # ── Call 2: pick best complete solution ───────────────
                    self._log(f"[dim]⟳ round {round_num} — call 2[/dim]")
                    pick_state = server.build_pick_state(server.puzzle, solutions)
                    self._flog(f"PICK STATE:\n{pick_state}")
                    try:
                        raw2, tok2 = await llm_call(server.PICK_PROMPT, pick_state)
                    except Exception as e:
                        self._log(f"[bold red]API error (call 2): {e}[/bold red]")
                        break
                    session_tokens += tok2
                    self._flog(f"TOKENS call2={tok2} session={session_tokens}\nRESPONSE2:\n{raw2}")
                    try:
                        pick = server.parse_json(raw2)
                        sol_num = int(pick.get("solution", 1)) - 1
                        chosen = solutions[max(0, min(sol_num, len(solutions) - 1))]
                        selections = [{"id": k, "answer": v} for k, v in chosen.items()]
                    except Exception as e:
                        self._log(f"[bold red]Parse error (call 2): {e}[/bold red]")
                        break

                # ── Place ─────────────────────────────────────────────────
                placed, errors = server.place_selections(server.puzzle, selections)

                for clue_id, answer in placed:
                    clue = server.puzzle.get_clue(clue_id)
                    self._log(f"  [green]✓ {clue_id}[/green] [dim]{clue.text if clue else ''}[/dim] → [green]{answer}[/green]")
                for err in errors:
                    self._log(f"  [red]✗ {err}[/red]")

                self._flog(f"PLACED: {placed}\nERRORS: {errors}")

                try:
                    self._refresh_puzzle()
                except Exception as e:
                    self._log(f"  [red]UI error: {e}[/red]")

                if not placed and not deleted and not length_failures:
                    self._log("[bold yellow]No progress — stopping.[/bold yellow]")
                    self._flog("STOPPED: no placements or deletions")
                    break

            # ── Validate ──────────────────────────────────────────────────
            unanswered = [c.id for c in server.puzzle.clues if not c.answered]
            elapsed = time.monotonic() - solve_start
            if not unanswered:
                results = [{"id": c.id, "correct": server.puzzle.validate_clue_chars(c)}
                           for c in server.puzzle.clues]
                correct = sum(1 for r in results if r["correct"])
                total = len(results)
                color = "green" if correct == total else "yellow"
                self._log(
                    f"[bold {color}]Validated: {correct}/{total} correct — "
                    f"{round_num} rounds, {elapsed:.1f}s, {session_tokens:,} tokens[/bold {color}]"
                )
                self._flog(f"VALIDATED: {correct}/{total} rounds={round_num} time={elapsed:.1f}s tokens={session_tokens}")
            else:
                self._log(
                    f"[bold yellow]Stopped: {len(unanswered)} unanswered — "
                    f"{round_num} rounds, {elapsed:.1f}s, {session_tokens:,} tokens[/bold yellow]"
                )


if __name__ == "__main__":
    CrosswordApp().run()
