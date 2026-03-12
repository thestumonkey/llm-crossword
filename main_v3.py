import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Callable, Any

from fastmcp import FastMCP, Client
from dotenv import load_dotenv
from openai import AsyncOpenAI

from puzzle import load_puzzle
from src.crossword.exceptions import InvalidClueError


load_dotenv()

logging.basicConfig(level=logging.DEBUG, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("crossword")

puzzle = load_puzzle("data/easy.json")
current_possibilities: dict = {}  # cumulative possibilities across all fragments, for TUI display

class PUZZLE_TYPE(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    CRYPTIC = "cryptic"

SKIP = "__SKIP__"  # Sentinel meaning "skip this clue" in a partial solution.

mcp = FastMCP(name="CrosswordSolver")


# ── Candidate filtering ───────────────────────────────────────────────────────

def filter_possibilities(raw_candidates: dict) -> tuple[dict, dict]:
    """Normalise and filter LLM candidates for each clue.

    Accepts answered clues too — the search may find a better answer.
    For answered clues, ensures their current answer is always a candidate
    so the search can choose to keep it.

    Only rejects: non-alpha characters, wrong length, previously blacklisted guesses.
    Grid conflicts are NOT filtered here — the in-memory search handles consistency.

    Returns:
        possibilities: {clue_id: [word, ...]} — words passing basic checks, plus SKIP.
        rejected:      {clue_id: [word, ...]} — words that failed, for diagnostics.
    """
    possibilities: dict = {}
    rejected: dict = {}
    for clue_id, raw_words in raw_candidates.items():
        clue = puzzle.get_clue(clue_id)
        if clue is None:
            continue
        accepted, rejected_words = [], []
        for raw in raw_words:
            word = raw.upper().replace(" ", "").replace("-", "")
            if not word.isalpha():
                rejected_words.append(word)
                continue
            if len(word) != clue.length:
                rejected_words.append(word)
                continue
            if word in puzzle._bad_guesses.get(clue_id, set()):
                rejected_words.append(word)
                continue
            if word not in accepted:
                accepted.append(word)
        # For answered clues, always include the current answer so the search
        # can choose to keep it if nothing better fits.
        if clue.answered:
            current = "".join(ch or "" for ch in puzzle.get_current_clue_chars(clue))
            if len(current) == clue.length and current not in accepted:
                accepted.insert(0, current)
        if accepted:
            possibilities[clue_id] = accepted + [SKIP]
        if rejected_words:
            rejected[clue_id] = rejected_words
    return possibilities, rejected


# ── Crossing pruning ─────────────────────────────────────────────────────────

def prune_by_crossing_compatibility(possibilities: dict, crossing_pairs: list) -> None:
    """Remove words with no compatible partner at any crossing, until stable.
    SKIP is always kept — it is compatible with everything.
    """
    changed = True
    while changed:
        changed = False
        for clue_id_a, pos_in_a, clue_id_b, pos_in_b in crossing_pairs:
            if clue_id_a not in possibilities or clue_id_b not in possibilities:
                continue
            before = len(possibilities[clue_id_a])
            possibilities[clue_id_a] = [
                word_a for word_a in possibilities[clue_id_a]
                if word_a == SKIP or any(
                    word_b == SKIP or word_a[pos_in_a] == word_b[pos_in_b]
                    for word_b in possibilities[clue_id_b]
                )
            ]
            if len(possibilities[clue_id_a]) < before:
                changed = True


# ── Backtracking search ───────────────────────────────────────────────────────

def find_crossing_solutions(
    clue_index: int,
    partial_solution: dict,
    clue_ids: list,
    crossing_pairs: list,
    possibilities: dict,
    solutions: list,
) -> None:
    """Pure in-memory search: find up to 5 consistent word assignments.

    Consistency is checked against partial_solution using crossing_pairs —
    no grid reads or writes happen here. SKIP is always a valid choice,
    so partial solutions are always possible.
    """
    if len(solutions) >= 5:
        return

    if clue_index == len(clue_ids):
        if partial_solution:
            solutions.append(dict(partial_solution))
        return

    clue_id = clue_ids[clue_index]
    for word in possibilities[clue_id]:
        if word == SKIP:
            find_crossing_solutions(clue_index + 1, partial_solution, clue_ids, crossing_pairs, possibilities, solutions)
        else:
            # Check this word is consistent with every already-assigned crossing clue.
            if all(
                partial_solution[other_id][other_pos] == word[my_pos]
                for my_id, my_pos, other_id, other_pos in crossing_pairs
                if my_id == clue_id and other_id in partial_solution
            ):
                partial_solution[clue_id] = word
                find_crossing_solutions(clue_index + 1, partial_solution, clue_ids, crossing_pairs, possibilities, solutions)
                del partial_solution[clue_id]


# ── Placement ─────────────────────────────────────────────────────────────────


def place_best_solution(solutions: list) -> tuple[list, list, list]:
    """Place the solution covering the most clues onto the grid.

    For answered clues where the search chose a different word, the old
    answer is deleted first (not blacklisted — it may be correct for a
    different fragment). Confidence derives from solution count.

    Returns:
        placed:   [{"id", "answer"}, ...] — clues successfully placed.
        replaced: [{"id", "old", "new"}, ...] — answered clues overwritten.
        errors:   [{"id", "error"}, ...] — unexpected placement failures.
    """
    placed, replaced, errors = [], [], []
    best_solution = max(solutions, key=len)
    confidence = max(1, 6 - len(solutions))  # fewer solutions → higher confidence
    for clue_id, word in best_solution.items():
        clue = puzzle.get_clue(clue_id)
        if clue is None:
            continue
        # If already answered with the same word, nothing to do.
        if clue.answered:
            current = "".join(ch or "" for ch in puzzle.get_current_clue_chars(clue))
            if current == word:
                continue
            # Different word — remove the old answer so we can place the new one.
            old = current
            puzzle.delete_answer(clue, blacklist=False)
            replaced.append({"id": clue_id, "old": old, "new": word})
        try:
            puzzle.set_clue_chars(clue, list(word))
            puzzle.set_confidence(clue, confidence)
            placed.append({"id": clue_id, "answer": word})
        except InvalidClueError as e:
            errors.append({"id": clue_id, "error": str(e)})
    return placed, replaced, errors


# ── MCP tools ─────────────────────────────────────────────────────────────────

@mcp.tool()
def list_clues():
    """List all clue IDs, texts and answered status. Call once at the start."""
    return [
        {"id": c.id, "clue": c.text, "length": c.length, "answered": c.answered}
        for c in puzzle.clues
    ]


@mcp.tool()
def get_group(clue_id: str):
    """Get a clue and all crossing clues with current answer state and intersects.

    Returns a list of clue objects. Each has:
      "answer": current letters with underscores for unknowns; spaces separate words e.g. "CRASH_____" or "OED_ _US"
      "intersects": [[pos_in_this_clue, other_clue_id, pos_in_other_clue], ...]
        All positions are 0-indexed (first letter = 0).
    After ONE get_group call you have all info for the entire crossing fragment —
    call solve_fragment immediately, do not call get_group again."""
    result = puzzle.get_group_info(clue_id)
    if result is None:
        return {"error": f"Clue {clue_id} not found"}
    return result


@mcp.tool()
def solve_fragment(candidates: dict) -> dict:
    """Filter candidates, find crossing-consistent solutions, and place the best one.

    Call format:
      solve_fragment(candidates={"6A": ["CRASHHELMET", ...], "19D": ["BOASTED", ...], ...})

    candidates: clue_id → list of 5 candidate answers (flat uppercase, no spaces).
    Returns {"placed": [{"id": ..., "answer": ...}, ...], "solution_count": N}."""

    possibilities, rejected = filter_possibilities(candidates)
    if not possibilities:
        return {"error": "No valid candidates after filtering.", "rejected": rejected}

    # Build crossing pairs once from intersects — used by both pruning and search.
    # Only pairs where both clues are in possibilities are relevant.
    cell_map = puzzle._cell_map
    crossing_pairs = [
        (clue_id_a, pos_a, crossing_clue.id, pos_b)
        for clue_id_a in possibilities
        for pos_a, (row, col) in enumerate(puzzle.get_clue(clue_id_a).cells())
        for crossing_clue, pos_b in cell_map[(row, col)]
        if crossing_clue.id in possibilities and crossing_clue.id != clue_id_a
    ]

    prune_by_crossing_compatibility(possibilities, crossing_pairs)

    global current_possibilities
    current_possibilities.update({
        cid: [w for w in words if w != SKIP]
        for cid, words in possibilities.items()
    })

    clue_ids = list(possibilities.keys())
    solutions: list = []
    find_crossing_solutions(0, {}, clue_ids, crossing_pairs, possibilities, solutions)
    solutions.sort(key=lambda s: -len(s))

    if not solutions:
        return {"error": "No consistent solution found.", "rejected": rejected}

    placed, replaced, errors = place_best_solution(solutions)

    unanswered_remaining = [c.id for c in puzzle.clues if not c.answered]
    result = {
        "placed": placed,
        "solution_count": len(solutions),
        "unanswered_remaining": len(unanswered_remaining),
    }
    if replaced:
        result["replaced"] = replaced
    if not unanswered_remaining:
        result["complete"] = True
    if len(solutions) > 1:
        result["alternatives"] = solutions[1:]
    if errors:
        result["errors"] = errors
    if rejected:
        result["rejected"] = rejected
    return result


@mcp.tool()
def guess_clue(clue_id: str, answer: str, confidence: int = 3):
    """Place an answer for a clue. answer: flat uppercase string e.g. 'CRASHHELMET'.
    You MUST call filter_candidates first — only place answers returned in the 'valid' list.
    confidence: 1-5 (1=uncertain, 5=certain)."""
    clue = puzzle.get_clue(clue_id)
    if clue is None:
        return {"error": f"Clue {clue_id} not found"}

    normalized = answer.upper().replace(" ", "").replace("-", "")
    if not normalized.isalpha():
        return {"error": f"Answer must contain only letters, got '{normalized}'."}
    if len(normalized) != clue.length:
        return {"error": f"Wrong length {len(normalized)}, need {clue.length}. Call filter_candidates first."}
    if normalized in puzzle._bad_guesses.get(clue_id, set()):
        return {"error": f"'{normalized}' was already placed and deleted — call filter_candidates for alternatives."}

    try:
        puzzle.set_clue_chars(clue, list(normalized))
    except InvalidClueError as e:
        logger.debug("guess_clue %s: rejected — %s", clue_id, e)
        return {"error": str(e)}
    puzzle.set_confidence(clue, confidence)
    logger.debug("guess_clue %s: accepted (confidence=%d)", clue_id, confidence)
    return {"ok": True}

@mcp.tool()
def delete_answer(clue_id: str):
    """Remove a placed answer so it can be re-guessed."""
    clue = puzzle.get_clue(clue_id)
    if clue is None:
        logger.warning("delete_answer: %s not found", clue_id)
        return {"error": f"Clue {clue_id} not found"}
    try:
        puzzle.delete_answer(clue)
    except InvalidClueError as e:
        return {"error": str(e)}
    return {"ok": True}




@mcp.tool()
def validate():
    """Check all answers against the solution. Only call when every clue has returned ok:true."""
    unanswered = [c.id for c in puzzle.clues if not c.answered]
    if unanswered:
        return {"error": f"These clues are not yet placed: {unanswered}. Each must return ok:true from guess_clue before you validate."}
    results = [
        {"id": c.id, "correct": puzzle.validate_clue_chars(c)}
        for c in puzzle.clues
    ]
    return {
        "results": results,
        "correct": sum(1 for r in results if r["correct"]),
        "total": len(results),
    }

@mcp.tool()
def reset():
    """Reset the puzzle to its initial state."""
    puzzle.reset()

@mcp.tool()
def undo():
    """Undo the last guess."""
    puzzle.undo()

@mcp.tool()
def select_puzzle(puzzle_type: PUZZLE_TYPE):
    """Load a puzzle. Types: easy, medium, hard, cryptic."""
    global puzzle
    puzzle = load_puzzle(f"data/{puzzle_type.value}.json")


SYSTEM_PROMPT = (
    "You are an expert crossword puzzle solver, well versed in strategies on solving order and the likelihood of a word being correct depoending on position "
    "You will the crossword, calling get_group(clue_id) and then calling solve_fragment with your guess candidates so that I can see progress over time"
    "CROSSWORD NOTATION — numbers in parentheses are word lengths: "
    "  (7,3) = two-word answer: 7-letter word + 3-letter word = 10 letters total, written as one string. "
    "  (4) = single 4-letter word. "
    "  Always think of the actual phrase first, then concatenate without spaces or symbols/punctuation: CRASH HELMET = CRASHHELMET. "
    "  Never invent nonsense — every candidate must be a real English word or well-known phrase. "

    "READING get_group OUTPUT: "
    "  'answer' shows current letters with underscores for unknowns. "
    "    A space in the answer separates words, e.g. 'OED_ _US' = 8-letter two-word answer. "
    "  'intersects' = [[pos_in_this, other_id, pos_in_other], ...], all positions 0-indexed (first letter = 0). "
    "  get_group returns the target clue AND every clue_id that crosses it. "
    "  One get_group call gives you EVERYTHING for the whole fragment. "

    "Workflow — repeat until complete: "
    "  1. Call list_clues() to get the full clue list and pick a starting clue. "
    "     If the user message already lists all unanswered clues with their texts, skip this. "
    "  2. Pick an unanswered clue, prioritising those with fewest blank letters and short words "
    "     Call get_group(clue_id) — returns the clue text, length, current letters, and all crossing clues with the same. "
    "     Your aim is to solve the clues in the fragment.  If you know some but not all you can submit with solve_fragment. Do not try to hold all the solutions in memory, solve_fragment function is your friend and will help you."
    "  3. Onece you have a collection of solutions for the clues from get_group call, call solve_fragment with candidates for every clue in the group. "
    "     Format: {\"clue_id\": [\"WORD1\", \"WORD2\", ...], ...} provide alternate answers whenever you can"
    "     - Only include a clue if you have at least one answer you believe in. "
    "     - First candidate is your best guess. include all valid answers you can generate for the clue. Additional candidates are real alternatives which should be included unless you are positive the single answer is correct. try for 5"
    "     - Exact letter count required. No spaces or punctuation. Distinct candidates only. "
    "     - Conflicting grid letters are fine to submit — the server resolves conflicts. "
    "     - whener you feel you have solved a clue as well as all of it's crossings you will call solve_fragment to save them"
    "  4. Check solve_fragment response: "
    "     - 'unanswered_remaining' = how many clues still need answers. "
    "     - If 'complete': true — call validate immediately. "
    "     - Otherwise go back to step 2. "

    "RULES: "
    "  - get_group then solve_fragment, every time. Never call get_group twice in a row. "
    "  - Never repeat a candidate in the same list. "
)




@dataclass
class AgentCallbacks:
    """Display callbacks supplied by the caller (TUI or text mode).
    All default to no-ops so callers only override what they need.
    """
    log: Callable[[str], None] = field(default=lambda msg: None)
    debug: Callable[[str], None] = field(default=lambda msg: None)
    file_log: Callable[[str], None] = field(default=lambda msg: None)
    api_log: Callable[[str, Any], None] = field(default=lambda label, data: None)
    on_refresh: Callable[[], None] = field(default=lambda: None)
    on_possibilities_changed: Callable[[], None] = field(default=lambda: None)


class AgentRunner:
    """Manages the LLM agent loop: API calls, tool dispatch, history pruning.

    Use as an async context manager to set up the MCP and OpenAI clients once,
    then call run_turn() for each user message.
    Display is delegated entirely to AgentCallbacks — no UI code here.
    """

    MAX_TOOL_CALLS = 200
    EXCLUDED_TOOLS = {"reset", "undo", "select_puzzle"}

    def __init__(self, callbacks: AgentCallbacks = None):
        self.cb = callbacks or AgentCallbacks()
        self.messages: list = [{"role": "system", "content": SYSTEM_PROMPT}]
        self._openai_client = None
        self._model = None
        self._mcp_context = None
        self._mcp_client = None
        self._all_tools: dict = {}

    async def __aenter__(self):
        self._openai_client = AsyncOpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
        self._model = os.getenv("OPENAI_MODEL_NAME")
        self._mcp_context = Client(mcp)
        self._mcp_client = await self._mcp_context.__aenter__()
        mcp_tools = await self._mcp_client.list_tools()
        self._all_tools = {
            t.name: {
                "type": "function",
                "function": {"name": t.name, "description": t.description or "", "parameters": t.inputSchema},
            }
            for t in mcp_tools if t.name not in self.EXCLUDED_TOOLS
        }
        return self

    async def __aexit__(self, *args):
        await self._mcp_context.__aexit__(*args)

    def reset(self):
        """Clear message history back to just the system prompt."""
        self.messages[:] = [{"role": "system", "content": SYSTEM_PROMPT}]

    async def run_turn(self, user_input: str) -> None:
        """Process one user message through the full tool-call loop."""
        self.messages.append({"role": "user", "content": user_input})
        self.cb.file_log(f"USER: {user_input}")

        tool_calls_total = 0
        session_tokens = 0
        session_start = datetime.now()

        while tool_calls_total < self.MAX_TOOL_CALLS:
            puzzle_incomplete = bool(puzzle.clues) and not all(c.answered for c in puzzle.clues)
            answered = sum(1 for c in puzzle.clues if c.answered)
            total = len(puzzle.clues)
            tok_str = f", {session_tokens:,} tokens" if session_tokens else ""
            self.cb.log(f"[dim]⟳ thinking... ({answered}/{total} clues, {tool_calls_total} calls{tok_str}, {len(self.messages)} msgs)[/dim]")

            openai_tools = [t for name, t in self._all_tools.items()
                            if name != "validate" or not puzzle_incomplete]
            self.cb.api_log("REQUEST", {"model": self._model, "messages": self.messages})

            try:
                response = await self._openai_client.chat.completions.create(
                    model=self._model,
                    messages=self.messages,
                    tools=openai_tools,
                    tool_choice="required" if puzzle_incomplete else "auto",
                    max_tokens=4096,
                )
            except Exception as e:
                self.cb.log(f"[bold red]API error: {e}[/bold red]")
                self.cb.file_log(f"API_ERROR: {e}")
                break

            self.cb.api_log("RESPONSE", response)
            if response.usage:
                session_tokens += response.usage.total_tokens
                self.cb.file_log(
                    f"TOKENS prompt={response.usage.prompt_tokens} "
                    f"completion={response.usage.completion_tokens} "
                    f"total={response.usage.total_tokens} session={session_tokens}"
                )

            if not response.choices:
                self.cb.log("[bold red]API returned empty choices — stopping.[/bold red]")
                break

            msg = response.choices[0].message
            msg_dict = {k: v for k, v in msg.model_dump().items()
                        if v is not None and v != [] and k not in ("refusal", "audio", "annotations", "function_call")}
            self.messages.append(msg_dict)

            reasoning = msg.content or ""
            if not reasoning:
                try:
                    reasoning = (msg.model_extra or {}).get("reasoning_content", "")
                except Exception:
                    pass
            if reasoning:
                self.cb.debug(f"[yellow]Thinking:[/yellow] {reasoning}")
                self.cb.file_log(f"REASONING: {reasoning}")

            if not msg.tool_calls:
                finish = response.choices[0].finish_reason
                self.cb.file_log(f"NO TOOL CALLS (finish_reason={finish})")
                if finish == "length":
                    self.cb.log("[bold red]Output truncated (max_tokens)[/bold red]")
                if puzzle_incomplete:
                    unanswered = [c.id for c in puzzle.clues if not c.answered]
                    self.messages.append({"role": "user", "content":
                        f"You must continue solving. {len(unanswered)} clues remain: {unanswered}. Call get_group."})
                    self.cb.log(f"[dim]nudging — {len(unanswered)} clues unanswered[/dim]")
                    continue
                break

            tool_calls_total += len(msg.tool_calls)
            first_guess_failed = False
            seen_guess = False
            any_successful_guess = False
            puzzle_complete = False
            last_group_target = None

            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                name = tc.function.name

                # Skip crossing guesses when the target clue already failed.
                if first_guess_failed and name == "guess_clue":
                    clue_id = args.get("clue_id", "")
                    result_text = json.dumps({"error": "Skipped: target guess failed."})
                    self.cb.log(f"  [dim]skipped {clue_id} (target failed)[/dim]")
                    self.cb.file_log(f"SKIP  {name} {json.dumps(args)}")
                    self.messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_text})
                    continue

                self._log_tool_call(name, args)
                self.cb.file_log(f"CALL  {name} {json.dumps(args)}")

                try:
                    result = await self._mcp_client.call_tool(name, args)
                    result_text = "\n".join(c.text for c in result.content if hasattr(c, "text")) or str(result)
                except Exception as e:
                    result_text = f"Error: {e}"
                    self.cb.log(f"  [red]Error: {e}[/red]")

                self.cb.file_log(f"RESULT {name} {result_text[:300]}")
                self._handle_tool_result(name, args, result_text,
                                         seen_guess_ref=[seen_guess],
                                         first_guess_failed_ref=[first_guess_failed])

                # Update flags from results.
                if name == "guess_clue":
                    if not seen_guess and '"error"' in result_text:
                        first_guess_failed = True
                    seen_guess = True
                    if '"ok": true' in result_text or '"ok":true' in result_text:
                        any_successful_guess = True
                if name == "solve_fragment":
                    self.cb.on_possibilities_changed()
                    try:
                        rd = json.loads(result_text)
                        if rd.get("placed"):
                            any_successful_guess = True
                        if rd.get("complete"):
                            puzzle_complete = True
                    except Exception:
                        pass
                if name == "get_group":
                    last_group_target = args.get("clue_id", "")

                self.cb.on_refresh()
                self.messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_text})

            if puzzle_complete:
                await self._handle_complete(tool_calls_total, session_tokens, session_start)
                break

            called_solve = any(tc.function.name == "solve_fragment" for tc in msg.tool_calls)

            # If get_group was called but solve_fragment was not, enforce it now.
            # This prevents the LLM from gathering multiple groups before committing.
            if last_group_target and not called_solve:
                self.messages.append({"role": "user", "content":
                    f"You retrieved the {last_group_target} group. "
                    f"You MUST call solve_fragment now with your candidates. "
                    f"Do NOT call get_group again."
                })
                self.cb.file_log(f"ENFORCED: injected solve_fragment directive for {last_group_target}")
            elif any_successful_guess or called_solve:
                # Prune after solve_fragment to keep context small.
                self._prune_history(last_group_target)
        else:
            self.cb.log(f"[bold yellow]Reached {self.MAX_TOOL_CALLS} tool calls — stopping.[/bold yellow]")
            self.cb.file_log(f"STOPPED: hit {self.MAX_TOOL_CALLS} tool call limit")

    # ── Private helpers ───────────────────────────────────────────────────────

    def _log_tool_call(self, name: str, args: dict) -> None:
        if name in ("delete_answer", "undo", "reset"):
            clue_id = args.get("clue_id", "")
            self.cb.log(f"  [red]{name}[/red]{f' {clue_id}' if clue_id else ''}")
        elif name not in ("guess_clue", "get_group", "solve_fragment"):
            self.cb.log(f"  [dim]{name}({', '.join(f'{k}={v}' for k, v in args.items())})[/dim]")

    def _handle_tool_result(self, name: str, args: dict, result_text: str, **_) -> None:
        """Log the human-readable result for each tool to the chat pane."""
        if name == "get_group":
            clue_id = args.get("clue_id", "")
            ids = [i[0] or i[1] for i in re.findall(r"'id':\s*'([^']+)'|\"id\":\s*\"([^\"]+)\"", result_text)]
            self.cb.log(f"  [dim]get_group({clue_id}) → {', '.join(ids)}[/dim]")

        elif name == "solve_fragment":
            raw_candidates = args.get("candidates", {})
            for cid, cands in raw_candidates.items():
                clue = puzzle.get_clue(cid)
                clue_hint = f" ({clue.text})" if clue else ""
                words = cands if isinstance(cands, list) else [str(cands)]
                self.cb.debug(f"[yellow]{cid}{clue_hint}:[/yellow] {', '.join(words)}")
            try:
                rd = json.loads(result_text)
                if rd.get("error"):
                    self.cb.log(f"  [red]solve_fragment: {rd['error']}[/red]")
                    self.cb.debug(f"[red]solve_fragment error: {rd['error']}[/red]")
                else:
                    for d in rd.get("replaced", []):
                        self.cb.log(f"  [yellow]↩ replaced {d['id']}[/yellow] [dim]{d['old']} → {d['new']}[/dim]")
                    for p in rd.get("placed", []):
                        clue = puzzle.get_clue(p["id"])
                        self.cb.log(f"  [green]✓ {p['id']}[/green] [dim]{clue.text if clue else ''}[/dim] → [green]{p['answer']}[/green]")
                    n_sols = rd.get("solution_count", 0)
                    placed = rd.get("placed", [])
                    self.cb.debug(f"[cyan]solve_fragment:[/cyan] {n_sols} solution(s), placed {len(placed)}: " +
                                  "  ".join(f"{p['id']}={p['answer']}" for p in placed))
                    for i, sol in enumerate(rd.get("alternatives", []), 2):
                        self.cb.debug(f"[dim]Alt {i}: {'  '.join(f'{k}={v}' for k, v in sol.items())}[/dim]")
            except Exception:
                self.cb.log(f"  [dim]solve_fragment → {result_text[:80]}[/dim]")

        elif name == "guess_clue":
            clue_id = args.get("clue_id", "")
            answer = args.get("answer", "")
            clue = puzzle.get_clue(clue_id)
            m = re.search(r"'error':\s*'([^']+)'|\"error\":\s*\"([^\"]+)\"", result_text)
            if m:
                self.cb.log(f"  [red]✗ {clue_id}[/red] [dim]{clue.text if clue else ''}[/dim] → [red]{answer}[/red] [dim]({m.group(1) or m.group(2)})[/dim]")
            else:
                self.cb.log(f"  [green]✓ {clue_id}[/green] [dim]{clue.text if clue else ''}[/dim] → [green]{answer}[/green]")

    async def _handle_complete(self, tool_calls_total: int, session_tokens: int, session_start) -> None:
        elapsed = (datetime.now() - session_start).total_seconds()
        try:
            val_result = await self._mcp_client.call_tool("validate", {})
            val_text = "\n".join(c.text for c in val_result.content if hasattr(c, "text"))
            val = json.loads(val_text)
            correct = val.get("correct", 0)
            total_clues = val.get("total", 0)
            self.cb.log(
                f"[bold green]✓ Puzzle complete![/bold green] "
                f"{correct}/{total_clues} correct  |  {tool_calls_total} calls  |  "
                f"{session_tokens:,} tokens  |  {elapsed:.0f}s"
            )
            for r in val.get("results", []):
                color = "green" if r["correct"] else "red"
                clue = puzzle.get_clue(r["id"])
                self.cb.log(f"  [{color}]{r['id']}[/{color}] [dim]{clue.text if clue else ''}[/dim]")
        except Exception as e:
            self.cb.log(f"[red]Auto-validate failed: {e}[/red]")
        self.cb.on_refresh()

    def _prune_history(self, last_group_target: str | None) -> None:
        """Reset message history to system prompt + short continuation."""
        answered = sum(1 for c in puzzle.clues if c.answered)
        total = len(puzzle.clues)
        unanswered_ids = [c.id for c in puzzle.clues if not c.answered]

        # Suggest finishing the current group before moving on.
        group_hint = ""
        if last_group_target:
            group_info = puzzle.get_group_info(last_group_target)
            unanswered_crossings = [
                e["id"] for e in (group_info or [])
                if e["id"] != last_group_target and not puzzle.get_clue(e["id"]).answered
            ]
            if unanswered_crossings:
                group_hint = f"Still unsolved in current group: {', '.join(unanswered_crossings)}. "

        content = (
            f"{answered}/{total} clues placed. {group_hint}"
            f"Remaining: {', '.join(unanswered_ids)}. "
            f"Pick one, call get_group, then solve_fragment."
        )
        self.messages[:] = [
            self.messages[0],
            {"role": "user", "content": content},
        ]
        self.cb.file_log(f"PRUNED: history reset ({answered}/{total} answered)")


if __name__ == "__main__":
    import sys
    if "--text" in sys.argv:
        import asyncio
        asyncio.run(_text_agent_loop())
    else:
        from tui_v3 import CrosswordApp
        CrosswordApp().run()
