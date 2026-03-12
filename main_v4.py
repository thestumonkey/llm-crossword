import json
import logging
import os
import re
from enum import Enum

from dotenv import load_dotenv

from puzzle import load_puzzle, SolverPuzzle
from src.crossword.exceptions import InvalidClueError

load_dotenv()

logging.basicConfig(level=logging.DEBUG, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("crossword")

puzzle = load_puzzle("data/easy.json")


class PUZZLE_TYPE(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    CRYPTIC = "cryptic"


# ── Prompts ──────────────────────────────────────────────────────────────────

CANDIDATE_PROMPT = (
    "You are an expert crossword puzzle solver. "
    "You will be given unanswered clues with their current letter state. "
    "Underscores are unknown; known letters from crossing answers are shown in place. "
    ""
    "Return ONLY a raw JSON array — no explanation, no markdown, no code fences. "
    "Start with [ and end with ]. "
    "For EVERY clue, provide exactly 5 candidate answers: "
    '[{"id":"1A","candidates":["OEDIPUSREX","KINGLAIUS","GREEKTRAGIC","EURIPIDESW","SOPHOCLESX"]},...] '
    ""
    "Each candidate MUST: "
    "  - Be a flat uppercase string, no spaces or hyphens. "
    "  - Have EXACTLY the number of characters shown in [N letters]. "
    "    LETTER COUNTING: count each underscore and known letter — that is the total. "
    "    Example: '_ _ _ T _' = 5 letters. Before writing a candidate, count its letters aloud. "
    "    If a clue says '!! NEED EXACTLY N chars !!' your previous answer had the wrong length. "
    "  - Match every known (non-underscore) letter at its exact position. "
    "  - Be a real English word or compound. "
    "Include EVERY clue. Provide 5 genuinely different options per clue."
)

PICK_PROMPT = (
    "You are an expert crossword puzzle solver. "
    "You will be given a list of complete verified solutions for a group of crossing clues. "
    "Every solution shown is guaranteed to be self-consistent — all crossing letters match. "
    "Pick the solution number whose answers are most likely correct English words/phrases. "
    "Return ONLY a JSON object — no explanation, no markdown: "
    '{"solution": 1} '
    "Reply with the solution number only."
)


# ── State builders ────────────────────────────────────────────────────────────

def build_state(puzzle: SolverPuzzle, length_failures: set | None = None) -> str:
    """One line per unanswered clue: id, length, clue text, current letters.

    length_failures: clue IDs where the LLM gave wrong-length candidates last round.
    Those clues get an extra annotation to nudge the LLM to count more carefully.
    """
    lines = []
    for clue in puzzle.clues:
        if clue.answered:
            continue
        chars = puzzle.get_current_clue_chars(clue)
        # Spaced underscores make counting easier for the LLM
        letters = " ".join(ch or "_" for ch in chars)
        annotation = f" !! NEED EXACTLY {clue.length} chars !!" if length_failures and clue.id in length_failures else ""
        lines.append(f"{clue.id} [{clue.length} letters]{annotation}: {clue.text} → {letters}")
    return "\n".join(lines)


def build_pick_state(puzzle: SolverPuzzle, solutions: list[dict]) -> str:
    """Format verified complete solutions for the LLM to choose between."""
    lines = []
    for i, sol in enumerate(solutions, 1):
        entries = "  ".join(f"{cid}={ans}" for cid, ans in sol.items())
        lines.append(f"Solution {i}: {entries}")
    return "\n".join(lines)


# ── Parsing ───────────────────────────────────────────────────────────────────

def parse_json(text: str) -> list[dict]:
    """Extract JSON array from LLM response, tolerating markdown fences."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


# ── Filtering & constraint solving ────────────────────────────────────────────

def filter_candidates(puzzle: SolverPuzzle, clue_id: str, candidates: list[str]) -> list[str]:
    """Return candidates that pass length, bad-guess, and grid-conflict checks."""
    clue = puzzle.get_clue(clue_id)
    if clue is None:
        return []
    valid = []
    for answer in candidates:
        norm = answer.upper().replace(" ", "").replace("-", "")
        if len(norm) != clue.length:
            continue
        if norm in puzzle._bad_guesses.get(clue_id, set()):
            continue
        if puzzle.get_conflicts(clue, norm):
            continue
        valid.append(norm)
    return valid


def build_domains(puzzle: SolverPuzzle, raw: list[dict]) -> tuple[dict, set]:
    """Build per-clue candidate domains from LLM output, filtered by length/grid.

    Returns (domains, length_failures) where length_failures is the set of clue IDs
    where every candidate had the wrong length (LLM miscounted).
    """
    domains = {}
    length_failures = set()
    for item in raw:
        clue_id = item.get("id", "")
        candidates = item.get("candidates", [])
        clue = puzzle.get_clue(clue_id)
        if clue is None or clue.answered:
            continue
        # Check if ALL candidates have wrong length (pure length failure, not grid conflict)
        all_wrong_length = candidates and all(
            len(c.upper().replace(" ", "").replace("-", "")) != clue.length
            for c in candidates
        )
        if all_wrong_length:
            length_failures.add(clue_id)
        valid = filter_candidates(puzzle, clue_id, candidates)
        if valid:
            domains[clue_id] = valid
    return domains, length_failures


def ac3(puzzle: SolverPuzzle, domains: dict) -> list[str]:
    """
    Arc consistency (AC-3) over unanswered clue domains.
    Prunes candidates that cannot be consistent with any candidate in a crossing clue.
    Modifies domains in-place. Returns list of clue_ids whose domain became empty.
    """
    cell_map = puzzle._cell_map

    # Build worklist: (a_id, pos_a, b_id, pos_b) for every unanswered↔unanswered crossing
    worklist = []
    for a_id in domains:
        clue_a = puzzle.get_clue(a_id)
        if not clue_a:
            continue
        for pos_a, (row, col) in enumerate(clue_a.cells()):
            for other, pos_b in cell_map[(row, col)]:
                if other is clue_a:
                    continue
                b_id = other.id
                if b_id in domains:
                    worklist.append((a_id, pos_a, b_id, pos_b))

    changed = True
    while changed:
        changed = False
        for a_id, pos_a, b_id, pos_b in worklist:
            if a_id not in domains or b_id not in domains:
                continue
            before = len(domains[a_id])
            domains[a_id] = [
                c for c in domains[a_id]
                if any(c[pos_a] == d[pos_b] for d in domains[b_id])
            ]
            if len(domains[a_id]) < before:
                changed = True

    return [cid for cid, cands in domains.items() if not cands]


def backtrack_solve(puzzle: SolverPuzzle, domains: dict, max_solutions: int = 5) -> list[dict]:
    """Find globally consistent assignments within the given domains.

    Allows partial solutions: if no candidate is consistent for a clue, that clue is
    skipped (omitted from the assignment) so other clues can still be placed.
    Returns a list of {clue_id: answer} dicts — each entry is placed, unentered clues
    are absent (will be retried next round with more crossing letters as constraints).
    """
    clue_ids = list(domains.keys())
    solutions = []

    def bt(idx: int, assignment: dict) -> None:
        if len(solutions) >= max_solutions:
            return
        if idx == len(clue_ids):
            if assignment:  # only record non-empty partial/full solutions
                solutions.append(dict(assignment))
            return
        clue_id = clue_ids[idx]
        clue = puzzle.get_clue(clue_id)
        if clue is None or not domains.get(clue_id):
            bt(idx + 1, assignment)
            return
        placed = False
        for candidate in domains[clue_id]:
            ok = True
            for pos, (row, col) in enumerate(clue.cells()):
                for other, other_pos in puzzle._cell_map[(row, col)]:
                    if other.id in assignment:
                        if assignment[other.id][other_pos] != candidate[pos]:
                            ok = False
                            break
                if not ok:
                    break
            if ok:
                placed = True
                assignment[clue_id] = candidate
                bt(idx + 1, assignment)
                del assignment[clue_id]
        if not placed:
            # No consistent candidate — skip this clue (partial solution)
            bt(idx + 1, assignment)

    bt(0, {})
    return solutions


def find_blocker(puzzle: SolverPuzzle, clue_id: str) -> str | None:
    """Find the lowest-confidence placed clue blocking clue_id."""
    clue = puzzle.get_clue(clue_id)
    if not clue:
        return None
    blockers = set()
    for row, col in clue.cells():
        if puzzle.current_grid.cells[row][col].value:
            for other, _ in puzzle._cell_map[(row, col)]:
                if other is not clue and other.answered:
                    blockers.add(other.id)
    if not blockers:
        return None
    return min(blockers, key=lambda bid: puzzle._confidence.get(bid, 3))


# ── Placement ─────────────────────────────────────────────────────────────────

def place_selections(puzzle: SolverPuzzle, selections: list[dict]) -> tuple[list, list]:
    """Place one answer per clue. Returns (placed [(id, answer)], errors)."""
    placed, errors = [], []
    for item in selections:
        clue_id = item.get("id", "")
        answer = item.get("answer", "").upper().replace(" ", "").replace("-", "")
        clue = puzzle.get_clue(clue_id)
        if clue is None or clue.answered:
            continue
        if len(answer) != clue.length:
            errors.append(f"{clue_id}: wrong length {len(answer)}, need {clue.length}")
            continue
        try:
            puzzle.set_clue_chars(clue, list(answer))
            puzzle.set_confidence(clue, 3)
            placed.append((clue_id, answer))
        except InvalidClueError as e:
            errors.append(f"{clue_id}: {e}")
    return placed, errors


if __name__ == "__main__":
    from tui_v4 import CrosswordApp
    CrosswordApp().run()
