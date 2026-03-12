"""
SolverPuzzle — extends CrosswordPuzzle with solver-specific functionality.

All additions/overrides to the base library live here:
  - SolverClue: adds `id` property (e.g. '1A', '2D') to base Clue
  - SolverPuzzle.set_clue_chars: adds conflict detection (no silent overwrites of crossing letters)
  - SolverPuzzle.delete_answer: preserves cells shared with other answered clues
  - SolverPuzzle.get_clue: ID-based clue lookup
  - SolverPuzzle._cell_map: fast (row,col) -> [(clue, pos)] index
  - SolverPuzzle.get_puzzle_info: single-pass clue state + intersects for the LLM
  - SolverPuzzle.without_answers: copy with correct answers hidden
"""
import re
from typing import List, Optional

from pydantic import Field, PrivateAttr, computed_field

from src.crossword.crossword import CrosswordPuzzle
from src.crossword.types import Clue, Direction
from src.crossword.exceptions import InvalidClueError
from src.crossword.utils import load_puzzle as _load_base


class SolverClue(Clue):
    @computed_field
    @property
    def id(self) -> str:
        return f"{self.number}{'A' if self.direction == Direction.ACROSS else 'D'}"


class SolverPuzzle(CrosswordPuzzle):
    clues: List[SolverClue] = Field(default_factory=list)
    _bad_guesses: dict = PrivateAttr(default_factory=dict)    # clue_id -> set[str] (placed then deleted)
    _rejected_words: dict = PrivateAttr(default_factory=dict)  # clue_id -> {word: count} (failed validation)
    _confidence: dict = PrivateAttr(default_factory=dict)      # clue_id -> int 1-5

    # ------------------------------------------------------------------
    # Overrides
    # ------------------------------------------------------------------

    def set_clue_chars(self, clue: SolverClue, chars: List[str]) -> None:
        """Write chars, but reject guesses that conflict with crossing letters."""
        if len(chars) != clue.length:
            raise InvalidClueError(f"Expected {clue.length} characters, got {len(chars)}")
        chars = [c.upper() for c in chars]
        cell_map = self._cell_map
        conflicts = []
        for pos, ((row, col), char) in enumerate(zip(clue.cells(), chars)):
            existing = self.current_grid.cells[row][col].value
            if existing and existing != char:
                blocker = next(
                    (other.id for other, _ in cell_map[(row, col)] if other is not clue),
                    "unknown"
                )
                conflicts.append(f"pos {pos}: grid='{existing}' (from {blocker}) guess='{char}'")
        if conflicts:
            blockers = sorted({
                next((other.id for other, _ in cell_map[(row, col)] if other is not clue), "unknown")
                for row, col in clue.cells()
                if self.current_grid.cells[row][col].value and
                   self.current_grid.cells[row][col].value != chars[clue.cells().index((row, col))]
            })
            raise InvalidClueError(
                f"Conflicts: {'; '.join(conflicts)}. "
                f"Call filter_candidates again for this clue — the grid now shows blocking letters. "
                f"Only delete {', '.join(blockers)} if filter returns no valid candidates."
            )
        super().set_clue_chars(clue, chars)

    def set_confidence(self, clue: SolverClue, confidence: int) -> None:
        self._confidence[clue.id] = max(1, min(5, confidence))

    def delete_answer(self, clue: SolverClue, blacklist: bool = True) -> None:
        """Clear a clue's cells, preserving any cell shared with another answered clue.

        blacklist=False: skip adding to _bad_guesses (use when deleting due to grid conflict,
        not because the answer itself was wrong).
        """
        if not clue.answered:
            raise InvalidClueError(f"{clue.id} has no answer to delete")
        current = "".join(ch or "" for ch in self.get_current_clue_chars(clue))
        if blacklist and len(current) == clue.length:
            self._bad_guesses.setdefault(clue.id, set()).add(current)
        self._confidence.pop(clue.id, None)
        protected = {
            (row, col)
            for other in self.clues
            if other is not clue and other.answered
            for row, col in other.cells()
        }
        new_grid = self.current_grid.model_copy(deep=True)
        for row, col in clue.cells():
            if (row, col) not in protected:
                new_grid.cells[row][col].value = None
        self.grid_history.append(new_grid)
        clue.answered = False
        self.clue_history.append(self.clues.index(clue))

    # ------------------------------------------------------------------
    # New methods
    # ------------------------------------------------------------------

    def get_clue(self, clue_id: str) -> Optional[SolverClue]:
        """Look up a clue by its ID (e.g. '1A', '2D')."""
        return next((c for c in self.clues if c.id == clue_id.upper()), None)

    @property
    def _cell_map(self) -> dict:
        """Build a (row, col) -> [(clue, pos)] index for intersection queries."""
        cell_map: dict = {}
        for clue in self.clues:
            for pos, (row, col) in enumerate(clue.cells()):
                cell_map.setdefault((row, col), []).append((clue, pos))
        return cell_map

    def _answer_str(self, clue: "SolverClue") -> str:
        """Build answer string with '|' word-boundary markers from the clue's (n,n) pattern."""
        chars = self.get_current_clue_chars(clue)
        m = re.search(r"\((\d+(?:,\d+)*)\)", clue.text)
        if not m or "," not in m.group(1):
            return "".join(ch or "_" for ch in chars)
        lengths = [int(x) for x in m.group(1).split(",")]
        segments, pos = [], 0
        for length in lengths:
            segments.append("".join(ch or "_" for ch in chars[pos:pos + length]))
            pos += length
        return " ".join(segments)

    def get_puzzle_info(self) -> list:
        """Return all clues with current answer state and intersects."""
        cell_map = self._cell_map
        result = []
        for clue in self.clues:
            intersects = [
                [pos, other.id, other_pos]
                for pos, (row, col) in enumerate(clue.cells())
                for other, other_pos in cell_map[(row, col)]
                if other is not clue
            ]
            result.append({
                "id": clue.id,
                "clue": clue.text,
                "answer": self._answer_str(clue),
                "intersects": intersects,
            })
        return result

    def get_group_info(self, clue_id: str) -> Optional[list]:
        """Return focused puzzle info for a clue and all clues that cross it.

        Uses _cell_map rather than get_clues_overlapping_with_cell (which has
        a bug in the base class — it checks int in List[Tuple], always False).
        """
        target = self.get_clue(clue_id)
        if target is None:
            return None
        cell_map = self._cell_map
        # Collect clue objects that share at least one cell with the target
        group: dict = {target.id: target}
        for row, col in target.cells():
            for other, _ in cell_map[(row, col)]:
                group[other.id] = other

        result = []
        for clue in group.values():
            intersects = [
                [pos, other.id, other_pos]
                for pos, (row, col) in enumerate(clue.cells())
                for other, other_pos in cell_map[(row, col)]
                if other is not clue and other.id in group
            ]
            answered_crossings = len({
                other.id
                for pos, (row, col) in enumerate(clue.cells())
                for other, _ in cell_map[(row, col)]
                if other is not clue and other.answered
            })
            entry = {
                "id": clue.id,
                "clue": clue.text,
                "length": clue.length,
                "answer": self._answer_str(clue),
                "intersects": intersects,
                "answered_crossings": answered_crossings,
            }
            if clue.answered and clue.id in self._confidence:
                entry["confidence"] = self._confidence[clue.id]
            rejected = list(self._rejected_words.get(clue.id, {}).keys())
            if rejected:
                entry["rejected"] = rejected
            result.append(entry)
        return result

    def validate_words(self, clue: "SolverClue", words: list) -> Optional[str]:
        """Validate word count and letter counts against the clue's length pattern.
        Returns an error string, or None if valid."""
        normalized = "".join(words).upper()

        # Check repeat validation failures first — escalate message
        rejected = self._rejected_words.get(clue.id, {})
        if normalized in rejected:
            count = rejected[normalized]
            self._rejected_words[clue.id][normalized] = count + 1
            return (
                f"'{normalized}' has been rejected {count} time(s) for {clue.id} — "
                f"do NOT try it again. It has {len(normalized)} letters but {clue.id} needs "
                f"{clue.length}. Choose a completely different word."
            )

        m = re.search(r"\((\d+(?:,\d+)*)\)", clue.text)
        if m:
            expected = [int(x) for x in m.group(1).split(",")]
            if len(words) != len(expected):
                error = f"Expected {len(expected)} words {expected}, got {len(words)}"
                self._rejected_words.setdefault(clue.id, {})[normalized] = 1
                return error
            mismatches = [
                f"word {i+1} has {len(w)} letters, expected {e}"
                for i, (w, e) in enumerate(zip(words, expected)) if len(w) != e
            ]
            if mismatches:
                error = "Word length mismatch: " + "; ".join(mismatches)
                self._rejected_words.setdefault(clue.id, {})[normalized] = 1
                return error

        if normalized in self._bad_guesses.get(clue.id, set()):
            return f"'{normalized}' was already placed and deleted for {clue.id} — choose a different answer"
        return None

    def reset(self) -> None:
        self._bad_guesses.clear()
        self._rejected_words.clear()
        self._confidence.clear()
        super().reset()

    def get_conflicts(self, clue: "SolverClue", normalized: str) -> list:
        """Return descriptions of cells where normalized conflicts with the current grid."""
        existing = self.get_current_clue_chars(clue)
        return [
            f"[{i}] grid='{existing[i]}' guess='{normalized[i]}'"
            for i in range(min(len(existing), len(normalized)))
            if existing[i] and existing[i] != normalized[i]
        ]

    def without_answers(self) -> "SolverPuzzle":
        """Return a copy with correct answers hidden; current grid chars shown instead."""
        clues_copy = [
            clue.model_copy(update={"answer": "".join(c or "_" for c in self.get_current_clue_chars(clue))})
            for clue in self.clues
        ]
        return self.model_copy(update={"clues": clues_copy})


def load_puzzle(file_path: str) -> SolverPuzzle:
    """Load a puzzle file and return a SolverPuzzle instance."""
    base = _load_base(file_path)
    return SolverPuzzle.model_validate(base.model_dump())
