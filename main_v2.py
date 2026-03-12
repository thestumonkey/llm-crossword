import json
import logging
import os
from enum import Enum

from fastmcp import FastMCP, Client
from dotenv import load_dotenv
from openai import AsyncOpenAI

from puzzle import load_puzzle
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

mcp = FastMCP(name="CrosswordSolver")

@mcp.tool()
def list_clues():
    """List all clue IDs, texts and answered status. Call once at the start."""
    return [
        {"id": c.id, "clue": c.text, "answered": c.answered}
        for c in puzzle.clues
    ]


@mcp.tool()
def get_group(clue_id: str):
    """Get a clue and all crossing clues with current answer state and intersects."""
    result = puzzle.get_group_info(clue_id)
    if result is None:
        return {"error": f"Clue {clue_id} not found"}
    return result


@mcp.tool()
def guess_clue(clue_id: str, words: list[str], confidence: int = 3):
    """Place answer for a clue. words: one string per word, e.g. ['CRASH','HELMET'] for (5,6).
    confidence: 1-5 (1=uncertain, 5=certain)."""
    clue = puzzle.get_clue(clue_id)
    if clue is None:
        logger.warning("guess_clue: %s not found", clue_id)
        return {"error": f"Clue {clue_id} not found"}

    error = puzzle.validate_words(clue, words)
    if error:
        return {"error": error}

    normalized = "".join(words).upper()
    existing_str = "".join(ch or "_" for ch in puzzle.get_current_clue_chars(clue))
    conflicts = puzzle.get_conflicts(clue, normalized)
    logger.debug(
        "guess_clue %s: grid=%r  words=%r  normalized=%r  len=%d/%d  conflicts=%s",
        clue_id, existing_str, words, normalized, len(normalized), clue.length,
        conflicts or "none",
    )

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
    "You are an expert crossword puzzle solver. "
    "Solve the crossword autonomously using a group-solve strategy. "
    ""
    "Workflow: "
    "  1. Call list_clues() once to see all clue IDs, texts and lengths. "
    "  2. Pick ONE unanswered clue (prefer most-constrained / most pre-filled letters). "
    "     If a clue has 3+ entries in its 'rejected' list AND the 'answer' field has no new letters "
    "     since your last attempt, skip it and pick a different clue — come back once more crossings are filled. "
    "     Call get_group(clue_id) for that clue to get it and all crossing clues with constraints. "
    "  3. Reason over the whole group BEFORE placing any answer: "
    "     a. For each clue, think of candidate answers from the clue TEXT and meaning first. "
    "        Do not pick a word purely because it fits crossing letters — it must genuinely answer the clue. "
    "     b. LETTER COUNTING: for a clue marked (7,3) you need exactly 7 letters then exactly 3 letters. "
    "        Count every letter in each word before submitting. A (7,3) answer like ['OEDIPUS','REX'] "
    "        has 7+3=10 letters total. Verify this explicitly before calling guess_clue. "
    "     c. For every intersect [pos, other_id, other_pos], verify your_answer[pos] == other_answer[other_pos]. "
    "     d. If any pair of answers disagree at a crossing, revise BOTH words until all crossings are consistent. "
    "     e. Only once ALL answers are mutually consistent AND letter counts verified, call guess_clue. "
    "  4. Call guess_clue for EVERY unanswered clue in the group — if get_group returned 3 clues, "
    "     you MUST call guess_clue 3 times before moving on. "
    "  5. Repeat steps 2-4 for the next unanswered clue. Continue until all clues are placed. "
    "     Never delete and re-guess a crossing clue just to change one letter for another clue — "
    "     decide the target clue's answer first, then pick crossings to match. "
    ""
    "guess_clue takes 'words': a list of strings, one per word. "
    "  Single-word (7): ['ESSENCE']  Multi-word (5,6): ['CRASH','HELMET']. "
    "  The 'answer' field shows placed letters with word boundaries marked by '|', e.g. 'CR_SH|HE___T'. "
    "  Each segment between '|' markers is one word — its length is fixed by the clue's (n,n) pattern. "
    "  Your guess MUST match every non-underscore letter in each segment. "
    "  'intersects' is a list of [pos_in_this_clue, other_clue_id, pos_in_other_clue] — these positions must share the same letter. "
    "  Only guess real English words. "
    "  A clue that returned an error from guess_clue is NOT placed — only ok:true means it was accepted. "
    ""
    "If guess_clue returns a conflict error, it will name every blocking clue — "
    "delete ALL of them with delete_answer before re-solving the whole group from scratch. "
    "When choosing which conflicting clue to delete, prefer lower confidence first (confidence=1 before confidence=5). "
    "If confidences are equal, prefer the clue with the lowest 'answered_crossings' value — "
    "it has fewer dependencies on already-solved clues and is cheaper to redo. "
    "Only call validate when every clue has returned ok:true from guess_clue. "
    "Available puzzle types: easy, medium, hard, cryptic. Ask the user to select one first."
)


async def _text_agent_loop():
    """Plain-terminal agent loop — no TUI, full copy/paste support."""
    import sys
    client_openai = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL"))
    model = os.getenv("OPENAI_MODEL_NAME")

    async with Client(mcp) as client:
        mcp_tools = await client.list_tools()
        openai_tools = [
            {"type": "function", "function": {"name": t.name, "description": t.description or "", "parameters": t.inputSchema}}
            for t in mcp_tools
        ]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        print("Crossword Solver (text mode) — type your message, Ctrl-C to quit\n")

        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_input:
                continue
            messages.append({"role": "user", "content": user_input})

            tool_calls_total = 0
            while tool_calls_total < 200:
                puzzle_incomplete = bool(puzzle.clues) and not all(c.answered for c in puzzle.clues)
                try:
                    response = await client_openai.chat.completions.create(
                        model=model, messages=messages, tools=openai_tools,
                        tool_choice="required" if puzzle_incomplete else "auto",
                    )
                except Exception as e:
                    print(f"[API error] {e}", file=sys.stderr)
                    break
                msg = response.choices[0].message
                messages.append(msg)

                if not msg.tool_calls:
                    print(f"\nAssistant: {msg.content}\n")
                    break

                tool_calls_total += len(msg.tool_calls)
                for tc in msg.tool_calls:
                    args = json.loads(tc.function.arguments or "{}")
                    name = tc.function.name
                    print(f"  [{name}] {args}")
                    try:
                        result = await client.call_tool(name, args)
                        result_text = "\n".join(c.text for c in result.content if hasattr(c, "text")) or str(result)
                    except Exception as e:
                        result_text = f"Error: {e}"
                        print(f"  [error] {e}")
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_text})
            else:
                print("[Reached 200 tool calls — stopping]")


if __name__ == "__main__":
    import sys
    if "--text" in sys.argv:
        import asyncio
        asyncio.run(_text_agent_loop())
    else:
        from tui_v2 import CrosswordApp
        CrosswordApp().run()
