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
def get_clues():
    """Get all clues with current answer state and intersects."""
    return puzzle.get_puzzle_info()

# @mcp.tool()
# def get_clue(clue_id: str):
#     """Get a specific clue by its ID (e.g. '1A', '2D')."""
#     clue = next((c for c in puzzle.without_answers().clues if c.id == clue_id.upper()), None)
#     if clue is None:
#         logger.warning("get_clue: %s not found", clue_id)
#         return {"error": f"Clue {clue_id} not found"}
#     logger.debug("get_clue: %s", clue)
#     return clue.model_dump()



@mcp.tool()
def guess_clue(clue_id: str, words: list[str], confidence: int = 3):
    """Submit answer words for a clue by its ID (e.g. '1A', '2D').
    'words' is a list of strings, one per word.
    Single-word (7):   ['ESSENCE']
    Multi-word (5,6):  ['CRASH', 'HELMET']
    Each word's length must match the corresponding value in the clue's (n,n) pattern.
    'confidence' is your certainty 1-5 (1=guess, 3=likely, 5=certain)."""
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
    """Remove the guess for a clue by its ID (e.g. '1A', '2D')."""
    clue = puzzle.get_clue(clue_id)
    if clue is None:
        logger.warning("delete_answer: %s not found", clue_id)
        return {"error": f"Clue {clue_id} not found"}
    try:
        puzzle.delete_answer(clue)
    except InvalidClueError as e:
        return {"error": str(e)}
    return {"id": clue.id, "length": clue.length, "answer": "_" * clue.length}




@mcp.tool()
def validate():
    """Check current answers. Returns per-clue correct/incorrect and a count of unanswered clues."""
    unanswered = [c.id for c in puzzle.clues if not c.answered]
    results = [
        {"id": c.id, "correct": puzzle.validate_clue_chars(c)}
        for c in puzzle.clues if c.answered
    ]
    return {
        "results": results,
        "correct": sum(1 for r in results if r["correct"]),
        "total_answered": len(results),
        "unanswered": unanswered,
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
    """Select a puzzle type to load."""
    global puzzle
    puzzle = load_puzzle(f"data/{puzzle_type.value}.json")


SYSTEM_PROMPT = (
    "You are an expert crossword puzzle solver. "
    "Use the available tools to solve the crossword autonomously. "
    "guess_clue takes 'words': a list of strings, one per word. "
    "  Single-word: ['ESSENCE']. Multi-word (5,6): ['CRASH','HELMET']. "
    "  The server validates each word's length against word_lengths — wrong splits are rejected. "
    "The 'answer' field shows placed letters as a character array (e.g. [null,'S',null,'E','N',null,'E']). "
    "  Your guess MUST match every pre-filled letter. Only guess real English words. "
    "Strategy: "
    "  1. Start with clues that have the most pre-filled letters. "
    "  2. If a clue has no pre-filled letters and many possible answers, skip it and solve crossing clues first. "
    "  3. If you have tried a clue twice without success, move on — do not guess the same word repeatedly. "
    "  4. A wrong crossing answer may make a clue unsolvable. Use delete_answer to remove a wrong crossing clue, then re-solve both. "
    "Only call validate when ALL clues are answered. "
    "Do not overwrite a crossing letter — use delete_answer on the crossing clue first if needed. "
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
        from tui import CrosswordApp
        CrosswordApp().run()
