import json
import logging
import os
from enum import Enum
from colorama import Fore, Style, init as colorama_init

colorama_init()

from fastmcp import FastMCP, Client
from dotenv import load_dotenv
from openai import AsyncOpenAI

from src.crossword.utils import load_puzzle
from src.crossword.exceptions import InvalidClueError


load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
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
    """Get the list of clues without answers."""
    clues = puzzle.without_answers().clues
    logger.debug("get_clues: %d clues", len(clues))
    return [{"id": c.id, "clue": c.text, "length": c.length, "answer": c.answer} for c in clues]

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
def guess_clue(clue_id: str, guess: str):
    """Guess the answer for a clue by its ID (e.g. '1A', '2D')."""
    clue = puzzle.get_clue(clue_id)
    if clue is None:
        logger.warning("guess_clue: %s not found", clue_id)
        return {"error": f"Clue {clue_id} not found"}
    try:
        puzzle.set_clue_chars(clue, list(guess.replace(" ", "")))
    except InvalidClueError as e:
        logger.warning("guess_clue %s %r: %s", clue_id, guess, e)
        return {"error": str(e)}
    print(f"  {Fore.BLUE}[{clue.id}] {clue.text}{Style.RESET_ALL} -> {Fore.GREEN}{guess}{Style.RESET_ALL}")
    logger.info("\n%s", puzzle)
    return {"id": clue.id, "length": clue.length, "answer": clue.answer}

@mcp.tool()
def delete_answer(clue_id: str):
    """Remove the guess for a clue by its ID (e.g. '1A', '2D')."""
    clue = puzzle.get_clue(clue_id)
    if clue is None:
        logger.warning("delete_answer: %s not found", clue_id)
        return {"error": f"Clue {clue_id} not found"}
    puzzle.delete_answer(clue)
    print(f"  {Fore.RED}[{clue.id}] deleted{Style.RESET_ALL}")
    logger.info("\n%s", puzzle)
    return {"id": clue.id, "length": clue.length, "answer": clue.answer}

@mcp.tool()
def validate():
    is_valid = puzzle.validate_all()
    logger.info("validate: %s", is_valid)
    return is_valid

@mcp.tool()
def reset():
    puzzle.reset()
    logger.info("reset:\n%s", puzzle)

@mcp.tool()
def undo():
    puzzle.undo()
    print(f"  {Fore.RED}undo{Style.RESET_ALL}")
    logger.info("\n%s", puzzle)

@mcp.tool()
def select_puzzle(puzzle_type: PUZZLE_TYPE):
    """Select a puzzle type to load."""
    global puzzle
    puzzle_file = f"data/{puzzle_type.value}.json"
    puzzle = load_puzzle(puzzle_file)
    logger.info("select_puzzle: %s\n%s", puzzle_file, puzzle)


async def main():
    openai_client = AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
    )
    model = os.getenv("OPENAI_MODEL_NAME")

    async with Client(mcp) as client:
        # Discover tools from the MCP server and convert to OpenAI format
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

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a crossword puzzle solver. "
                    "Use the available tools to get the clues and solve the crossword. "
                    "You will only ever guess words with the number of letters indicated and spaces are not allowed."
                    "when retrieving clues, you will solve the clue that has the most letters already filled in first, as that is likely to be the easiest to solve. "
                    "for unanswered clues, the answer field will contain the letters that need to be present and the gaps"
                    "if an answer doesn't seem to fit with the letters in the clue: evaluate your previous answers and use delete to remove the incorrect answer that may be blocking and try a different answer before proceeding."
                    "When the crossword is finished, use validate answers and report how many correct guesses you made vs total guesses"
                    "Always show the current state after making changes."
                    "Available puzzle types are: easy, medium, hard, cryptic. The user will Start by selecting a puzzle type to load."
                ),
            }
        ]

        print("Crossword assistant ready. Type 'quit' to exit.\n")

        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit"):
                print("Goodbye!")
                break

            messages.append({"role": "user", "content": user_input})

            # Agentic tool-call loop
            while True:
                response = await openai_client.chat.completions.create(
                    model=model,
                    messages=messages,
                    tools=openai_tools,
                    tool_choice="auto",
                )
                msg = response.choices[0].message

                # Append assistant turn (tool calls or final reply)
                messages.append(msg)

                if not msg.tool_calls:
                    print(f"\nAssistant: {msg.content}\n")
                    break

                # Execute each tool call and feed results back
                for tc in msg.tool_calls:
                    args = json.loads(tc.function.arguments or "{}")
                    print(f"  [tool] {tc.function.name}({args})")
                    try:
                        result = await client.call_tool(tc.function.name, args)
                        result_text = str(result)
                    except Exception as e:
                        result_text = f"Error: {e}"

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result_text,
                    })


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())