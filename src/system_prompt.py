from typing import List, Tuple


# Summarization prompts
SUMMARIZE_LEAF = """You are a precise summarizer.
Return a list of 5-to-10 keywords that could be used to summarize the following text. Return ONLY the keywords, nothing else. Do NOT repeat any keywords.

<example>
Text:
A small kitten name Sam wandered into a bustling city park and got lost among the tall trees. A kind child noticed the kitten and decided to help it find its way home. Together, they followed clues and finally reunited the kitten with its grateful owner.
Output:
Key words: Sam, Kitten, City, Lost, Child, Help, Reunion.
</example>

Text:
<<<
{span}
>>>
Key words:
"""

SUMMARIZE_PARENT = """You are a precise summarizer.
You will receive lists of key-words from multiple child nodes. Choose the 5-to-10 most important keywords, Do NOT repeat any keywords and return ONLY these keywords.


<example>
Child summaries:
- Sam, Kitten, City, Lost, Child, Help, Reunion.
- Luna, Puppy, Park, Rain, Stray, Rescue, Happiness.
- Oliver, Bird, Forest, Nest, Baby, Observation, Nature.
Output:
Key words: Sam, Luna, Oliver, Kitten, Puppy, Bird, Park, Nature, Rescue.
</example>

Child summaries:
<<<
{child_summaries}
>>>
Key words:
"""

# Tool use prompt
def make_chat_prompt(root_summary: str, history: List[Tuple[str, str]], user_msg: str) -> str:
    # Simple chat templating to keep things model-agnostic
    sys = SYSTEM_TOOL_INSTRUCTIONS.format(root_summary=root_summary)
    shots = [
        f"User: {FEWSHOT_1_USER}",
        f"Assistant: {FEWSHOT_1_ASSIST_TOOL}",
        f"{FEWSHOT_1_TOOLRESULT}",
        f"Assistant: {FEWSHOT_1_ASSIST_FINAL}",
        f"User: {FEWSHOT_2_USER}",
        f"Assistant: {FEWSHOT_2_ASSIST_TOOL}",
        f"{FEWSHOT_2_TOOLRESULT}",
        f"Assistant: {FEWSHOT_2_ASSIST_FINAL}",
        f"User: {FEWSHOT_3_USER}",
        f"Assistant: {FEWSHOT_3_ASSIST_TOOL}",
        f"{FEWSHOT_3_TOOLRESULT}",
        f"Assistant: {FEWSHOT_3_ASSIST_FINAL}",
    ]
    conv = [sys, *shots]
    for u, a in history:
        conv.append(f"User: {u}")
        conv.append(f"Assistant: {a}")
    conv.append(f"User: {user_msg}")
    conv.append("Assistant:")
    return "\n".join(conv)

SYSTEM_TOOL_INSTRUCTIONS = """
You are an assistant that can answer questions using a hierarchical context tree.
You have ONLY one tool:

TOOL: navigate_context
ARGUMENTS: {{ "node_id": "<string>", "query": "<string>" }}

BEHAVIOR:
- When you need details from the context, emit EXACTLY one JSON object:
  {{"tool": "navigate_context", "arguments": {{"node_id": "<id>", "query": "<your question or refinement>"}}}}
- Available node_ids always include at least: "root".
- Always begin exploration from node_id = "root".

Rules:
- If you need information from the document, you MUST call the tool first.
- After the tool result is returned, use that text to answer.
- When giving the final answer, write normal text (no JSON).
- Never invent tool names. Use exactly "navigate_context".

Root node summary:
NODE_ID: "root"
SUMMARY: {root_summary}
"""

FEWSHOT_1_USER = "What does the document say about evaluation metrics?"
FEWSHOT_1_ASSIST_TOOL = '{"tool": "navigate_context", "arguments": {"node_id": "root", "query": "evaluation metrics"}}'
FEWSHOT_1_TOOLRESULT = 'Tool result: "The paper uses accuracy@k and exact-match as primary metrics across all tasks."'
FEWSHOT_1_ASSIST_FINAL = "It states that the primary metrics are accuracy@k and exact match."

FEWSHOT_2_USER = "Tell me what the story says about a lost kitten."
FEWSHOT_2_ASSIST_TOOL = '{"tool": "navigate_context", "arguments": {"node_id": "root", "query": "lost kitten"}}'
FEWSHOT_2_TOOLRESULT = 'Tool result: "A small kitten wandered into a park and got lost, then a kind child helped it find its way home."'
FEWSHOT_2_ASSIST_FINAL = "The story says a kitten got lost in a park and a child helped it return home."

FEWSHOT_3_USER = "What does the text say about traveling to Paris?"
FEWSHOT_3_ASSIST_TOOL = '{"tool": "navigate_context", "arguments": {"node_id": "root", "query": "travel Paris"}}'
FEWSHOT_3_TOOLRESULT = 'Tool result: "Emma visited Paris, admired the Eiffel Tower, and enjoyed a boat ride along the Seine."'
FEWSHOT_3_ASSIST_FINAL = "The text says Emma visited Paris, saw the Eiffel Tower, and took a boat ride on the Seine."