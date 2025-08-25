from typing import List, Dict, Tuple

from src.utils import bow, cosine, det_json_extract
from src.lm import LM
from src.system_prompt import make_chat_prompt
from src.tree import ContextNode


class ContextNavigator:
    def __init__(self, root: ContextNode):
        self.root = root
        self.index = self._index_nodes(root)

    def _index_nodes(self, node: ContextNode) -> Dict[str, ContextNode]:
        d = {node.node_id: node}
        for c in node.children:
            d.update(self._index_nodes(c))
        return d

    def _rank_children(self, node: ContextNode, query: str):
        """Return children ranked by cosine similarity to query."""
        q = bow(query)
        scored = []
        for c in node.children:
            ref_text = (c.summary + " " + (c.text[:512] if c.is_leaf() else ""))
            score = cosine(q, bow(ref_text))
            scored.append((score, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored

    def navigate(self, node_id: str, query: str, max_depth: int = 32) -> Dict:
        """Return dict with path and top candidates at leaf."""
        node = self.index.get(node_id, self.root)
        path = [node.node_id]
        depth = 0

        while not node.is_leaf() and depth < max_depth:
            ranked = self._rank_children(node, query)
            node = ranked[0][1]  # best child
            path.append(node.node_id)
            depth += 1
            for score, c in ranked:
                print(f"score = {score}, c = {c}")

            # print(f"best = {node.summary}")

        # At leaf: collect top-2 candidates (if multiple siblings exist)
        parent = self.index[path[-2]] if len(path) > 1 else None
        if parent:
            ranked = self._rank_children(parent, query)
            top_nodes = ranked[:2]
        else:
            top_nodes = [(1.0, node)]

        for score, c in top_nodes:
          print(f"score = {score}, c = {c}")

        return {
            "path": path,
            "leaf_candidates": [
                {
                    "leaf_id": c.node_id,
                    "leaf_summary": c.summary,
                    "text": c.text,
                    "score": score,
                }
                for score, c in top_nodes if score > 0
            ]
        }

class ContextAgent:
    def __init__(self, lm: LM, navigator: ContextNavigator, root_id: str):
        self.lm = lm
        self.nav = navigator
        self.root_id = root_id
        self.history: List[Tuple[str, str]] = []

    def ask(self, question: str, max_tool_calls: int = 10) -> str:
        # 1) First response (may be a tool call)
        root_summary = self.nav.root.summary
        prompt = make_chat_prompt(root_summary, self.history, question)
        raw = self.lm.generate(prompt)
        assistant = raw.split(prompt)[-1].strip() if prompt in raw else raw.strip()

        tool_calls = 0
        while tool_calls < max_tool_calls:
            tool_json = det_json_extract(assistant)
            if not tool_json or tool_json.get("tool") != "navigate_context":
                # Final answer
                self.history.append((question, assistant))
                return assistant

            args = tool_json.get("arguments", {})
            node_id = args.get("node_id", "root")
            query = args.get("query", question)

            result = self.nav.navigate(node_id=node_id if node_id != "root" else self.root_id, query=query)

            leaf_text = str([out["text"] for out in result["leaf_candidates"]])

            # Feed tool result and ask for final answer
            tool_feedback = (
                f'Tool result (node_path={result["path"]}'
                f'<<<\n{leaf_text}\n>>>\n'
                f'Now answer the user based ONLY on the tool result.'
            )

            # Continue the "conversation": provide the tool result
            cont_prompt = (
                make_chat_prompt(root_summary, self.history + [(question, assistant),], tool_feedback)
            )
            raw2 = self.lm.generate(cont_prompt)
            assistant2 = raw2.split(cont_prompt)[-1].strip() if cont_prompt in raw2 else raw2.strip()

            print(assistant2)

            # If the model tries to call the tool again, we loop; otherwise we finish
            assistant = assistant2
            tool_calls += 1

        # Safety stop: if it keeps calling tools, just return the last message
        self.history.append((question, assistant))
        return assistant