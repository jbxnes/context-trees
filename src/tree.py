import uuid
from dataclasses import dataclass, field
from typing import List

from src.utils import chunk_tokens
from src.lm import LM
from src.system_prompt import SUMMARIZE_LEAF, SUMMARIZE_PARENT


@dataclass
class ContextNode:
    node_id: str
    level: int
    text: str  # For leaves: raw text; for internal nodes: concatenated child summaries (kept small)
    summary: str  # One- or two-sentence summary of this node’s content
    children: List["ContextNode"] = field(default_factory=list)

    def is_leaf(self) -> bool:
        return len(self.children) == 0
    
class ContextTreeBuilder:
    def __init__(self, lm: LM, chunk_tokens_len=256, fanout=4):
        self.lm = lm
        self.tokenizer = lm.tokenizer
        self.chunk_tokens_len = chunk_tokens_len
        self.fanout = fanout

    def _summarize(self, prompt: str) -> str:
        out = self.lm.generate(prompt, temperature=0.05, top_p=0.95)
        # Get last lines after prompt to avoid echo; take the tail after ">>>"
        # Then strip possible extra chat formatting
        after = out.split("Key words:")[-1] if ">>>" in out else out

        return after.strip()

    def build_tree(self, long_text: str) -> ContextNode:
        # 1) Tokenize and create leaf chunks
        ids = self.tokenizer(long_text, return_tensors=None, add_special_tokens=False)["input_ids"]
        chunks = chunk_tokens(self.tokenizer, ids, self.chunk_tokens_len)
        leaf_nodes: List[ContextNode] = []

        for ichunk, chunk in enumerate(chunks):
            span_text = self.tokenizer.decode(chunk)
            summary = self._summarize(SUMMARIZE_LEAF.format(span=span_text))

            print("/m/m/m/m/m/m/m/m/m/m")
            print(summary)

            print("/e/e/e/e/e/e/e/e/e/")
            leaf_nodes.append(
                ContextNode(
                    node_id=f"chunk{ichunk}-level0",
                    level=0,
                    text=span_text,
                    summary=summary,
                    children=[]
                )
            )

        if not leaf_nodes:
            # Edge case: empty text
            return ContextNode(
                node_id=str(uuid.uuid4()),
                level=0,
                text="",
                summary="(empty)",
                children=[]
            )

        # 2) Bottom-up merge
        current = leaf_nodes
        level = 1
        while len(current) > 1:
            next_level: List[ContextNode] = []
            for i in range(0, len(current), self.fanout):
                group = current[i:i+self.fanout]
                child_summaries = "\n".join([f"- {c.summary}" for c in group])

                parent_summary = self._summarize(SUMMARIZE_PARENT.format(child_summaries=child_summaries))

                print("PARENTS PARENTS PARENTS")
                print(child_summaries)
                print("output")
                print(parent_summary)
                # keep parent text small: concatenation of child summaries (not full text)
                parent_text = child_summaries
                parent = ContextNode(
                    node_id=f"chunk{i}-level{level}",
                    level=level,
                    text=parent_text,
                    summary=parent_summary,
                    children=group
                )
                next_level.append(parent)
            current = next_level
            level += 1

        # 3) Single root
        root = current[0]
        return root
    
def print_tree(node, prefix="", is_last=True):
    """
    Prints a ContextNode tree with clear hierarchy using tree branches.

    Args:
        node: A ContextNode object with 'text', 'summary', and 'children'.
        prefix: Current prefix string for indentation and branches.
        is_last: Boolean indicating if this node is the last child of its parent.
    """
    # Tree branch symbols
    branch = "└── " if is_last else "├── "
    print(prefix + branch)
    print(prefix + ("    " if is_last else "│   ") + f"Level: {node.level}")
    print(prefix + ("    " if is_last else "│   ") + f"Summary: {node.summary}")

    # # Optional: print full text with indentation
    # text_lines = node.text.strip().split("\n")
    # for line in text_lines:
    #     print(prefix + ("    " if is_last else "│   ") + line)

    # Recurse for children
    child_count = len(node.children)
    for i, child in enumerate(node.children):
        print_tree(child, prefix + ("    " if is_last else "│   "), i == (child_count - 1))