from typing import List
import datasets
import torch

from src.lm import LM
from src.tree import ContextTreeBuilder
from src.tool import ContextNavigator, ContextAgent


def main(model_name: str="Qwen/Qwen2.5-1.5B-Instruct",
         chunk_tokens_len: int=64,
         fanout: int=4,
         questions: List[str]=None):
    # Load device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    lm = LM(model_name=model_name, max_new_tokens=100, device=device)
    
    # Load dataset and create long input text
    tinystories = datasets.load_dataset("roneneldan/TinyStories", split="validation")
    long_input_text = tinystories[0]['text'] + '\n\n\n' + tinystories[1]['text'] + '\n\n\n' + tinystories[2]['text'] + '\n\n\n' + tinystories[3]['text'] + '\n\n\n' + tinystories[4]['text'] + '\n\n\n' + tinystories[5]['text'] + '\n\n\n' + tinystories[6]['text']

    # Build context tree
    builder = ContextTreeBuilder(lm=lm, chunk_tokens_len=chunk_tokens_len, fanout=fanout)
    root = builder.build_tree(long_input_text)
    
    # Create the context tree navigator tool
    navigator = ContextNavigator(root)
    
    # Create the agent, combining the LM and navigation tool
    agent = ContextAgent(lm=lm, navigator=navigator, root_id=root.node_id)
    
    for q in questions:
        print("\nUSER:", q)
        response = agent.ask(q)
        print("ASSISTANT:", response)
    
if __name__=="__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="Model name or path for the LM")
    parser.add_argument("--chunk_tokens_len", type=int, default=64, help="Number of tokens per context chunk")
    parser.add_argument("--fanout", type=int, default=4, help="Fanout for context tree")
    parser.add_argument("--questions", type=str, nargs='+', default=[
        "List every character name included in these stories"], help="List of questions to ask the agent")
    args = parser.parse_args()
    
    main(model_name=args.model_name,
         chunk_tokens_len=args.chunk_tokens_len,
         fanout=args.fanout,
         questions=args.questions)