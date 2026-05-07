"""Regenerate `agentlab_mini` fixture: 2 step pickles + summary_info.json.

Run with: python tests/fixtures/agentlab_mini/__build__.py

Step pickles use plain dicts (matching `StepInfo.__dict__` shape) so the test
suite can load them without AgentLab/BrowserGym installed.
"""

import gzip
import json
import pickle
from pathlib import Path

OUT = Path(__file__).parent

STEPS = [
    {
        "agent_info": {
            "chat_messages": {
                "messages": [
                    {"role": "system", "content": "You are an agent. Use the tools available."},
                    {
                        "role": "assistant",
                        "reasoning": "I need to click the submit button.",
                        "content": "click(bid='submit')",
                    },
                ]
            },
            "think": "I need to click the submit button.",
        },
        "obs": {
            "axtree_txt": "[1] button 'Submit'\n[2] textbox 'Name'",
            "goal_object": [{"text": "Submit the form."}],
        },
        "action": "click(bid='submit')",
    },
    {
        "agent_info": {
            "chat_messages": {
                "messages": [
                    {"role": "system", "content": "You are an agent. Use the tools available."},
                    {
                        "role": "assistant",
                        "reasoning": "Form submitted; report success.",
                        "content": "send_msg_to_user('done')",
                    },
                ]
            },
            "think": "Form submitted; report success.",
        },
        "obs": {
            "axtree_txt": "[1] text 'Form submitted'",
            "goal_object": [{"text": "Submit the form."}],
        },
        "action": "send_msg_to_user('done')",
    },
]

if __name__ == "__main__":
    for i, step in enumerate(STEPS):
        with gzip.open(OUT / f"step_{i}.pkl.gz", "wb") as f:
            pickle.dump(step, f)
    (OUT / "summary_info.json").write_text(
        json.dumps({"n_steps": len(STEPS), "cum_reward": 1, "err_msg": None})
    )
    print("wrote:", sorted(p.name for p in OUT.iterdir()))
