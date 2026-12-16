"""Exercise real completion, chat formatting and KV regressions in separate processes."""
import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

# Preserve the exact free-running completion prefixes consumed by memo-parity.py.
MEMO = ("The new library was originally scheduled to open on 3 May. "
        "Delivery delays for the shelves forced a change. "
        "The committee approved 17 May as the new opening date. "
        "The library will lend 24 laptops to students.")
MEMO_TWO = ("The team initially planned a 5 July move. A storm delayed the opening. "
            "The team approved 19 July. The new site has 36 desks.")

def main():
    p = argparse.ArgumentParser()
    p.add_argument('binary')
    p.add_argument('smol')
    p.add_argument('lfm')
    args = p.parse_args()
    rows = []
    def run(model, kind, prompt, tokens, **kwargs):
        env = {k:v for k,v in os.environ.items() if not k.startswith('ML2_')}
        env.update(ML2_PROFILE="1", ML2_TRACE_IDS="1")
        env.update(kwargs)
        r = subprocess.run([args.binary, model, kind, "@stdin",str(tokens),"4","768"],
                           input=prompt.encode(), capture_output=True, env=env, timeout=180, check=True)
        log = r.stderr.decode()
        prompt_ids = json.loads(re.search(r'^prompt_ids=(.+)$', log, re.M)[1])
        row = dict(model=Path(model).name, mode=kind, settings=kwargs,
                   prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                   output=r.stdout.decode().strip(),
                   prompt_tokens=int(re.search(r'prompt_tokens: (\d+)',log)[1]),
                   generated_ids=re.findall(r'^token_id=(\d+)',log,re.M),
                   scores=re.findall(r'logits_hash: (\d+)', log))
        if (len(prompt_ids) != row["prompt_tokens"] or not prompt_ids
                or not row["generated_ids"] or len(row["scores"]) != 2):
            raise ValueError(row)
        rows.append(row)
        return row, prompt_ids
    for model in (args.smol,args.lfm):
        prompt = "List three ways to get to the park."
        _, plain_ids = run(model, "complete", prompt, 8)
        _, chat_ids = run(model, "chat", prompt, 8)
        if plain_ids == chat_ids:
            raise ValueError("chat template did not change prompt IDs")
        for repeat in (22,34):
            prompt="The board voted to approve the new policy. "*repeat+"The board voted to"
            base,_ = run(model, "complete",prompt,8,ML2_ATTN_REUSE="0")
            for settings in (dict(ML2_ATTN_REUSE="1"),dict(ML2_KV_BITS="2")):
                trial,_ = run(model, "complete",prompt,8,**settings)
                trial['exact'] = all(trial[k]==base[k] for k in ('generated_ids','output','scores'))
                trial['same_tokens'] = trial['generated_ids']==base['generated_ids']
                if (repeat == 22 or 'ML2_ATTN_REUSE' in settings) and not trial['exact']:
                    raise ValueError(trial)
    print(json.dumps(rows,indent=2))

if __name__ == "__main__":
    main()
