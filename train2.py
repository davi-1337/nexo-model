"""Dizfio direct LoRA and targeted controls. Only synthetic training pairs."""
import argparse
import json
import math
import random
from lab import train, CONFIG, read, digest, ROOT, BASE


def plan(recipe):
    data = read("v2/train")
    if recipe == "targeted":
        # Rehearse a different, explicitly positive or uncertain scenario.
        # Match the number of steps by sampling within the original budget.
        risky = [r for r in data if r["category"] in {"polarity","hedge","question","condition","repetition","fragment"}]
        rng = random.Random(173)
        extra = rng.sample(risky, min(len(risky), 48))
        for r in list(extra):
            extra.append(dict(r,verbatim=r["alternatives"][0]))
        remove = set(r["id"] for r in rng.sample([r for r in data if r["category"]=="filler"],len(extra)))
        data = [r for r in data if r["id"] not in remove]+extra
    return data


def run(args):
    data = plan(args.recipe)
    args.run = "v2/"+args.name
    args.tiny = None
    args.shuffle = False
    args.steps = args.steps or math.ceil(len(data)/args.accum)
    CONFIG["lora_parameters"]["rank"] = args.rank
    out = ROOT/args.run
    out.mkdir(exist_ok=True)
    recipe = dict(vars(args),train=digest(ROOT/"v2/train.jsonl"),dev=digest(ROOT/"v2/dev.jsonl"),
                  base=digest(BASE/"model.safetensors"),config=CONFIG)
    if args.resume:
        saved=json.loads((out/"recipe.json").read_text())
        for key in recipe:
            if key not in {"resume","steps"} and recipe[key]!=saved[key]:
                raise ValueError("Resume does not match "+key)
    elif (out/"adapters.safetensors").exists():
        raise FileExistsError("Choose a new --name or resume a complete checkpoint")
    (out/"recipe.json").write_text(json.dumps(recipe,indent=2))
    train(args,loader=lambda key:list(data) if key=="train" else read("v2/"+key),
          lr=args.lr, seed=args.seed)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--recipe",choices=["direct","targeted"],default="direct")
    cli.add_argument("--name",required=True)
    cli.add_argument("--rank",type=int,default=8)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--steps",type=int)
    cli.add_argument("--accum",type=int,default=8)
    cli.add_argument("--lr",type=float,default=1e-4)
    cli.add_argument("--resume",action="store_true")
    run(cli.parse_args())
