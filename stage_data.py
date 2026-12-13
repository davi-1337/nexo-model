"""Build only the public data delta. This command never uploads or reads user data."""
from pathlib import Path
from hashlib import sha256
import json
from huggingface_hub import DatasetCard
from corpus2 import make_rows, audit

HASHES={
    "train": "8013b489cd94474db399289aaaf34fca5c4d2a847a4b4166984628965633a8da",
    "dev": "caa9c97e69b13fa5a6c734bb47ae83d60722454b24668697f71b1ddfd0af85da",
    "bench": "c67cefc98ccf608ee01bc094eac4b4ddd1959bfa6e182e8e636544684277cea0",
}


def build(out=Path(".local/stage-v2")):
    data={k:make_rows(k) for k in HASHES}
    print("Highest cross-split ratio",audit(sum(data.values(),[])))
    for name,keys in [("NexoCorpus",["train","dev"]),("NexoBench",["bench"])]:
        folder=out/name
        if folder.is_symlink() or (folder/"v2").is_symlink():
            raise ValueError("Refuse symlinked staging")
        files={"README.md":Path("docs/"+name+"2.md").read_bytes()}
        checks=[]
        for k in keys:
            if not all(r["schema"]==2 and r["split"]==k and r["rights"]=="CC0-1.0"
                       and r["audio"] is None and not r["revisions"] for r in data[k]):
                raise ValueError("Invalid synthetic data")
            raw="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in data[k]).encode()
            if sha256(raw).hexdigest()!=HASHES[k]:
                raise ValueError("Generator changed: repeat data review before staging")
            files["v2/"+k+".jsonl"]=raw
            checks.append(HASHES[k]+"  v2/"+k+".jsonl")
        files["v2/SHA256SUMS"]=("\n".join(checks)+"\n").encode()
        if folder.exists():
            for p in folder.rglob("*"):
                if p.is_symlink() or (p.is_file() and p.relative_to(folder).as_posix() not in files):
                    raise ValueError("Unapproved file in stage")
        (folder/"v2").mkdir(parents=True,exist_ok=True)
        for path,raw in files.items():
            (folder/path).write_bytes(raw)
            print(name,path,len(raw),sha256(raw).hexdigest())
        configs=DatasetCard.load(folder/"README.md").data.to_dict()["configs"]
        if [c["config_name"] for c in configs]!=["v2","v1"] or not configs[0]["default"]:
            raise ValueError("Versioned configs must be explicit")


if __name__=="__main__":
    build()
