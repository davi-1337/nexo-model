import json
import sys
from huggingface_hub import snapshot_download

for name in sys.argv[1:] or ["q25"]:
    repo, rev = json.load(open("bases.json"))[name]
    snapshot_download(repo, revision=rev, local_dir=".local/"+name,
                      allow_patterns=["mlx-int4/*"] if name == "refiner" else ["*.json","*.jinja","*.safetensors","*.txt"], token=False)
