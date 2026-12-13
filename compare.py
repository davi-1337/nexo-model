"""Paired group-level bootstrap of mean normalized edit distance."""
import json
import random
import statistics as st
import sys


def load(path):
    data = [s for s in json.load(open(path)) if s["method"] not in ("raw","rules")]
    result = {s["id"]:s for s in data}
    assert len(data)==len(result)
    return result


a,b = map(load,sys.argv[1:])
assert a.keys()==b.keys()
for lang in ["pt-BR","en","mixed"]:
    values = {}
    for k in a:
        assert (a[k]["group"],a[k]["language"]) == (b[k]["group"],b[k]["language"])
        if a[k]["language"]==lang:
            values.setdefault(a[k]["group"],[]).append(b[k]["distance"]-a[k]["distance"])
    means = [st.mean(v) for v in values.values()]
    assert len(set(map(len,values.values())))==1
    rng = random.Random(42)
    samples = sorted(st.mean(rng.choices(means,k=len(means))) for _ in range(10000))
    print(lang, len(values), "groups", *(round(x,4) for x in (st.mean(means),samples[249],samples[9749])))
