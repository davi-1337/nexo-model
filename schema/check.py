"""Build v1 schemas and validate structural and cross-message invariants."""
import json
from pathlib import Path

ROOT = Path(__file__).parent
text = {"type":"string"}
word = dict(text, minLength=1)
number = {"type":"integer", "minimum":0}
boolean = {"type":"boolean"}

def record(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)

def array(item, minimum=0, **kwargs):
    return dict(type="array", items=item, minItems=minimum, **kwargs)

header = dict(schema={"const":1}, session=word, revision=dict(number, minimum=1))
segment = record(id=word, ms=array(number, 2, maxItems=2), text=word)
request = record(**header, final=boolean, language={"enum":["en","pt","pt-BR","mixed","auto"]},
                 mode={"enum":["natural","structured","faithful"]},
                 segments=array(segment,1), previous=text)
repair = record(source=word, old=word, replacement=word, evidence=word)
response = record(**header, draft=word, sources=array(word,1,uniqueItems=True),
                  repairs=array(repair), review=boolean)

def check(spec, x):
    if "enum" in spec:
        assert x in spec["enum"]
    elif "const" in spec:
        assert type(x) is int and x == spec["const"]
    elif spec["type"] == "object":
        assert isinstance(x,dict) and x.keys() == spec["properties"].keys()
        for k, v in x.items():
            check(spec["properties"][k],v)
    elif spec["type"] == "array":
        assert isinstance(x,list) and spec["minItems"] <= len(x) <= spec.get("maxItems",len(x))
        for v in x:
            check(spec["items"],v)
        if spec.get("uniqueItems"):
            assert len(set(x)) == len(x)
    elif spec["type"] == "string":
        assert isinstance(x,str) and len(x.strip()) >= spec.get("minLength",0)
    elif spec["type"] == "integer":
        assert type(x) is int and x >= spec["minimum"]
    else:
        assert type(x) is bool

def validate(q, r, last=0):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    check(request,q)
    check(response,r)
    assert all(q[k] == r[k] for k in header) and q["revision"] > last
    seen, end = {}, 0
    for s in q["segments"]:
        a,b = s["ms"]
        assert end <= a < b and s["id"] not in seen
        seen[s["id"]] = s["text"]
        end = b
    assert list(seen) == r["sources"]
    for p in r["repairs"]:
        assert p["source"] in seen and p["evidence"] in seen
        assert p["old"] in seen[p["source"]] and p["replacement"] in seen[p["evidence"]]
        assert list(seen).index(p["source"]) <= list(seen).index(p["evidence"])

if __name__ == "__main__":
    import sys
    for name, definition in (("request",request),("response",response)):
        path = ROOT / (name+".json")
        if "--build" in sys.argv:
            path.write_text(json.dumps(definition,indent=2)+"\n")
        assert json.loads(path.read_text()) == definition
    q,r = json.loads((ROOT/"golden.json").read_text())
    validate(q,r)
    for obj,key,value in [(q,"schema",2),(r,"revision",0),(r,"sources",["x"]),
                          (q["segments"][0],"ms",[7,2]),(r["repairs"][0],"source","x"),
                          (r["repairs"][0],"replacement","invented")]:
        before = obj[key]
        obj[key] = value
        try:
            validate(q,r)
        except AssertionError:
            pass
        else:
            raise RuntimeError(key)
        obj[key] = before
    try:
        validate(q,r,last=q["revision"])
    except AssertionError:
        print("v1 golden and seven rejection cases passed")
    else:
        raise RuntimeError("stale revision")
