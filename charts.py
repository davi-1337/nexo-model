"""Render original diagrams from auditable, aggregate CSV files. Standard library only."""
import csv
import math
from pathlib import Path
from xml.sax.saxutils import escape
from xml.etree import ElementTree

ROOT=Path("results")
TEAL="#6df1ce"
GOLD="#ffc676"
INK="#edfbff"
MUTED="#a7c7d1"


def start(height,title):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="950" height="{height}" viewBox="0 0 950 {height}" role="img"><title>{escape(title)}</title>',
            f'<rect width="950" height="{height}" fill="#091923" rx="18"/>']


def text(x,y,label,size=18,fill=INK,weight=400,anchor="start"):
    return f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(str(label))}</text>'


def line(x,y,x2,y2,color="#24404c",width=1):
    return f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" stroke-width="{width}" fill="none" stroke-linecap="round"/>'


def save(parts,name):
    svg="\n".join(parts+["</svg>"])+"\n"
    ElementTree.fromstring(svg)
    (ROOT/name).write_text(svg)


def accuracy():
    rows=list(csv.DictReader((ROOT/"development.csv").open()))
    title="How often did the editor match the reference?"
    parts=start(440,title)
    parts.extend([text(34,45,title,27,INK,700),text(34,78,"90 development texts  /  17 scenario families  /  30 per language",18,MUTED)])
    labels=[("v1","Original LoRA"),("direct","Broader training"),("targeted","Targeted training"),("trained","DizFIO gate"),("all","All allowed edits")]
    for j,l in enumerate(["PT-BR","English","Mixed"]):
        parts.append(text(234+j*186,124,l,18,MUTED,700))
    parts.append(text(865,124,"Total",18,MUTED,700,"middle"))
    for i,(name,label) in enumerate(labels):
        y=160+i*49
        parts.append(text(34,y,label,18,INK,600))
        total=0
        for j,lang in enumerate(["pt-BR","en","mixed"]):
            r=next(r for r in rows if r["method"]==name and r["language"]==lang)
            n=int(r["exact"])
            total+=n
            x=234+j*186
            c=TEAL if i>=3 else "#85b9e5"
            parts.extend([line(x,y-6,x+108,y-6,"#294553",10),line(x,y-6,x+108*n/30,y-6,c,10),text(x+126,y,n,18,c,600)])
        parts.append(text(865,y,f"{total}/90",19,INK,700,"middle"))
    parts.extend([line(34,383,916,383),text(34,415,"The last two rows tie. The learned gate adds no exact matches on this split.",18,GOLD)])
    save(parts,"matches.svg")


def loss():
    title="Loss during training"
    parts=start(413,title)
    parts.extend([text(35,45,title,26,INK,700),text(35,79,"Mean assistant-token loss on the sampled update, logarithmic scale",17,MUTED)])
    rows=list(csv.DictReader((ROOT/"loss.csv").open()))
    for i in range(5):
        y=115+i*55
        parts.extend([line(110,y,900,y),text(94,y+6,format(10**(-i),".4g"),16,MUTED,400,"end")])
    for j in (1,10,20,30,40,50,60,72):
        x=110+790*(j-1)/71
        parts.append(text(x,364,j,16,MUTED,400,"middle"))
    parts.append(text(500,397,"Optimizer step",17,MUTED,400,"middle"))
    for i,(name,label,color) in enumerate([("direct","Rank 8",TEAL),("targeted","Targeted rank 16",GOLD)]):
        parts.extend([line(555+i*145,37,582+i*145,37,color,4),text(593+i*145,43,label,17,color,600)])
        points=[]
        for r in rows:
            if r["method"]!=name:
                continue
            x=110+790*(int(r["step"])-1)/71
            y=115-55*math.log10(float(r["loss"]))
            points.append((round(x,1),round(y,1)))
        for a,b in zip(points,points[1:]):
            parts.append(line(*a,*b,color,2.5))
        for x,y in points:
            parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
    save(parts,"loss.svg")


def flow():
    title="How the proposal gate edits a correction"
    parts=start(308,title)
    parts.extend([text(35,44,title,25,INK,700),text(35,83,"The invoice is $10, sorry, $12.",21,TEAL,600)])
    for j,(head,detail) in enumerate([("Find spans","$10   /   sorry   /   $12"),("Check types","Both amounts use $"),("Score the edit","Sum active weights"),("Recheck","Look for ambiguity")]):
        x=35+229*j
        parts.extend([f'<rect x="{x}" y="114" width="196" height="92" rx="10" fill="#10343c"/>',
                      text(x+13,148,head,18,INK,700),text(x+13,179,detail,16,MUTED)])
        if j<3:
            parts.extend([line(x+201,160,x+223,160,TEAL,2),line(x+218,155,x+223,160,TEAL,2),line(x+218,165,x+223,160,TEAL,2)])
    parts.extend([text(35,251,"The invoice is $12.",21,TEAL,600),text(35,282,"Unresolved corrections return the original transcript for review.",17,MUTED)])
    save(parts,"gate.svg")


if __name__=="__main__":
    accuracy()
    loss()
    flow()
