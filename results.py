"""Reduce local development predictions to public, content-free tables."""
import csv
from pathlib import Path
import re
import statistics
from bench2 import evaluate, load_predictions
from corpus2 import make_rows, ROOT


def write(name, rows):
    with (Path("results")/name).open("w", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect():
    data=make_rows("dev")
    models=["q25","q3","q35","smol","refiner","v1","direct","targeted","direct-guard","rules","all","trained"]
    output=[]
    baseline=evaluate(data,load_predictions(ROOT/"v1-dev.json"))[1]
    for name in models:
        filename=(name+"-dev" if name!="direct-guard" else "direct-dev-guard")+".json"
        predictions=load_predictions(ROOT/filename)
        report,_=evaluate(data,predictions,baseline)
        for lang,item in report.items():
            ts=[predictions[r["id"]]["ms"] for r in data if r["language"]==lang]
            paired=item["paired"]
            output.append(dict(method=name,language=lang,n=item["n"],distance=round(item["mean"],6),
                               exact=item["exact"],changed_clean=item["changed_clean"],review=item["review"],
                               silent_alarm=item["silent_alarm"],median_ms=round(statistics.median(ts),3),
                               delta_v1=round(paired["delta"],6),lo95=round(paired["low"],6),hi95=round(paired["high"],6)))
    write("development.csv",output)
    series=[]
    for name in ["direct","targeted"]:
        log=(ROOT/(name+".log")).read_text()
        for step,loss in re.findall("^Step ([0-9]+) loss ([0-9.e+-]+)",log,flags=re.M):
            series.append(dict(method=name,step=int(step),loss=float(loss)))
    if len(series)!=18:
        raise ValueError("Both 72-step training logs are required")
    write("loss.csv",series)
    student=load_predictions(ROOT/"direct-dev.json")
    teacher=load_predictions(ROOT/"refiner-dev.json")
    for lang in ("pt-BR","en","mixed"):
        agreed=[r for r in data if r["language"]==lang and student[r["id"]]["text"]==teacher[r["id"]]["text"]]
        print(lang,len(agreed),"agreements",sum(student[r["id"]]["text"] not in r["alternatives"] for r in agreed),"wrong")


if __name__=="__main__":
    collect()
