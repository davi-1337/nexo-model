"""Pipe one utterance at a time, preserving a model instance across lines."""

import argparse
import sys
from pathlib import Path

import torch

from .base import ROOT
from .model import Editor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=ROOT / "e4-214/selected")
    args = p.parse_args()
    torch.set_num_threads(3)
    editor = Editor(args.model)
    for line in sys.stdin:
        print(editor(line.removesuffix("\n")), flush=True)


if __name__ == "__main__":
    main()
