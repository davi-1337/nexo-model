"""Listen to a local reading through the original S3 base plus the A100 update."""

import argparse

import numpy as np
import soundfile as sf

from cuda_eval import ADAPTER, STRENGTH, validate
from large import network, switch, transcribe

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--language", choices=["pt", "en", "auto"], default="auto")
    args = parser.parse_args()
    wave, hz = sf.read(args.audio, dtype="float32")
    if (
        hz != 16000
        or wave.ndim != 1
        or not 0 < len(wave) <= 35 * 16000
        or not np.isfinite(wave).all()
    ):
        parser.error("Need 16 kHz mono audio, at most 35 seconds")
    validate()
    model = network(ADAPTER)
    switch(model, STRENGTH)
    print(transcribe(model, wave, args.language))
