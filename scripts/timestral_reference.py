"""Generate local reference forecasts with Mistral's Timestral implementation."""

import argparse
import json
import math
from pathlib import Path


def requests(include_long):
    history, horizon = 73, 37
    target = [4 + 0.035 * i + 0.8 * math.sin(i * math.tau / 12) for i in range(history)]
    for i in (0, 1, 21, 33, 70):
        target[i] = None
    second = [0.03 * i + 1.5 * math.cos(i * math.tau / 16) - 2 for i in range(history)]
    second[39] = None
    observed = [i != 27 for i in range(history)]
    past = [None if i % 17 == 0 else i % 9 * 0.25 - 0.5 for i in range(history)]
    known = [
        None if i in (2, 60, 75) else math.cos(i * math.tau / 12)
        for i in range(history + horizon)
    ]
    # Distinct codes that would collide if the JSON reader used float32.
    categories = [None if i % 13 == 0 else 16777216 + i % 2 for i in range(history + horizon)]
    categories[history + 5] = 900
    base = {
        "context": [target],
        "prediction_length": horizon,
        "observation_mask": [observed],
    }
    fixtures = {
        "base": base,
        "numeric": {
            **base,
            "context": [target, second],
            "observation_mask": [observed, [i != 17 for i in range(history)]],
            "past_covariates": [past],
            "known_covariates": [known],
        },
        "category": {**base, "categorical_known_covariates": [categories]},
    }
    if include_long:
        long = {**base, "prediction_length": 1025}
        fixtures["long"] = long
        fixtures["long-numeric"] = {
            **long,
            "past_covariates": [past],
            "known_covariates": [[
                None if i % 20 == 0 else math.cos(i * math.tau / 12)
                for i in range(history + long["prediction_length"])
            ]],
        }
    return fixtures


def forecast(model, request):
    # Mistral's reference API expects a batch axis before variates and time.
    inputs = {
        key: [[[math.nan if value is None else value for value in row] for row in rows]]
        for key, rows in request.items()
        if key != "prediction_length"
    }
    result = model.forecast(prediction_length=request["prediction_length"], **inputs)
    return {
        "quantile_levels": list(result.quantile_levels),
        "quantiles": result.quantiles[0].tolist(),
        "median": result.median[0].tolist(),
    }


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("size", choices=("5M", "28M", "123M", "209M"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--long", action="store_true", help="also test two forecast blocks")
    args = parser.parse_args()

    import torch
    from timestral import TimestralForecaster

    torch.set_num_threads(1)
    model = TimestralForecaster.from_pretrained(args.checkpoint, device="cpu", local_files_only=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, request in requests(args.long).items():
        write_json(args.output / f"request-{name}.json", request)
        path = args.output / f"reference-{args.size}-{name}.json"
        write_json(path, forecast(model, request))
        print(path)


if __name__ == "__main__":
    main()
