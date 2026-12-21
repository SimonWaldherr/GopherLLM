#!/usr/bin/env python3
"""Measure the same local GGUF and input tokens in llama.cpp and GopherLLM."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PREFIX = "COMPARE_JSON "
CORPUS = (
    "At dawn the observatory turned its telescope toward the mountains. "
    "A technician recorded the temperature, checked the clock, and prepared a table "
    "with the previous night's data. Each measurement included the time, the direction "
    "and a short description of the weather. The next team would use those records "
    "to plan a longer observation and compare its results against the original survey.\n"
)
TUNING_VARIABLES = (
    "GOPHERLLM_METAL_DENSE_DECODE", "GOPHERLLM_METAL_WHOLE_PREFILL",
    "GOPHERLLM_INKLING_METAL_DECODE_EXPERTS", "GOPHERLLM_NO_INKLING_RESIDENT",
    "GOPHERLLM_NO_INKLING_RESIDENT_PREFILL", "GOPHERLLM_NO_INKLING_LAYER_BATCH",
    "GOPHERLLM_NO_INKLING_MOE_BATCH", "GOPHERLLM_NO_INKLING_BATCH_CONTROL",
    "GOPHERLLM_NO_INKLING_PARALLEL_CONTROL",
    "GOPHERLLM_NO_INKLING_RESIDUAL_CONV",
    "GOPHERLLM_NO_INKLING_BATCH_FFN_CONTROL",
    "GOPHERLLM_NO_INKLING_SHARED_GROUP_GATE",
    "GOPHERLLM_NO_INKLING_PAIRED_DOWN",
    "GOPHERLLM_NO_INKLING_BATCH_RESIDUAL_CONV",
    "GOPHERLLM_NO_INKLING_GREEDY_SOFTCAP",
    "GOPHERLLM_NO_INKLING_SPLIT_ATTENTION", "GOPHERLLM_NO_INKLING_PREFILL_SPLIT_ATTENTION",
    "GOPHERLLM_INKLING_DECODE_ATTN_PARTS", "GOPHERLLM_NO_INKLING_FIXED_ATTENTION",
    "GOPHERLLM_NO_BATCH_PREFILL", "GOPHERLLM_PREFILL_CHUNK",
    "GOPHERLLM_NO_MOE_PREFILL", "GOPHERLLM_Q8_ACTIVATIONS", "GOPHERLLM_KV_F16", "GOPHERLLM_KV_I8",
    "GOPHERLLM_METAL_MATRIX", "GOPHERLLM_NO_METAL_SPLIT_K",
    "GOPHERLLM_NO_METAL_MATRIX_BLOCK_REUSE",
    "GOPHERLLM_NO_METAL_PREFILL_TAIL",
    "GOPHERLLM_NO_METAL_Q5_VECTOR",
    "GOPHERLLM_METAL_CONCURRENT_PREFILL", "GOPHERLLM_METAL_FUSED_FFN",
    "GOPHERLLM_METAL_DENSE_FUSED_ATTENTION", "GOPHERLLM_METAL_DENSE_FUSED_GATE", "GOPHERLLM_METAL_DENSE_FUSED_ROPE_KV",
    "GOPHERLLM_METAL_DENSE_ROWS_PER_GROUP", "GOPHERLLM_METAL_DENSE_CONCURRENT",
    "GOPHERLLM_METAL_DENSE_OVERLAP", "GOPHERLLM_METAL_DENSE_UNROLL",
    "GOPHERLLM_METAL_MINISTRAL_DECODE", "GOPHERLLM_METAL_QWEN3_DECODE",
    "GOPHERLLM_METAL_DENSE_Q4_WORD_HEADER", "GOPHERLLM_METAL_DENSE_Q4_SPLIT_SUM",
    "GOPHERLLM_NO_GREEDY_ARGMAX", "GOPHERLLM_QWEN_OVERLAP_INPUTS",
    "GOPHERLLM_QWEN4_CACHE_MIB", "GOPHERLLM_QWEN4_PLE_CACHE_MIB",
    "GOPHERLLM_QWEN4_PLE_READ_AT", "GOPHERLLM_QWEN4_METAL_EXPERTS",
    "GOPHERLLM_QWEN4_EXPERT_CACHE_MIB", "GOPHERLLM_QWEN4_METAL_PREFILL",
    "GOPHERLLM_QWEN4_RESIDENT", "GOPHERLLM_QWEN4_RESIDENCY",
)


def positive(value):
    try:
        n = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if not 0 < n <= 2**31 - 1:
        raise argparse.ArgumentTypeError("must be a positive 32-bit integer")
    return n


def parse_args():
    install = Path("/opt/homebrew/opt") if platform.system() == "Darwin" else Path("/usr/local")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--backend", choices=("cpu", "metal"), default="metal")
    parser.add_argument("--threads", type=positive, default=8)
    parser.add_argument("--llama-cpu-moe", action="store_true", help="keep llama.cpp expert weights on the CPU with Metal")
    parser.add_argument("--llama-moe-cache-mib", type=positive, help="GPU cache for --llama-cpu-moe in MiB")
    parser.add_argument("--autoregressive", action="store_true", help="feed each model its own greedy predictions after the prompt")
    parser.add_argument("--llama-gpu-layers", type=positive, help="limit llama.cpp Metal offload to N layers")
    parser.add_argument("--llama-no-repack", action="store_true", help="disable llama.cpp extra weight buffers")
    parser.add_argument("--prompt-tokens", type=positive, default=64)
    parser.add_argument("--decode-tokens", type=positive, default=32)
    parser.add_argument("--context", type=positive, default=256)
    parser.add_argument("--warm-repeats", type=positive, default=3)
    parser.add_argument("--readout", choices=("greedy", "logits"), default="greedy")
    parser.add_argument("--kv-format", choices=("f32", "f16"), help="request the same K/V precision in both engines")
    parser.add_argument("--llama-prefix", type=Path, default=install / "llama.cpp" if install.name == "opt" else install)
    parser.add_argument("--ggml-prefix", type=Path, default=install / "ggml" if install.name == "opt" else install)
    parser.add_argument("--go-first", action="store_true", help="run GopherLLM before llama.cpp with --ids")
    parser.add_argument("--llama-source-ref", help="revision of a custom llama.cpp library build")
    parser.add_argument("--go-binary", type=Path, help="use an already-built decoder comparison test binary")
    parser.add_argument("--go-source-ref", help="identify the source used for --go-binary")
    parser.add_argument("--output", type=Path, help="create this output directory")
    parser.add_argument("--sha256", action="store_true", help="hash checkpoint file contents after all timing")
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument("--corpus", type=Path, help="tokenize this UTF-8 file with llama.cpp")
    workload.add_argument("--ids", type=Path, help="reuse exact decimal input IDs for a single checkpoint")
    args = parser.parse_args()
    if args.backend != "metal" and (args.llama_cpu_moe or args.llama_gpu_layers):
        parser.error("llama.cpp GPU placement options require --backend metal")
    if args.llama_moe_cache_mib and not args.llama_cpu_moe:
        parser.error("--llama-moe-cache-mib requires --llama-cpu-moe")
    if args.prompt_tokens + args.decode_tokens > args.context:
        parser.error("prompt and decode must fit within --context")
    if args.warm_repeats == 2**31 - 1:
        parser.error("--warm-repeats must leave room for one warm-up")
    if args.backend == "metal" and platform.system() != "Darwin":
        parser.error("Metal requires macOS")
    if args.go_first and not args.ids:
        parser.error("--go-first requires --ids so tokenization cannot warm the model")
    if args.ids and len(args.models) != 1:
        parser.error("--ids must be paired with one checkpoint")
    if args.go_source_ref and not args.go_binary:
        parser.error("--go-source-ref requires --go-binary")
    return args


def with_host_lock():
    if platform.system() != "Darwin" or os.environ.get("GOPHERLLM_COMPARE_LOCK_HELD") == "1":
        return
    lock = """
        set -eu
        lock=/private/tmp/gllm-perf-gpu.lock
        if ! mkdir "$lock" 2>/dev/null; then
            echo "Another GPU measurement holds $lock" >&2
            exit 1
        fi
        trap 'rmdir "$lock"' EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM
        GOPHERLLM_COMPARE_LOCK_HELD=1 "$@"
    """
    os.execv("/bin/sh", ["sh", "-c", lock, "benchmark lock", sys.executable, __file__, *sys.argv[1:]])


def tool_output(command):
    try:
        return subprocess.check_output(command, cwd=REPO, stderr=subprocess.STDOUT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def host_state():
    state = {"load_average": os.getloadavg()}
    if platform.system() == "Darwin":
        thermal = tool_output([
            "/usr/bin/osascript", "-l", "JavaScript", "-e",
            'ObjC.import("Foundation"); $.NSProcessInfo.processInfo.thermalState',
        ])
        state["thermal_state"] = {
            "0": "nominal", "1": "fair", "2": "serious", "3": "critical",
        }.get(thermal)
        power = tool_output(["/usr/bin/pmset", "-g", "batt"])
        state["power_source"] = power.splitlines()[0] if power else None
    return state


def logged(command, path, env=None):
    with path.open("w", encoding="utf-8") as log:
        try:
            subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f"command failed, see {path}") from exc


def measured(command, path, env):
    # Collect high water marks for the full child lifetime, including teardown.
    # macOS accounts for clean file mappings differently in RSS and footprint.
    if sys.platform != "darwin":
        logged(command, path, env)
        return {}
    logged(["/usr/bin/time", "-l", *command], path, env)
    stats = {}
    log = path.read_text(encoding="utf-8", errors="replace")
    for key, label in (("process_peak_rss_bytes", "maximum resident set size"),
                       ("peak_footprint_bytes", "peak memory footprint")):
        match = re.search(rf"^\s*(\d+)\s+{label}$", log, re.MULTILINE)
        if match:
            stats[key] = int(match[1])
    return stats


def build(args, output):
    reference = output / "llama-decoder-compare"
    llama, ggml = args.llama_prefix.resolve(), args.ggml_prefix.resolve()
    libraries = list(dict.fromkeys([llama / "lib", ggml / "lib"]))
    logged([
        os.environ.get("CC", "cc"), "-O3", "-Wall", "-Wextra",
        *(["-x", "objective-c", "-framework", "Metal", "-framework", "Foundation"] if sys.platform == "darwin" else []),
        *(["-DCOMPARE_MOE_CACHE"] if args.llama_moe_cache_mib else []),
        "-I", llama / "include", "-I", ggml / "include", HERE / "llama-decoder-compare.c",
        *(f"-L{lib}" for lib in libraries), *(f"-Wl,-rpath,{lib}" for lib in libraries),
        "-lllama", "-lggml", "-lggml-base", "-o", reference,
    ], output / "llama-build.log")
    if args.go_binary:
        return reference, args.go_binary.resolve(strict=True)
    native = output / "gopherllm-decoder-compare.test"
    metal = args.backend == "metal"
    tags = ["-tags", "metal,benchusage" if metal else "benchusage"]
    env = dict(os.environ, CGO_ENABLED="1") if metal else None
    logged(["go", "test", *tags, "-c", "-o", native, "./internal/engine"], output / "gopherllm-build.log", env)
    return reference, native


def records(path, runs):
    with path.open(encoding="utf-8", errors="replace") as log:
        rows = [json.loads(line[len(PREFIX):]) for line in log if line.startswith(PREFIX)]
    if len(rows) != runs + 1 or rows[0].get("phase") != "setup":
        raise ValueError(f"missing setup or repetitions in {path}")
    samples = rows[1:]
    for i, sample in enumerate(samples):
        if sample.get("phase") != "sample" or sample.get("rep") != i:
            raise ValueError(f"unexpected sample order in {path}")
    return rows[0], samples


def digest(path):
    with path.open("rb") as data:
        h = hashlib.sha256()
        while block := data.read(4 * 1024 * 1024):
            h.update(block)
        return h.hexdigest()


def checkpoint_files(path):
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", path.name)
    if not match:
        return [path]
    stem, _, shard_count = match.groups()
    return [path.with_name(f"{stem}-{i:05d}-of-{shard_count}.gguf").resolve(strict=True)
            for i in range(1, int(shard_count) + 1)]


def compare(args, model, folder, reference, native, workload):
    folder.mkdir()
    ids = folder / "workload.ids"
    runs = args.warm_repeats + 1
    ref_command = [reference, model, workload, ids, str(args.prompt_tokens), str(args.decode_tokens),
                   str(args.context), str(args.threads), str(runs), args.backend]
    if args.llama_cpu_moe:
        ref_command.append("--cpu-moe")
    if args.llama_moe_cache_mib:
        ref_command.extend(["--moe-cache-mib", str(args.llama_moe_cache_mib)])
    if args.autoregressive:
        ref_command.append("--autoregressive")
    if args.llama_gpu_layers:
        ref_command.extend(["--gpu-layers", str(args.llama_gpu_layers)])
    if args.llama_no_repack:
        ref_command.append("--no-repack")
    settings = {"GOPHERLLM_COMPARE_KV_FORMAT": args.kv_format or ""}
    go_ids = args.ids.resolve(strict=True) if args.go_first else ids
    env = {
        "GOPHERLLM_COMPARE_MODEL": str(model), "GOPHERLLM_COMPARE_IDS": str(go_ids),
        "GOPHERLLM_COMPARE_METAL": "1" if args.backend == "metal" else "0",
        "GOPHERLLM_COMPARE_AUTOREGRESSIVE": "1" if args.autoregressive else "0",
        "GOPHERLLM_COMPARE_LOGITS": "1" if args.readout == "logits" else "0",
        "GOPHERLLM_COMPARE_PROMPT": str(args.prompt_tokens), "GOPHERLLM_COMPARE_DECODE": str(args.decode_tokens),
        "GOPHERLLM_COMPARE_CONTEXT": str(args.context), "GOPHERLLM_COMPARE_THREADS": str(args.threads),
        "GOPHERLLM_COMPARE_RUNS": str(runs), "GOPHERLLM_NO_METAL_WARMUP": "1",
        **settings,
    }
    go_command = [native, "-test.run", "^TestDecoderComparison$", "-test.v"]
    commands = [
        ("llama", "llama.cpp", ref_command, settings),
        ("gopherllm", "GopherLLM", go_command, env),
    ]
    if args.go_first:
        commands.reverse()
    memory, host = {}, {}
    for key, label, command, overrides in commands:
        print(f"{model.name} · {label}", flush=True)
        before = host_state()
        memory[key] = measured(command, folder / f"{key}.log", dict(os.environ, **overrides))
        host[key] = {"before": before, "after": host_state()}
    if args.go_first and ids.read_bytes().split() != go_ids.read_bytes().split():
        raise ValueError("the two engines received different token IDs")

    lhs_setup, lhs = records(folder / "llama.log", runs)
    rhs_setup, rhs = records(folder / "gopherllm.log", runs)
    expected = 1 + args.decode_tokens
    if any(len(row.get("predictions", ())) != expected for row in lhs + rhs):
        raise ValueError("engine did not report every token prediction")
    if args.kv_format and (lhs_setup["key_format"] != args.kv_format or lhs_setup["value_format"] != args.kv_format or
                           any(row["kv_format"] != args.kv_format for row in rhs)):
        raise ValueError(f"engines did not both use requested KV format {args.kv_format}")
    model_files = checkpoint_files(model)
    result = {
        "model": str(model), "model_bytes": sum(file.stat().st_size for file in model_files),
        "model_mtime_ns": max(file.stat().st_mtime_ns for file in model_files),
        "model_files": [{"path": str(file), "bytes": file.stat().st_size} for file in model_files],
        "workload_ids": str(ids), "workload_sha256": digest(ids),
        "prediction_matches_by_repetition": [sum(x == y for x, y in zip(a["predictions"], b["predictions"])) for a, b in zip(lhs, rhs)],
        "predictions_per_repetition": expected,
        "commands": {"llama": list(map(str, ref_command)), "gopherllm": list(map(str, go_command)), "gopherllm_env": env},
        "host": host,
        "run_order": [key for key, *_ in commands],
    }
    if args.autoregressive:
        # After the first different token the decoders no longer see the same inputs.
        prefixes = [
            next((i for i, (x, y) in enumerate(zip(a["predictions"], b["predictions"])) if x != y), expected)
            for a, b in zip(lhs, rhs)
        ]
        result["matching_prefix_by_repetition"] = prefixes
        if min(prefixes) < expected:
            print(f"  warning: greedy choices diverged, matching prefixes {prefixes} of {expected}", flush=True)
    for engine, setup, samples in (("llama", lhs_setup, lhs), ("gopherllm", rhs_setup, rhs)):
        warm = samples[1:]
        previous = setup
        for sample in samples:
            for key in ("major_faults", "block_input_ops", "disk_read_bytes"):
                if key in previous and key in sample:
                    sample[f"{key}_during_sample"] = sample[key] - previous[key]
            previous = sample
        result[engine] = {
            "setup": setup, "samples": samples, **memory[engine],
            "first_ttft_ns": samples[0]["prefill_ns"],
            "warm_ttft_ns": statistics.median(row["prefill_ns"] for row in warm),
            "warm_prefill_tokens_s": statistics.median(args.prompt_tokens * 1e9 / row["prefill_ns"] for row in warm),
            "warm_decode_tokens_s": statistics.median(args.decode_tokens * 1e9 / row["decode_ns"] for row in warm),
            "warm_predictions_repeat_first": all(row["predictions"] == samples[0]["predictions"] for row in warm),
        }
        if all("decode_step_p95_ns" in row for row in warm):
            result[engine]["warm_decode_step_p95_ns"] = statistics.median(row["decode_step_p95_ns"] for row in warm)
    print(f"  warm median tokens/s prefill/decode: llama.cpp {result['llama']['warm_prefill_tokens_s']:.2f}/"
          f"{result['llama']['warm_decode_tokens_s']:.2f}, GopherLLM {result['gopherllm']['warm_prefill_tokens_s']:.2f}/"
          f"{result['gopherllm']['warm_decode_tokens_s']:.2f}", flush=True)
    return result


def main(args):
    models = [p.resolve(strict=True) for p in args.models]
    if args.output:
        output = args.output.resolve()
        output.mkdir()
    else:
        output = Path(tempfile.mkdtemp(prefix="gopherllm-decoder-compare-"))
    print(f"Results: {output}", flush=True)
    reference, native = build(args, output)
    if args.ids:
        workload = "@" + str(args.ids.resolve(strict=True))
    elif args.corpus:
        workload = str(args.corpus.resolve(strict=True))
    else:
        corpus = output / "corpus.txt"
        corpus.write_text(CORPUS * max(8, (args.prompt_tokens + args.decode_tokens) // 16), encoding="utf-8")
        workload = str(corpus)

    head = tool_output(["git", "rev-parse", "HEAD"])
    report = {
        "platform": platform.platform(), "processor": tool_output(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor(),
        "go_version": tool_output(["go", "version"]), "go_build": tool_output(["go", "version", "-m", native]),
        "llama_version": tool_output([args.llama_prefix.resolve() / "bin/llama-cli", "--version"]),
        "llama_source_ref": args.llama_source_ref,
        "workspace_git_head": head, "workspace_git_status": tool_output(["git", "status", "--short"]),
        "go_source_ref": args.go_source_ref if args.go_binary else head,
        "llama_binary_sha256": digest(reference), "gopherllm_binary_sha256": digest(native),
        "backend": args.backend, "threads": args.threads, "context": args.context, "kv_format": args.kv_format,
        "prompt_tokens": args.prompt_tokens, "decode_tokens": args.decode_tokens, "warm_repeats": args.warm_repeats,
        "autoregressive": args.autoregressive,
        "readout": args.readout, "inherited_gopherllm_env": {key: os.environ[key] for key in TUNING_VARIABLES if key in os.environ},
        "models": [],
    }
    report_path = output / "report.json"

    def save():
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    save()
    for i, model in enumerate(models):
        folder = output / f"{i + 1:02d}-{model.stem}"
        report["models"].append(compare(args, model, folder, reference, native, workload))
        save()
    if args.sha256:
        for entry in report["models"]:
            for file in entry["model_files"]:
                file["sha256"] = digest(Path(file["path"]))
            if len(entry["model_files"]) == 1:
                entry["model_sha256"] = entry["model_files"][0]["sha256"]
        save()


if __name__ == "__main__":
    try:
        args = parse_args()
        with_host_lock()
        main(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
