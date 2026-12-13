"""CLI entrypoint for running the marketing campaign planning agent."""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
_PARENT_ROOT = CODE_DIR.parent
REPO_ROOT = _PARENT_ROOT if (_PARENT_ROOT / "dataset").exists() else Path.cwd()
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignAgent  # noqa: E402
from csv_writer import write_output_csv  # noqa: E402
from data_layer import DatasetStore, load_requests  # noqa: E402
from media_cache import MediaCache  # noqa: E402


def _load_checkpoint(ckpt_path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if not ckpt_path.exists():
        return done
    with ckpt_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done[row["case_id"]] = row
    return done


def _precache_media(store: DatasetStore, media_cache: MediaCache) -> None:
    from google import genai

    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise ValueError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable.")
    client = genai.Client(api_key=key)
    rows = store._query("ads", "SELECT DISTINCT media_path FROM ads WHERE media_path != '' ORDER BY media_path")
    paths = [r["media_path"] for r in rows]
    print(f"Found {len(paths)} media paths in ads.sqlite.")
    for idx, mpath in enumerate(paths, 1):
        if media_cache.get(mpath) is not None:
            continue
        print(f"[{idx}/{len(paths)}] Inspecting {mpath}...")
        media_cache.inspect_and_cache(mpath, client, model="gemini-3.5-flash-lite")
    print("Media pre-caching complete.")


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    load_dotenv(CODE_DIR / ".env")

    parser = argparse.ArgumentParser(description="Run HackerRank Orchestrate Dec 2026 Campaign Agent")
    parser.add_argument("--sample", action="store_true", help="Run on sample_marketing_requests.csv instead of full 500")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of requests to run")
    parser.add_argument("--cases", type=str, default="", help="Comma-separated list of case_ids to force rerun")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent worker threads (default: 2)")
    parser.add_argument("--dataset", type=Path, default=None, help="Optional path to dataset directory")
    parser.add_argument("--output", type=Path, default=None, help="Optional output CSV path")
    parser.add_argument("--precache-media", action="store_true", help="Pre-cache all media files and exit")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint and rerun all cases")
    args = parser.parse_args()

    dataset_dir = args.dataset or (REPO_ROOT / "dataset")
    store = DatasetStore(dataset_dir)
    media_cache = MediaCache(CODE_DIR / "media_cache.json", dataset_dir)

    try:
        if args.precache_media:
            _precache_media(store, media_cache)
            return

        req_csv = (
            dataset_dir / "sample_marketing_requests.csv"
            if args.sample
            else dataset_dir / "marketing_requests.csv"
        )
        out_csv = args.output or (
            CODE_DIR / ".cache" / "sample_output_gen.csv"
            if args.sample
            else REPO_ROOT / "output.csv"
        )
        ckpt_path = CODE_DIR / ".cache" / ("ckpt_sample.jsonl" if args.sample else "ckpt_full.jsonl")
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

        requests = load_requests(req_csv)
        run_requests = requests[: args.limit] if args.limit > 0 else requests

        completed = {} if args.no_resume else _load_checkpoint(ckpt_path)
        force_ids = {c.strip() for c in args.cases.split(",") if c.strip()}
        for fid in force_ids:
            completed.pop(fid, None)

        pending = [r for r in run_requests if r.case_id not in completed]
        print(f"Total requests: {len(run_requests)} | Already cached: {len(run_requests) - len(pending)} | To run: {len(pending)}")

        agent = CampaignAgent(store=store, media_cache=media_cache, traces_dir=CODE_DIR / "traces")

        if pending:
            with ckpt_path.open("a", encoding="utf-8") as ckpt_file:
                with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                    fut_map = {pool.submit(agent.solve_case, req): req for req in pending}
                    for i, fut in enumerate(as_completed(fut_map), 1):
                        req = fut_map[fut]
                        plan = fut.result()
                        completed[req.case_id] = plan
                        ckpt_file.write(json.dumps(plan, separators=(",", ":"), ensure_ascii=False) + "\n")
                        ckpt_file.flush()
                        if i % 10 == 0 or i == len(pending):
                            print(f"Progress: {i}/{len(pending)} completed")

            # Compact checkpoint cleanly in request order so forced reruns replace earlier entries
            with ckpt_path.open("w", encoding="utf-8") as ckpt_file:
                for req in requests:
                    if req.case_id in completed:
                        ckpt_file.write(json.dumps(completed[req.case_id], separators=(",", ":"), ensure_ascii=False) + "\n")

        ordered_plans = [completed[r.case_id] for r in run_requests]
        write_output_csv(ordered_plans, out_csv)
        summary = agent.save_usage_summary(len(requests))
        print(f"Wrote {len(ordered_plans)} rows to {out_csv}")
        print(f"Usage summary: {json.dumps(summary)}")
    finally:
        store.close()


if __name__ == "__main__":
    main()
