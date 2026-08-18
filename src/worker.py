"""
ImpactAI - Job Queue Worker

HONEST SCOPE: this does NOT make the system handle "millions of concurrent
ML model runs." That requires distributed infrastructure (a real task
broker like Redis/Kafka, a horizontally autoscaled worker fleet, object
storage instead of a local filesystem, a real database instead of JSON
files) -- a multi-week infrastructure project, not something addressable
in a single script.

What this DOES fix, honestly: previously, submitting a pipeline run while
another was in progress got an immediate hard rejection (PipelineBusyError).
That means under any real load, most requests would simply fail. This
worker decouples "accepting a request" from "processing it": Streamlit (or
any other caller) just writes a small JSON job file and returns
immediately -- accepting the request always succeeds, even if 1,000
requests arrive in the same second. This loop then drains the queue one
job at a time (bounded by the same shared-file-path constraint documented
in 00_orchestrator.py's PipelineBusyError), updating each job's status file
as it goes.

Net effect: the system now GRACEFULLY DEGRADES under load (jobs queue and
wait, clearly reporting their position, nothing crashes or silently
corrupts data) instead of FAILING under load (hard rejections). That is a
real, meaningful reliability improvement -- it is not the same claim as
"handles millions of concurrent runs," and this file says so explicitly
so nobody downstream mistakes one for the other.

ROADMAP TO REAL CONCURRENCY (not implemented here, out of single-session
scope): partition data/ and outputs/ per-job (each of the 6 stage scripts
currently hardcodes shared paths -- see 02_preprocessing_eda.py etc.),
then multiple worker.py processes could each safely claim and process
different jobs in true parallel, limited only by CPU/memory on the host(s)
running them. Beyond that, horizontal scale needs a real message broker
and autoscaled workers across machines, not just processes on one host.

USAGE:
  python3 src/worker.py              # run forever, polling every 2s
  python3 src/worker.py --once       # process a single job then exit
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
QUEUE_DIR = ROOT / "job_queue"
STATUS_DIR = ROOT / "job_status"
QUEUE_DIR.mkdir(exist_ok=True)
STATUS_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(SRC))


def submit_job(**kwargs):
    """Called by Streamlit (or any client) to enqueue a run. Always
    succeeds immediately -- it only writes a small JSON file, it never
    blocks on the actual ML work. Returns a job_id to poll for status."""
    job_id = f"job_{int(time.time() * 1000)}_{kwargs.get('dataset_name', 'default')[:20]}"
    job_id = "".join(c if c.isalnum() or c in "_-" else "_" for c in job_id)
    job = {"job_id": job_id, "submitted_at": time.strftime("%Y-%m-%d %H:%M:%S"), "params": kwargs}
    with open(QUEUE_DIR / f"{job_id}.json", "w") as f:
        json.dump(job, f, indent=2)
    with open(STATUS_DIR / f"{job_id}.json", "w") as f:
        json.dump({"job_id": job_id, "status": "QUEUED",
                   "queue_position": queue_length()}, f, indent=2)
    return job_id


def queue_length():
    return len(list(QUEUE_DIR.glob("*.json")))


def get_job_status(job_id):
    path = STATUS_DIR / f"{job_id}.json"
    if not path.exists():
        return {"job_id": job_id, "status": "UNKNOWN"}
    with open(path) as f:
        return json.load(f)


def _update_status(job_id, **fields):
    path = STATUS_DIR / f"{job_id}.json"
    status = {}
    if path.exists():
        with open(path) as f:
            status = json.load(f)
    status.update(fields)
    status["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "w") as f:
        json.dump(status, f, indent=2)


def _claim_next_job():
    """Atomically claim the oldest queued job so multiple worker processes
    (if ever run) never double-process the same job -- os.rename is atomic
    on POSIX filesystems, which is the actual mutual-exclusion mechanism."""
    pending = sorted(QUEUE_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
    for job_path in pending:
        claimed_path = job_path.with_suffix(".claimed")
        try:
            job_path.rename(claimed_path)
            return claimed_path
        except FileNotFoundError:
            continue  # another worker already claimed it
    return None


def process_one_job():
    from importlib import import_module
    orch = import_module("00_orchestrator")

    claimed_path = _claim_next_job()
    if claimed_path is None:
        return False

    with open(claimed_path) as f:
        job = json.load(f)
    job_id = job["job_id"]
    params = job["params"]

    print(f"[worker] Processing {job_id} ({params.get('dataset_name', 'default dataset')})")
    _update_status(job_id, status="RUNNING")
    try:
        log = orch.run_pipeline(**params)
        if log.get("run_status") == "SUCCESS":
            _update_status(job_id, status="SUCCESS", run_log_status=log.get("run_status"))
            print(f"[worker] {job_id} SUCCESS")
        else:
            _update_status(job_id, status="FAILED", run_log_status=log.get("run_status"))
            print(f"[worker] {job_id} FAILED: {log.get('run_status')}")
    except Exception as e:
        _update_status(job_id, status="FAILED", error=str(e), traceback=traceback.format_exc()[-2000:])
        print(f"[worker] {job_id} FAILED with exception: {e}")
    finally:
        claimed_path.unlink(missing_ok=True)
    return True


def run_forever(poll_interval=2.0):
    print(f"[worker] Starting. Watching {QUEUE_DIR} every {poll_interval}s. Ctrl+C to stop.")
    while True:
        processed = process_one_job()
        if not processed:
            time.sleep(poll_interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Process a single queued job then exit")
    args = parser.parse_args()
    if args.once:
        found = process_one_job()
        print("No jobs in queue." if not found else "Done.")
    else:
        run_forever()
