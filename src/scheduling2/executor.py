from __future__ import annotations

"""Non-adversarial candidate execution for the Scheduling-24 prototype."""

import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .schema import EnvironmentView

SCHEDULE_MARKER = "```schedule_json"
_MARKER_RE = re.compile(r"```schedule_json\s*(.*?)\s*```", re.DOTALL)




def _stub_wrapper() -> str:
    """Offline path: serve the injected view via a local HTTP stub (candidate uses fetch_data())."""
    return '''
import contextlib
import importlib.util
import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

instance = json.load(open("public_instance.json", encoding="utf-8"))

class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.rstrip("/").endswith("/view"):
            body = json.dumps(instance, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()
    def log_message(self, *args):
        pass

server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
port = server.server_address[1]
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ["MCIO_ENV_API"] = f"http://127.0.0.1:{port}"
os.environ["SCHEDULING_ENV_API"] = f"http://127.0.0.1:{port}"
spec = importlib.util.spec_from_file_location("candidate", "candidate.py")
module = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(module)
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        if hasattr(module, "main"):
            module.main()
        else:
            module.solve(instance)
    generated = capture.getvalue()
    print(generated, end="")
finally:
    server.shutdown()
'''


def _real_wrapper(env_api: str) -> str:
    """Real-alignment path: candidate fetch_data() hits the actual env-api service."""
    return f'''
import contextlib
import importlib.util
import io
import json
import os

os.environ["MCIO_ENV_API"] = {json.dumps(env_api)}
os.environ["SCHEDULING_ENV_API"] = {json.dumps(env_api)}
spec = importlib.util.spec_from_file_location("candidate", "candidate.py")
module = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(module)
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        if hasattr(module, "main"):
            module.main()
        else:
            instance = json.load(open("public_instance.json", encoding="utf-8"))
            module.solve(instance)
    generated = capture.getvalue()
    print(generated, end="")
except BaseException:
    raise
'''


def _classify(returncode: int, stdout: str, stderr: str, timed_out: bool) -> str:
    if timed_out:
        return "TIMEOUT"
    if returncode != 0:
        if "SyntaxError" in stderr:
            return "SYNTAX"
        if "ModuleNotFoundError" in stderr or "ImportError" in stderr:
            return "IMPORT"
        return "TRACEBACK"
    if len(_MARKER_RE.findall(stdout)) != 1:
        return "NO_OUTPUT"
    return "OK"


def execute_candidate(
    code: str,
    view: EnvironmentView,
    *,
    timeout_seconds: float = 300.0,
    output_dir: Path | None = None,
    env_api: str | None = None,
) -> dict[str, Any]:
    """Execute one candidate; the candidate fetches the environment via fetch_data().

    env_api=None -> offline stub serves the injected public view over local HTTP.
    env_api=<url> -> real-alignment path: fetch_data() hits the actual env-api service."""
    code = str(code)
    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="public-jss-candidate-") as temp:
        temp_path = Path(temp)
        (temp_path / "candidate.py").write_text(code, encoding="utf-8")
        (temp_path / "public_instance.json").write_text(
            json.dumps(view.to_dict(), ensure_ascii=False), encoding="utf-8"
        )
        wrapper = _real_wrapper(env_api) if env_api else _stub_wrapper()
        (temp_path / "run_candidate.py").write_text(wrapper, encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
        try:
            completed = subprocess.run(
                [sys.executable, "run_candidate.py"],
                cwd=temp_path,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            timed_out = False
        except subprocess.TimeoutExpired as exc:
            completed = subprocess.CompletedProcess(
                args=[],
                returncode=-9,
                stdout=exc.stdout or "",
                stderr=exc.stderr or "",
            )
            timed_out = True
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        marker_values = _MARKER_RE.findall(stdout)
        execution_class = _classify(completed.returncode, stdout, stderr, timed_out)
        schedule = None
        parse_error = ""
        if len(marker_values) == 1:
            try:
                schedule = json.loads(marker_values[0].strip())
            except json.JSONDecodeError as exc:
                parse_error = f"schedule_json malformed: {exc}"
                execution_class = "NO_OUTPUT"
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "candidate.py").write_text(code, encoding="utf-8")
            (output_dir / "stdout.txt").write_text(stdout, encoding="utf-8")
            (output_dir / "stderr.txt").write_text(stderr, encoding="utf-8")
        return {
            "execution_class": execution_class,
            "returncode": completed.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "schedule": schedule,
            "marker_count": len(marker_values),
            "parse_error": parse_error,
        }
