"""Host-side lifecycle for the offline first-frame renderer."""
import asyncio
import json
import os
import re
import subprocess
import tempfile
import uuid
from io import BytesIO
from pathlib import Path

from PIL import Image

PINNED_IMAGE = "sha256:8de52a3d73fa28ec65d1a680d19a941544aa4fe216308f3d23a5104468916e76"
IMAGE_ID = re.compile(r"sha256:[a-f0-9]{64}")
SOURCE_PATH = Path(__file__).resolve().parents[1] / "runtime/p5js/render.py"
DOCKER_TIMEOUT = 15
RENDER_TIMEOUT = 60
MAX_SOURCE = 65536
MAX_PNG = 8 * 1024 * 1024
SKETCH_LINE = re.compile(r"https://artsy\.invalid/sketch\.js:(\d+)(?::\d+)?")
CONTROL = """function setup() { createCanvas(1920, 1200); }
function draw() { background(245); noStroke(); fill(0); rect(40, 40, 120, 120); }
"""


class SketchFailure(ValueError):
    def __init__(self, kind: str, detail: str, stack: str = ""):
        super().__init__(detail)
        self.kind = kind
        self.stack = stack
        location = SKETCH_LINE.search(stack)
        self.sketch_line = int(location[1]) if location else None


class _WorkerFailure(RuntimeError):
    pass


def prepare_renderer_image(base_image: str = PINNED_IMAGE) -> str:
    """Build a local-only overlay and return the resulting immutable image ID."""
    if base_image != PINNED_IMAGE:
        raise ValueError(f"Expected renderer base image {PINNED_IMAGE}")

    def docker(*args, **kwargs):
        try:
            return subprocess.run(
                ("docker", *args), check=True, capture_output=True, text=True, **kwargs,
            ).stdout.strip()
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Docker {args[0]} failed: {exc.stderr.strip()}") from exc
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Docker {args[0]} failed: {exc}") from exc

    if docker("image", "inspect", "--format", "{{.Id}}", base_image,
              timeout=DOCKER_TIMEOUT) != base_image:
        raise RuntimeError("Docker resolved the renderer base image to an unexpected ID")
    # The legacy builder resolves FROM against locally tagged images and never
    # needs registry access for this COPY-only build.
    base_tag = f"artsy-p5js-local-base:{base_image.removeprefix('sha256:')}"
    docker("tag", base_image, base_tag, timeout=DOCKER_TIMEOUT)
    with tempfile.TemporaryDirectory(prefix="artsy-p5js-build-") as directory:
        context = Path(directory)
        staged_renderer = context / "render.py"
        staged_renderer.write_bytes(SOURCE_PATH.read_bytes())
        staged_renderer.chmod(0o644)
        (context / "Dockerfile").write_text(
            f"FROM {base_tag}\nCOPY render.py /opt/artsy/render.py\n", encoding="utf-8",
        )
        image = docker(
            "build", "--pull=false", "--network", "none", "--quiet", directory,
            timeout=120, env={**os.environ, "DOCKER_BUILDKIT": "0"},
        )
    if not IMAGE_ID.fullmatch(image):
        raise RuntimeError(f"Docker did not return a renderer image ID: {image}")
    return image


async def _docker(*args: str, timeout: int = DOCKER_TIMEOUT) -> bytes:
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker", *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise _WorkerFailure(f"Could not start Docker: {exc}") from exc
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout)
    except (asyncio.CancelledError, TimeoutError) as exc:
        if proc.returncode is None:
            proc.kill()
        await proc.wait()
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise _WorkerFailure(f"Docker {args[0]} exceeded {timeout} seconds") from exc
    if proc.returncode:
        detail = stderr.decode(errors="replace").strip()[:2048]
        raise _WorkerFailure(f"Docker {args[0]} exited {proc.returncode}: {detail}")
    return stdout


def _events(stderr: bytes) -> list[dict]:
    events = []
    for line in stderr.decode(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


async def _run(source: bytes, seed: int, image: str) -> bytes:
    name = f"artsy-p5js-{uuid.uuid4().hex}"
    await _docker(
        "create", "--name", name, "-i", "--pull", "never", "--network", "none",
        "--memory", "1g", "--cpus", "1", "--pids-limit", "256", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--shm-size", "256m",
        "--entrypoint", "python", image, "/opt/artsy/render.py", "--artsy-size",
        "--seed", str(seed), "--diagnostics",
    )
    try:
        return await _start(name, source)
    finally:
        await _docker("rm", "-f", name)


async def _start(name: str, source: bytes) -> bytes:
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker", "start", "-a", "-i", name, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise _WorkerFailure(f"Could not attach to the renderer: {exc}") from exc
    capture = asyncio.create_task(proc.communicate(source))
    state_before_kill = None
    killed = False
    try:
        try:
            png, stderr = await asyncio.wait_for(asyncio.shield(capture), RENDER_TIMEOUT)
        except TimeoutError:
            state_before_kill = await _container_state(name)
            if state_before_kill["Running"]:
                if state_before_kill.get("OOMKilled"):
                    state_before_kill["memory_limit_events"] = await _memory_limit_events(name)
                killed = await _stop(name)
            try:
                png, stderr = await asyncio.wait_for(asyncio.shield(capture), DOCKER_TIMEOUT)
            except TimeoutError as exc:
                raise _WorkerFailure(
                    f"Lost renderer attachment after watchdog fired (container={state_before_kill})"
                ) from exc
        state = await _container_state(name)
    finally:
        if not capture.done():
            if proc.returncode is None:
                proc.kill()
            await capture
    return _result(png, stderr, proc.returncode, state, state_before_kill, killed)


async def _container_state(name: str) -> dict:
    raw = await _docker("inspect", "--format", "{{json .State}}", name)
    try:
        state = json.loads(raw)
    except ValueError as exc:
        raise _WorkerFailure("Docker returned invalid renderer state") from exc
    if not isinstance(state, dict) or "Running" not in state or "ExitCode" not in state:
        raise _WorkerFailure(f"Docker returned incomplete renderer state: {state}")
    return state


async def _memory_limit_events(name: str) -> dict:
    """Read this container's own cgroup before Docker removes its accounting."""
    try:
        raw = await _docker("exec", name, "cat", "/sys/fs/cgroup/memory.max",
                            "/sys/fs/cgroup/memory.events.local", timeout=3)
        maximum, *rows = raw.decode("ascii").splitlines()
        events = {key: int(value) for key, value in (row.split() for row in rows)}
        return {"limit_bytes": int(maximum), "oom": events["oom"], "oom_kill": events["oom_kill"]}
    except (_WorkerFailure, ValueError, KeyError):
        return {}


async def _stop(name: str) -> bool:
    try:
        await _docker("kill", name)
    except _WorkerFailure:
        # A container may exit naturally between inspecting and killing it.
        if (await _container_state(name))["Running"]:
            raise
        return False
    return True


def _result(
    png: bytes, stderr: bytes, exit_code: int, state: dict,
    state_before_kill: dict | None, killed: bool,
) -> bytes:
    events = _events(stderr)
    failure = next((event for event in events if event.get("event") == "failure"), {})
    kind = failure.get("kind")
    detail = failure.get("detail", "")
    state_detail = (
        f"watchdog_state={state_before_kill}, watchdog_killed={killed}, "
        f"attachment_exit={exit_code}, container={state}, "
        f"stderr={stderr.decode(errors='replace')[:2048]}"
    )
    if state.get("Error"):
        raise _WorkerFailure(f"Renderer container failed ({state_detail})")
    if state.get("OOMKilled"):
        memory = (state_before_kill or {}).get("memory_limit_events", {})
        if (memory.get("limit_bytes") == 1024**3 and memory.get("oom", 0) > 0
                and memory.get("oom_kill", 0) > 0
                and any(event.get("event") == "sketch_started" for event in events)):
            raise SketchFailure("memory_limit", f"Sketch exceeded its 1 GiB cgroup limit ({state_detail})")
        raise _WorkerFailure(f"Renderer container failed ({state_detail})")
    if kind == "browser_exception":
        raise SketchFailure(kind, detail, failure.get("stack", ""))
    if (
        killed and state["ExitCode"] == 137 and exit_code == 137 and
        any(event.get("event") == "sketch_started" for event in events)
    ):
        raise SketchFailure(
            "execution_timeout",
            f"First frame exceeded the {RENDER_TIMEOUT}-second host watchdog ({state_detail})",
        )
    if exit_code == state.get("ExitCode") == 1 and kind in {
        "submission", "execution_timeout", "canvas_contract",
    }:
        raise SketchFailure(kind, detail)
    if exit_code or state.get("Running") or state.get("ExitCode") != 0:
        raise _WorkerFailure(f"Renderer failed ({state_detail})")
    try:
        if len(png) > MAX_PNG:
            raise ValueError("PNG exceeded size limit")
        with Image.open(BytesIO(png)) as result:
            if result.format != "PNG" or result.size != (1920, 1200):
                raise ValueError("Expected a 1920x1200 PNG")
            result.verify()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise _WorkerFailure(f"Renderer returned an invalid frame: {exc}") from exc
    return png


async def render_sketch(source: str, seed: int, *, image: str) -> bytes:
    """Render once and keep ambiguous worker failures out of model feedback."""
    if not IMAGE_ID.fullmatch(image) or image == PINNED_IMAGE:
        raise ValueError("Expected an immutable overlay image ID from prepare_renderer_image")
    if not 0 <= seed < 2**32:
        raise ValueError("Expected a uint32 seed")
    code = source.encode("utf-8")
    if not source.strip() or len(code) > MAX_SOURCE:
        raise SketchFailure("submission", "Expected 1–65536 bytes of JavaScript")
    try:
        return await _run(code, seed, image)
    except (_WorkerFailure, SketchFailure) as failure:
        if isinstance(failure, SketchFailure) and failure.kind not in {"execution_timeout", "memory_limit"}:
            raise
        try:
            await _run(CONTROL.encode("utf-8"), seed, image)
        except (_WorkerFailure, SketchFailure) as control:
            raise RuntimeError(f"{failure}; renderer control failed: {control}") from failure
        if isinstance(failure, SketchFailure):
            raise
        raise RuntimeError(f"{failure}; renderer control passed") from failure
