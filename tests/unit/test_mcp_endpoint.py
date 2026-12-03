"""Streamable HTTP MCP endpoint (`POST /mcp`) unit tests."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from stratamodels.registry import Model, Registry, Role
from stratamodels.runtimes import RunError, fake, vectorise
from stratamodels.scheduler import Scheduler
from stratamodels.server.app import create_app
from stratamodels.store import memory_store


def _make_app(monkeypatch, tmp_path: Path, *, mode: str = "ok"):
    """Build a FastAPI app with a real Scheduler + stubbed fake runtime for vectorise and image-kind."""
    store = memory_store()
    svg_out = tmp_path / "out.svg"
    png_out = tmp_path / "out.png"
    svg_text = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect width="10" height="10"/></svg>'
    svg_out.write_text(svg_text, encoding="utf-8")
    png_out.write_bytes(b"\x89PNG\r\n\x1a\n")

    def _fake_run(handle, params):
        opts = handle["options"]
        m = opts.get("mode", "ok")
        if m not in ("image_kind", "ocr", "vlm"):
            unknown = set(params) - vectorise.PARAMS
            if unknown:
                raise RunError(f"unknown params {sorted(unknown)}")
        if m == "fail":
            raise RunError("boom from fake")
        if m == "slow":
            time.sleep(0.4)
            return dict(out=str(svg_out), path=str(png_out))
        if m == "image_kind":
            return dict(
                kind="engraving",
                group="illustration",
                line_art=True,
                confidence=0.92,
                seconds=0.03,
            )
        if m == "ocr":
            text = "A" * 9000 if params.get("lang") == "long" else "PN 1979 Copy 1"
            return dict(
                text=text,
                lines=[{"text": text[:20], "box": [0, 0, 10, 10], "conf": 95}],
                blocks=[{"block": 1, "box": [0, 0, 10, 10], "kind": "text"}],
                engine="tesseract",
                lang=params.get("lang", "eng"),
                width=100,
                height=100,
                seconds=0.05,
            )
        if m == "vlm":
            return dict(text=f"VLM saw: {params.get('prompt', '')}", seconds=0.08)
        if m == "big_svg":
            return dict(
                out=str(svg_out),
                path=str(png_out),
                width=10,
                height=10,
                bytes=40000,
                paths=99,
                nodes=900,
                engine="potrace",
                seconds=0.25,
            )
        return dict(
            out=str(svg_out),
            path=str(png_out),
            svg=svg_text,
            width=10,
            height=10,
            bytes=len(svg_text),
            paths=1,
            nodes=0,
            engine="potrace",
            seconds=0.12,
        )

    monkeypatch.setattr(fake, "run", _fake_run)

    reg = Registry(
        roles={
            "vectorise": Role(key="vectorise", model="vectorise-potrace", description="Vectorise"),
            "image-kind": Role(key="image-kind", model="image-kind-rules", description="Image kind"),
            "ocr": Role(key="ocr", model="tesseract-eng", description="OCR"),
            "vision-language": Role(key="vision-language", model="qwen3.5-9b-vl", description="Vision-language"),
        },
        models={
            "vectorise-potrace": Model(
                key="vectorise-potrace",
                runtime="fake",
                name="Fake potrace",
                roles=["vectorise"],
                vram_gb=0.0,
                options=dict(mode=mode),
            ),
            "vectorise-starvector-1b": Model(
                key="vectorise-starvector-1b",
                runtime="fake",
                name="Fake StarVector-1B",
                roles=["vectorise"],
                vram_gb=4.5,
                options=dict(mode=mode),
            ),
            "image-kind-rules": Model(
                key="image-kind-rules",
                runtime="fake",
                name="Fake image-kind",
                roles=["image-kind"],
                vram_gb=0.0,
                options=dict(mode="image_kind"),
            ),
            "tesseract-eng": Model(
                key="tesseract-eng",
                runtime="fake",
                name="Fake Tesseract",
                roles=["ocr"],
                vram_gb=0.0,
                options=dict(mode="ocr"),
            ),
            "qwen3.5-9b-vl": Model(
                key="qwen3.5-9b-vl",  # gitleaks:allow
                runtime="fake",
                name="Fake Qwen VL",
                roles=["vision-language"],
                vram_gb=7.0,
                options=dict(mode="vlm"),
            ),
        },
    )
    sch = Scheduler(store, reg, str(tmp_path), probe=lambda: [])
    stop = sch.start()
    app = create_app(sch)
    return app, sch, stop


def _rpc(client: TestClient, method: str, params: dict | None = None, req_id: int | None = 1):
    body: dict = {"jsonrpc": "2.0", "method": method}
    if req_id is not None:
        body["id"] = req_id
    if params is not None:
        body["params"] = params
    return client.post("/mcp", json=body)


def test_mcp_protocol_lifecycle_and_errors(monkeypatch, tmp_path: Path):
    app, _sch, stop = _make_app(monkeypatch, tmp_path)
    try:
        client = TestClient(app)

        # Untrusted Origin -> 403 Forbidden (MCP Streamable HTTP DNS rebinding / CSRF guard)
        r = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"Origin": "https://evil.example"},
        )
        assert r.status_code == 403 and r.json()["error"]["code"] == -32000

        # Non-JSON Content-Type -> 415 Unsupported Media Type
        r = client.post(
            "/mcp",
            content=b'{"jsonrpc":"2.0","id":1,"method":"ping"}',
            headers={"Content-Type": "text/plain"},
        )
        assert r.status_code == 415 and r.json()["error"]["code"] == -32700

        # Localhost Origin -> allowed (2026-07-28 includes resultType='complete')
        r = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"Origin": "http://127.0.0.1:8366"},
        )
        assert r.status_code == 200 and r.json()["result"] == {"resultType": "complete"}

        # Invalid JSON -> -32700
        r = client.post("/mcp", content=b"{not-json", headers={"Content-Type": "application/json"})
        assert r.status_code == 400 and r.json()["error"]["code"] == -32700

        # Invalid JSON-RPC envelope -> -32600
        r = client.post("/mcp", json={"foo": "bar"})
        assert r.status_code == 400 and r.json()["error"]["code"] == -32600

        # initialize negotiates 2026-07-28 and advertises io.modelcontextprotocol/tasks
        r = _rpc(client, "initialize", {"protocolVersion": "2026-07-28", "clientInfo": {"name": "test"}})
        assert r.status_code == 200
        res = r.json()["result"]
        assert res["protocolVersion"] == "2026-07-28"
        assert res["serverInfo"]["name"] == "strata-models"
        assert "tools" in res["capabilities"]
        assert "io.modelcontextprotocol/tasks" in res["capabilities"]["extensions"]

        # notifications/initialized -> 202 empty body
        r = _rpc(client, "notifications/initialized", req_id=None)
        assert r.status_code == 202 and r.content == b""

        # ping
        r = _rpc(client, "ping", req_id=2)
        assert r.status_code == 200 and r.json()["result"] == {"resultType": "complete"}

        # tools/list advertises execution.taskSupport='optional' on slow model tools
        r = _rpc(client, "tools/list", req_id=3)
        tools = r.json()["result"]["tools"]
        names = [t["name"] for t in tools]
        assert names == [
            "list_models",
            "vectorise_image",
            "classify_image_kind",
            "ocr_image",
            "describe_image",
            "render_and_score_svg",
            "edit_svg",
            "judge_svg",
        ]
        by_name = {t["name"]: t for t in tools}
        assert "execution" not in by_name["list_models"]
        assert "execution" not in by_name["render_and_score_svg"]
        assert "execution" not in by_name["edit_svg"]
        for tname in ("vectorise_image", "classify_image_kind", "ocr_image", "describe_image", "judge_svg"):
            assert by_name[tname]["execution"] == {"taskSupport": "optional"}
        for t in tools:
            assert len(t["description"]) < 4096

        # Unknown method -> -32601
        r = _rpc(client, "resources/list", req_id=4)
        assert r.json()["error"]["code"] == -32601

        # tools/call missing name -> -32602
        r = _rpc(client, "tools/call", {"arguments": {}}, req_id=5)
        assert r.json()["error"]["code"] == -32602

        # tools/call non-dict arguments -> isError tool result
        r = _rpc(client, "tools/call", {"name": "list_models", "arguments": ["bad"]}, req_id=6)
        call_res = r.json()["result"]
        assert call_res["isError"] is True
        assert "JSON object" in call_res["content"][0]["text"]

        # Unknown tool -> actionable isError
        r = _rpc(client, "tools/call", {"name": "no_such_tool", "arguments": {}}, req_id=7)
        call_res = r.json()["result"]
        assert call_res["isError"] is True
        assert "vectorise_image" in call_res["content"][0]["text"]
    finally:
        stop.set()


def test_mcp_list_models_and_classify_image_kind(monkeypatch, tmp_path: Path):
    app, _sch, stop = _make_app(monkeypatch, tmp_path)
    img = tmp_path / "plate.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    try:
        client = TestClient(app)

        # list_models unfiltered (with arguments=None)
        r = _rpc(client, "tools/call", {"name": "list_models"}, req_id=1)
        res = r.json()["result"]
        assert res["isError"] is False
        assert len(res["content"]) == 1 and res["content"][0]["type"] == "text"
        assert "structuredContent" not in res
        text = res["content"][0]["text"]
        assert 'count="5"' in text and "vectorise-starvector-1b" in text

        # list_models filtered by role
        r = _rpc(client, "tools/call", {"name": "list_models", "arguments": {"role": "vectorise"}}, req_id=2)
        text = r.json()["result"]["content"][0]["text"]
        assert 'count="2"' in text and 'default="vectorise-potrace"' in text

        # list_models unknown role -> empty list with registered roles
        r = _rpc(client, "tools/call", {"name": "list_models", "arguments": {"role": "nope"}}, req_id=3)
        text = r.json()["result"]["content"][0]["text"]
        assert 'count="0"' in text and "vectorise" in text

        # list_models bad role type -> isError
        r = _rpc(client, "tools/call", {"name": "list_models", "arguments": {"role": 123}}, req_id=4)
        assert r.json()["result"]["isError"] is True

        # classify_image_kind success via 'path' alias
        r = _rpc(client, "tools/call", {"name": "classify_image_kind", "arguments": {"path": str(img)}}, req_id=5)
        res = r.json()["result"]
        assert res["isError"] is False
        text = res["content"][0]["text"]
        assert 'kind="engraving"' in text and 'line_art="true"' in text and 'confidence="0.92"' in text

        # classify_image_kind validation errors
        for bad_args in (
            {},
            {"image": str(tmp_path / "missing.png")},
            {"image": str(img), "model": 123},
            {"image": str(img), "model": "unknown-model"},
            {"image": str(img), "timeout": -1},
        ):
            r = _rpc(client, "tools/call", {"name": "classify_image_kind", "arguments": bad_args}, req_id=6)
            assert r.json()["result"]["isError"] is True
    finally:
        stop.set()


def test_mcp_vectorise_image_success_inline_and_errors(monkeypatch, tmp_path: Path):
    app, _sch, stop = _make_app(monkeypatch, tmp_path, mode="ok")
    img = tmp_path / "plate.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    try:
        client = TestClient(app)

        # Success with default model + flat params + nested params + artifact stubs (no inline SVG by default)
        r = _rpc(
            client,
            "tools/call",
            {
                "name": "vectorise_image",
                "arguments": {
                    "image": str(img),
                    "params": {"scale": 2},
                    "threshold": 0.35,
                    "out": str(tmp_path / "custom.svg"),
                },
            },
            req_id=1,
        )
        res = r.json()["result"]
        assert res["isError"] is False
        assert len(res["content"]) == 1
        text = res["content"][0]["text"]
        assert "<vectorise " in text and 'model="vectorise-potrace"' in text
        assert '<artifact kind="svg"' in text and '<artifact kind="image"' in text
        assert "<svg_inline>" not in text

        # Success with explicit model + include_svg=True
        r = _rpc(
            client,
            "tools/call",
            {
                "name": "vectorise_image",
                "arguments": {
                    "path": str(img),
                    "model": "vectorise-starvector-1b",
                    "include_svg": True,
                },
            },
            req_id=2,
        )
        text = r.json()["result"]["content"][0]["text"]
        assert 'model="vectorise-starvector-1b"' in text and "<svg_inline>" in text and "<rect" in text

        # Validation errors (actionable isError)
        for bad_args in (
            {},
            {"image": str(tmp_path / "nope.png")},
            {"image": str(img), "model": 99},
            {"image": str(img), "model": "not-a-model"},
            {"image": str(img), "timeout": 0},
            {"image": str(img), "params": "not-a-dict"},
            {"image": str(img), "out": ""},
        ):
            r = _rpc(client, "tools/call", {"name": "vectorise_image", "arguments": bad_args}, req_id=3)
            assert r.json()["result"]["isError"] is True
    finally:
        stop.set()


def test_mcp_vectorise_big_svg_omits_inline_and_handles_failure_and_timeout(monkeypatch, tmp_path: Path):
    img = tmp_path / "plate.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")

    # 1. Big SVG omits inline note
    app, _sch, stop = _make_app(monkeypatch, tmp_path, mode="big_svg")
    try:
        client = TestClient(app)
        r = _rpc(
            client,
            "tools/call",
            {"name": "vectorise_image", "arguments": {"image": str(img), "include_svg": True}},
            req_id=1,
        )
        text = r.json()["result"]["content"][0]["text"]
        assert "Inline SVG omitted" in text
    finally:
        stop.set()

    # 2. Failed job returns actionable isError
    app, _sch, stop = _make_app(monkeypatch, tmp_path, mode="fail")
    try:
        client = TestClient(app)
        r = _rpc(client, "tools/call", {"name": "vectorise_image", "arguments": {"image": str(img)}}, req_id=2)
        res = r.json()["result"]
        assert res["isError"] is True and "boom from fake" in res["content"][0]["text"]
    finally:
        stop.set()

    # 3. Timed-out job returns actionable isError
    app, _sch, stop = _make_app(monkeypatch, tmp_path, mode="slow")
    try:
        client = TestClient(app)
        r = _rpc(
            client,
            "tools/call",
            {"name": "vectorise_image", "arguments": {"image": str(img), "timeout": 0.05}},
            req_id=3,
        )
        res = r.json()["result"]
        assert res["isError"] is True and "timed out" in res["content"][0]["text"]
    finally:
        stop.set()

    # 4. Cancelled job and submit QueueError return actionable isError
    app, sch, stop = _make_app(monkeypatch, tmp_path, mode="ok")
    try:
        client = TestClient(app)
        monkeypatch.setattr(sch, "wait", lambda jid, t: dict(id=jid, model="vectorise-potrace", status="cancelled"))
        r = _rpc(client, "tools/call", {"name": "vectorise_image", "arguments": {"image": str(img)}}, req_id=4)
        assert r.json()["result"]["isError"] is True and "cancelled" in r.json()["result"]["content"][0]["text"]

        from stratamodels.scheduler import QueueError

        def _boom(*_a, **_kw):
            raise QueueError("queue full")

        monkeypatch.setattr(sch, "submit", _boom)
        r = _rpc(client, "tools/call", {"name": "classify_image_kind", "arguments": {"image": str(img)}}, req_id=5)
        assert r.json()["result"]["isError"] is True and "queue full" in r.json()["result"]["content"][0]["text"]
    finally:
        stop.set()


def test_mcp_tasks_backed_by_scheduler_jobs(monkeypatch, tmp_path: Path):
    """Task-augmented tools/call returns immediate resultType='task' handle backed by Scheduler jobs."""
    img = tmp_path / "plate.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")

    app, _sch, stop = _make_app(monkeypatch, tmp_path, mode="ok")
    try:
        client = TestClient(app)

        # Start vectorise_image as an MCP Task (2026-07-28 flat resultType='task')
        r = _rpc(
            client,
            "tools/call",
            {
                "name": "vectorise_image",
                "arguments": {"image": str(img), "include_svg": True},
                "_meta": {"io.modelcontextprotocol/tasks": {"ttl": 60000}},
            },
            req_id=1,
        )
        started = r.json()["result"]
        assert started["resultType"] == "task"
        tid = started["taskId"]
        assert tid.startswith("job-")

        # Poll tasks/get until completed
        final = None
        for _ in range(50):
            polled = _rpc(client, "tasks/get", {"taskId": tid}, req_id=2).json()["result"]
            if polled["status"] == "completed":
                final = polled
                break
            time.sleep(0.02)
        assert final is not None
        assert "<vectorise " in final["result"]["content"][0]["text"]
        assert "<svg_inline>" in final["result"]["content"][0]["text"]

        # tasks/result & tasks/list (list returns metadata handles without fabricated empty result payloads)
        res = _rpc(client, "tasks/result", {"taskId": tid}, req_id=3).json()["result"]
        assert "<vectorise " in res["content"][0]["text"]
        listed = _rpc(client, "tasks/list", req_id=4).json()["result"]["tasks"]
        matched = [t for t in listed if t["taskId"] == tid]
        assert len(matched) == 1
        assert "result" not in matched[0]

        # Start classify_image_kind as an MCP Task
        r2 = _rpc(
            client,
            "tools/call",
            {
                "name": "classify_image_kind",
                "arguments": {"image": str(img)},
                "task": {"ttl": 30000},
            },
            req_id=5,
        )
        tid2 = r2.json()["result"]["taskId"]
        for _ in range(50):
            polled = _rpc(client, "tasks/get", {"taskId": tid2}, req_id=6).json()["result"]
            if polled["status"] == "completed":
                assert 'kind="engraving"' in polled["result"]["content"][0]["text"]
                break
            time.sleep(0.02)
        else:
            raise AssertionError(f"classify_image_kind task {tid2} did not complete in time")

        # Cancel a task & unknown taskId error
        cancel_res = _rpc(client, "tasks/cancel", {"taskId": tid}, req_id=7).json()["result"]
        assert cancel_res["taskId"] == tid
        assert _rpc(client, "tasks/get", {"taskId": "bogus"}, req_id=8).json()["error"]["code"] == -32602
        assert _rpc(client, "tasks/get", {"taskId": "job-999999"}, req_id=8).json()["error"]["code"] == -32602
        assert _rpc(client, "tasks/result", {"taskId": "bogus"}, req_id=9).json()["error"]["code"] == -32602
        assert _rpc(client, "tasks/result", {"taskId": "job-999999"}, req_id=9).json()["error"]["code"] == -32602
        assert _rpc(client, "tasks/cancel", {"taskId": "bogus"}, req_id=10).json()["error"]["code"] == -32602
        assert _rpc(client, "tasks/cancel", {"taskId": "job-999999"}, req_id=10).json()["error"]["code"] == -32602

        # Validation error in task mode returns unique retrievable failed task handles
        bad_vec = _rpc(
            client,
            "tools/call",
            {"name": "vectorise_image", "arguments": {}, "task": {"ttl": 1000}},
            req_id=11,
        ).json()["result"]
        assert bad_vec["resultType"] == "task" and bad_vec["status"] == "failed"
        assert bad_vec["taskId"].startswith("err-")
        bad_cls = _rpc(
            client,
            "tools/call",
            {"name": "classify_image_kind", "arguments": {}, "task": {"ttl": 1000}},
            req_id=12,
        ).json()["result"]
        assert bad_cls["resultType"] == "task" and bad_cls["status"] == "failed"
        assert bad_cls["taskId"] != bad_vec["taskId"]
        # Failed handles are retrievable via tasks/get, tasks/result, and tasks/cancel
        got_bad = _rpc(client, "tasks/get", {"taskId": bad_vec["taskId"]}, req_id=121).json()["result"]
        assert got_bad["status"] == "failed" and got_bad["result"]["isError"] is True
        res_bad = _rpc(client, "tasks/result", {"taskId": bad_vec["taskId"]}, req_id=122).json()["result"]
        assert res_bad["isError"] is True and "Missing required parameter" in res_bad["content"][0]["text"]
        can_bad = _rpc(client, "tasks/cancel", {"taskId": bad_vec["taskId"]}, req_id=123).json()["result"]
        assert can_bad["taskId"] == bad_vec["taskId"] and can_bad["status"] == "failed"
    finally:
        stop.set()

    # Failed job in task mode maps to status='failed' with error message
    app, _sch, stop = _make_app(monkeypatch, tmp_path, mode="fail")
    try:
        client = TestClient(app)
        tid_fail = _rpc(
            client,
            "tools/call",
            {"name": "vectorise_image", "arguments": {"image": str(img)}, "task": {"ttl": 5000}},
            req_id=13,
        ).json()["result"]["taskId"]
        for _ in range(50):
            polled = _rpc(client, "tasks/get", {"taskId": tid_fail}, req_id=14).json()["result"]
            if polled["status"] == "failed":
                assert "boom from fake" in polled["statusMessage"]
                break
            time.sleep(0.02)
        else:
            raise AssertionError(f"failing vectorise_image task {tid_fail} did not reach failed status in time")

        # Scheduler submit error in sync and task modes returns actionable errors
        from stratamodels.scheduler import QueueError

        def _raise_queue(*_a, **_kw):
            raise QueueError("queue full")

        monkeypatch.setattr(_sch, "submit", _raise_queue)
        for tool_name in ("vectorise_image", "classify_image_kind"):
            sync_err = _rpc(
                client, "tools/call", {"name": tool_name, "arguments": {"image": str(img)}}, req_id=15
            ).json()["result"]
            assert sync_err["isError"] is True and "queue full" in sync_err["content"][0]["text"]
            task_err = _rpc(
                client,
                "tools/call",
                {"name": tool_name, "arguments": {"image": str(img)}, "task": {"ttl": 1000}},
                req_id=16,
            ).json()["result"]
            assert task_err["status"] == "failed" and "queue full" in task_err["statusMessage"]
    finally:
        stop.set()


def test_mcp_ocr_image_and_describe_image(monkeypatch, tmp_path: Path):
    """ocr_image and describe_image work in both sync and MCP Task modes with validation and truncation."""
    img = tmp_path / "page.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    app, sch, stop = _make_app(monkeypatch, tmp_path)
    try:
        client = TestClient(app)

        # ocr_image sync + optional params + long text truncation
        r = _rpc(
            client,
            "tools/call",
            {"name": "ocr_image", "arguments": {"image": str(img), "clean": "flatten", "lang": "eng", "psm": 6}},
            req_id=1,
        ).json()["result"]
        assert r["isError"] is False
        assert "PN 1979 Copy 1" in r["content"][0]["text"]
        assert 'lines="1"' in r["content"][0]["text"]

        r_long = _rpc(
            client,
            "tools/call",
            {"name": "ocr_image", "arguments": {"image": str(img), "lang": "long"}},
            req_id=2,
        ).json()["result"]
        assert "OCR text truncated" in r_long["content"][0]["text"]

        # ocr_image MCP Task mode
        tid = _rpc(
            client,
            "tools/call",
            {"name": "ocr_image", "arguments": {"image": str(img)}, "task": {"ttl": 10000}},
            req_id=3,
        ).json()["result"]["taskId"]
        for _ in range(50):
            polled = _rpc(client, "tasks/get", {"taskId": tid}, req_id=4).json()["result"]
            if polled["status"] == "completed":
                assert "PN 1979 Copy 1" in polled["result"]["content"][0]["text"]
                break
            time.sleep(0.02)
        else:
            raise AssertionError(f"ocr_image task {tid} did not complete")

        # describe_image sync + MCP Task mode
        r_desc = _rpc(
            client,
            "tools/call",
            {"name": "describe_image", "arguments": {"image": str(img), "prompt": "What is this?", "max_tokens": 128}},
            req_id=5,
        ).json()["result"]
        assert r_desc["isError"] is False
        assert "VLM saw: What is this?" in r_desc["content"][0]["text"]

        tid_desc = _rpc(
            client,
            "tools/call",
            {"name": "describe_image", "arguments": {"image": str(img), "prompt": "Describe"}, "task": {"ttl": 10000}},
            req_id=6,
        ).json()["result"]["taskId"]
        for _ in range(50):
            polled = _rpc(client, "tasks/get", {"taskId": tid_desc}, req_id=7).json()["result"]
            if polled["status"] == "completed":
                assert "VLM saw: Describe" in polled["result"]["content"][0]["text"]
                break
            time.sleep(0.02)
        else:
            raise AssertionError(f"describe_image task {tid_desc} did not complete")

        # Validation errors (sync + task mode)
        for bad_ocr in (
            {},
            {"image": str(img), "clean": ""},
            {"image": str(img), "psm": -1},
            {"image": str(img), "psm": True},
        ):
            assert (
                _rpc(client, "tools/call", {"name": "ocr_image", "arguments": bad_ocr}, req_id=8).json()["result"][
                    "isError"
                ]
                is True
            )
        for bad_desc in (
            {},
            {"image": str(img)},
            {"image": str(img), "prompt": "   "},
            {"image": str(img), "prompt": "hi", "max_tokens": 0},
            {"image": str(img), "prompt": "hi", "max_tokens": True},
        ):
            assert (
                _rpc(client, "tools/call", {"name": "describe_image", "arguments": bad_desc}, req_id=9).json()[
                    "result"
                ]["isError"]
                is True
            )
        bad_task = _rpc(
            client,
            "tools/call",
            {"name": "describe_image", "arguments": {"image": str(img)}, "task": {"ttl": 1000}},
            req_id=10,
        ).json()["result"]
        assert bad_task["status"] == "failed"

        # QueueError in sync + task mode for new roles
        from stratamodels.scheduler import QueueError

        monkeypatch.setattr(sch, "submit", lambda *_a, **_kw: (_ for _ in ()).throw(QueueError("busy")))
        assert (
            _rpc(client, "tools/call", {"name": "ocr_image", "arguments": {"image": str(img)}}, req_id=11).json()[
                "result"
            ]["isError"]
            is True
        )
        assert (
            _rpc(
                client,
                "tools/call",
                {"name": "ocr_image", "arguments": {"image": str(img)}, "task": {"ttl": 1000}},
                req_id=12,
            ).json()["result"]["status"]
            == "failed"
        )
    finally:
        stop.set()


def test_mcp_render_and_score_svg_and_judge_svg(monkeypatch, tmp_path: Path):
    """VectorGym MCP tools: render_and_score_svg (1x-4x RLRF + side-by-side) and judge_svg (0-5 VLMAJ)."""
    from PIL import Image

    ref_img = tmp_path / "sketch.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(ref_img)
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><circle cx="32" cy="32" r="20" fill="none" stroke="#000" stroke-width="4"/></svg>'

    app, _sch, stop = _make_app(monkeypatch, tmp_path)
    try:
        client = TestClient(app)
        # Render + score against reference at 2x enlargement scale with coordinate grid + diff_overlay
        svg_file = tmp_path / "cand.svg"
        r = _rpc(
            client,
            "tools/call",
            {
                "name": "render_and_score_svg",
                "arguments": {"svg": svg, "reference": str(ref_img), "scale": 2, "grid": True, "out": str(svg_file)},
            },
            req_id=1,
        ).json()["result"]
        assert r["isError"] is False
        text = r["content"][0]["text"]
        assert "<svg_score " in text
        assert 'width="128"' in text and 'height="128"' in text and 'grid="true"' in text
        assert "circle:1" in text
        assert 'role="render"' in text and 'role="side_by_side"' in text and 'role="diff_overlay"' in text
        # Default attach_preview=True emits an inline MCP image block alongside text
        assert len(r["content"]) == 2 and r["content"][1]["type"] == "image"
        r_no_img = _rpc(
            client,
            "tools/call",
            {"name": "render_and_score_svg", "arguments": {"svg": svg, "attach_preview": False}},
            req_id=101,
        ).json()["result"]
        assert len(r_no_img["content"]) == 1

        # Incremental edit_svg: inspect -> set_attr -> add -> replace -> remove
        r_ins = _rpc(
            client,
            "tools/call",
            {"name": "edit_svg", "arguments": {"path": str(svg_file), "action": "inspect"}},
            req_id=10,
        ).json()["result"]
        assert r_ins["isError"] is False and 'tag="circle"' in r_ins["content"][0]["text"]
        r_set = _rpc(
            client,
            "tools/call",
            {
                "name": "edit_svg",
                "arguments": {
                    "path": str(svg_file),
                    "action": "set_attr",
                    "index": 0,
                    "attrs": {"r": "24", "id": "c1"},
                    "reference": str(ref_img),
                    "grid": True,
                },
            },
            req_id=11,
        ).json()["result"]
        assert r_set["isError"] is False and 'role="diff_overlay"' in r_set["content"][0]["text"]
        r_add = _rpc(
            client,
            "tools/call",
            {
                "name": "edit_svg",
                "arguments": {
                    "path": str(svg_file),
                    "action": "add",
                    "xml": '<rect id="r1" x="4" y="4" width="10" height="10" fill="#f00"/>',
                },
            },
            req_id=12,
        ).json()["result"]
        assert r_add["isError"] is False and "rect:1" in r_add["content"][0]["text"]
        r_rep = _rpc(
            client,
            "tools/call",
            {
                "name": "edit_svg",
                "arguments": {
                    "path": str(svg_file),
                    "action": "replace",
                    "id": "r1",
                    "xml": '<line id="l1" x1="0" y1="0" x2="64" y2="64" stroke="#000"/>',
                },
            },
            req_id=13,
        ).json()["result"]
        assert r_rep["isError"] is False and "line:1" in r_rep["content"][0]["text"]
        r_rem = _rpc(
            client,
            "tools/call",
            {"name": "edit_svg", "arguments": {"path": str(svg_file), "action": "remove", "id": "l1"}},
            req_id=14,
        ).json()["result"]
        assert r_rem["isError"] is False and "line:1" not in r_rem["content"][0]["text"]

        # Reject embedded raster <image> cheat
        cheat = '<svg xmlns="http://www.w3.org/2000/svg"><image href="data:image/png;base64,AAA"/></svg>'
        r_cheat = _rpc(
            client, "tools/call", {"name": "render_and_score_svg", "arguments": {"svg": cheat}}, req_id=2
        ).json()["result"]
        assert r_cheat["isError"] is True and "raster" in r_cheat["content"][0]["text"]

        # judge_svg sync (sketch2svg)
        r_judge = _rpc(
            client,
            "tools/call",
            {
                "name": "judge_svg",
                "arguments": {"candidate_image": str(ref_img), "target_image": str(ref_img), "task": "sketch2svg"},
            },
            req_id=3,
        ).json()["result"]
        assert r_judge["isError"] is False
        assert "<svg_judge " in r_judge["content"][0]["text"] and 'task="sketch2svg"' in r_judge["content"][0]["text"]

        # Validation error: text2svg requires instruction
        r_bad = _rpc(
            client,
            "tools/call",
            {"name": "judge_svg", "arguments": {"candidate_image": str(ref_img), "task": "text2svg"}},
            req_id=4,
        ).json()["result"]
        assert r_bad["isError"] is True
    finally:
        stop.set()
