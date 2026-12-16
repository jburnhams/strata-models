from stratamodels import freemodels, routing
from stratamodels.registry import Registry


def test_compare_lists_new_and_gone():
    assert freemodels.compare(["a", "b"], {"b", "c"}) == (["a"], ["c"])


def test_registered_reads_the_registry_and_catalogue():
    have = freemodels.registered(Registry.load(), routing.Catalogue.load())
    assert "recursive/flint-v1.1:free" in have["openrouter"]
    assert "gemini-3.5-flash" in have["gemini-free"]
    assert "muse-ember-1.1-free" in have["opencode"]


def test_report_names_new_and_gone_and_survives_a_failing_provider():
    def boom():
        raise OSError("offline")

    lines = freemodels.report(
        Registry.load(),
        routing.Catalogue.load(),
        listers={"openrouter": lambda: ["recursive/flint-v1.1:free", "x/new:free"], "nvidia-nim": boom},
    )
    assert "openrouter: 2 listed, 1 registered" in lines[0]
    assert "  new   x/new:free" in lines
    assert any(l.startswith("nvidia-nim: cannot list (OSError") for l in lines)


def test_probe_survives_a_non_json_error_and_a_timeout(monkeypatch):
    import io
    import urllib.error

    monkeypatch.setattr(freemodels.keys, "get", lambda p: "k")

    def html(*a, **k):
        raise urllib.error.HTTPError("u", 502, "bad", {}, io.BytesIO(b"<html>"))  # type: ignore[arg-type]

    monkeypatch.setattr(freemodels.urllib.request, "urlopen", html)
    assert freemodels.probe_gemini("m") == "HTTP 502"

    def late(*a, **k):
        raise TimeoutError

    monkeypatch.setattr(freemodels.urllib.request, "urlopen", late)
    assert freemodels.probe_gemini("m") == "unreachable (TimeoutError)"
