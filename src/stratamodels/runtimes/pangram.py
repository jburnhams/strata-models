"""Pangram AI-text detection (runtime `pangram-mcp`): one tool of Pangram's hosted MCP server (https://www.pangram.com/mcp), called
through strata-python's MCP client with the OAuth sign-in it keeps (strata_python.mcp_auth). No API key: Pangram's server takes a
signed-in token, and the calls draw on the Pangram API credit balance, not the dashboard's scan balance.

The service never signs in itself: a sign-in needs a person in a browser. The token file must already hold tokens (made once by the
one-off sign-in flow (strata_python.mcp_auth, run in a browser on this machine)); without them the job fails and says so. A refresh of an expired token is done here, automatically.

options (models.toml):
  tool     the MCP tool to call (default check_for_ai; check_for_similarity is the other)
  model    a Pangram detection model passed as the tool's `model` (default: the server's own)
  url      the MCP endpoint (default https://www.pangram.com/mcp)
  tokens   the token file (default ~/.config/pangram-mcp/tokens.json, mode 600, outside the repo)
Params: `text` (the text to check, required). Result: {text, json (when the answer parses), tool, model, seconds, provider, cost_usd}.
Uses no GPU. Every call is written to the ledger (spend.py), so the spend shows what was sent; the price is not known here, so cost_usd is 0."""

import json
import os
import time

from stratamodels import spend
from stratamodels.runtimes import RunError

PROVIDER = "pangram"
URL = "https://www.pangram.com/mcp"


def default_tokens():
    """Read per call, not at import: a test (or a service started with another HOME) sees its own home."""
    return os.path.join(os.path.expanduser("~"), ".config", "pangram-mcp", "tokens.json")


TOOLS = ("check_for_ai", "check_for_similarity")
# Never used: the service does not sign in. Set so the OAuth client has the URI it would have registered with.
REDIRECT = "http://127.0.0.1:53682/callback"
PARAMS = {"text"}


def _no_sign_in(url):
    raise RunError(
        "Pangram needs a sign-in in a browser, which the service cannot do: run the sign-in again on this machine"
    )


def _client(url, tokens_path):
    from strata_python.mcp import McpHttpClient
    from strata_python.mcp_auth import OAuthClient, TokenStore

    store = TokenStore(tokens_path)
    auth = OAuthClient(
        url, redirect_uri=REDIRECT, redirect_handler=_no_sign_in, store=store, client_name="strata-models"
    )
    return McpHttpClient(url, auth=auth)


def load(model, models_dir, client=None):
    o = model.options
    tool = o.get("tool") or "check_for_ai"
    if tool not in TOOLS:
        raise RunError(f"model {model.key} names an unknown Pangram tool {tool!r} (one of {', '.join(TOOLS)})")
    tokens = os.path.expanduser(o.get("tokens") or default_tokens())
    url = o.get("url") or URL
    if client is None:
        if not os.path.isfile(tokens):
            raise RunError(f"no Pangram sign-in: {tokens} is missing (sign in once, see the PR that added pangram-mcp)")
        client = _client(url, tokens)
    return dict(key=model.key, tool=tool, model=o.get("model"), client=client)


def run(handle, params):
    unknown = set(params) - PARAMS
    if unknown:
        raise RunError(f"unknown params {sorted(unknown)} (Pangram takes text)")
    text = params.get("text")
    if not isinstance(text, str) or not text.strip():
        raise RunError("give the text to check (params.text)")
    args = {"text": text}
    if handle["model"]:
        args["model"] = handle["model"]
    ticket = spend.reserve(PROVIDER, 0.0)
    t0 = time.perf_counter()
    try:
        res = handle["client"].call_tool(handle["tool"], args)
    except (
        Exception
    ) as e:  # a sign-in, network or protocol failure: the ledger keeps the attempt, the job fails with the reason
        spend.record(
            ticket,
            handle["tool"],
            ok=False,
            error=str(e)[:2000],
            seconds=round(time.perf_counter() - t0, 2),
            model_key=handle["key"],
            request=dict(tool=handle["tool"], chars=len(text)),
        )
        raise RunError(f"Pangram {handle['tool']} failed: {e}")
    seconds = round(time.perf_counter() - t0, 2)
    content = res.get("content") or []
    out = "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
    if res.get("isError"):
        spend.record(
            ticket,
            handle["tool"],
            ok=False,
            error=out[:2000],
            seconds=seconds,
            model_key=handle["key"],
            request=dict(tool=handle["tool"], chars=len(text)),
        )
        raise RunError(f"Pangram {handle['tool']} refused: {out[:300]}")
    spend.record(
        ticket,
        handle["tool"],
        0.0,
        seconds=seconds,
        model_key=handle["key"],
        request=dict(tool=handle["tool"], chars=len(text), model=handle["model"]),
        response=out,
    )
    try:
        parsed = json.loads(out)
    except ValueError:
        parsed = None
    return dict(
        text=out,
        json=parsed,
        tool=handle["tool"],
        model=handle["model"],
        seconds=seconds,
        provider=PROVIDER,
        cost_usd=0.0,
    )


def unload(handle):
    handle.clear()
