"""AnyAPI (runtime `anyapi-api`): the `:free` models of the aggregator api.anyapi.ai through its OpenAI-compatible API, key ANYAPI_API_KEY. The free models share a 100,000 token cap for the whole team; the NVIDIA ones are trial endpoints that may keep prompts.
Everything else is runtimes/openaicompat.py."""

import time

from stratamodels.runtimes import openaicompat

PROVIDER = "anyapi"
BASE = "https://api.anyapi.ai/v1"
LABEL = "AnyAPI"
waits = openaicompat.waits
unload = openaicompat.unload


def load(model, models_dir):
    return openaicompat.load(model, models_dir, PROVIDER, BASE, LABEL)


def run(handle, params, post=None, sleep=time.sleep):
    return openaicompat.run(handle, params, post, sleep)
