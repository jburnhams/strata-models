"""Groq (runtime `groq-api`): chat models on Groq's free tier through its OpenAI-compatible API, key GROQ_API_KEY. The free tier allows 100 calls and 8,000 tokens a minute per model, so only short prompts fit.
Everything else is runtimes/openaicompat.py."""

import time

from stratamodels.runtimes import openaicompat

PROVIDER = "groq"
BASE = "https://api.groq.com/openai/v1"
LABEL = "Groq"
waits = openaicompat.waits
unload = openaicompat.unload


def load(model, models_dir):
    return openaicompat.load(model, models_dir, PROVIDER, BASE, LABEL, replay=True)


def run(handle, params, post=None, sleep=time.sleep):
    return openaicompat.run(handle, params, post, sleep)
