# A model's thinking between turns

A thinking model works better through a tool loop when it gets back what it thought before each call. Every vendor has its own form for it, so the
chat endpoint returns it as one opaque field on the assistant message and takes it back:

```json
{"role": "assistant", "content": "...", "tool_calls": [], "reasoning_state": {"provider": "claude", "model": "claude-opus-5-5", "data": []}}
```

- **Sending it back is the client's choice.** Keep the field on the message and the model gets its thinking; leave it out and the request is what it
  always was. It is on the message only when there was thinking to keep, and not for an answer that was cut short.
- **Do not edit `data`**, and do not send it with a history that changed before it. Claude's newest models refuse (400) thinking whose system prompt,
  tools or earlier messages are not the ones it was written after; drop the field from the first changed message on.
- It costs input tokens: the vendors bill replayed thinking as input.
- A runtime takes only what its own vendor made (`cloud.carried`) and the field is removed for everyone else (`cloud.split_reasoning`, in
  `cloud.parse`), so a model group can move between vendors in one conversation. The ledger does not keep it.

## What each provider does

From the vendors' documentation and the code on 2026-12-28; no call was made to check it.

| Runtime | The vendor's form | Sent back |
| --- | --- | --- |
| `claude-api` | signed `thinking` and `redacted_thinking` blocks, in order with the text and the calls | yes, whole and in order; to any Claude model (the API leaves out what a model cannot read). A turn whose text or calls were edited goes without |
| `gemini-api` | a signature on a function call, or on a text answer | yes. The call's signature was sent already (`thought_signature` on the tool call); a text answer's is new. Only the first of several calls made at once is signed: the others now go back unsigned, as they came, and not with the skip value |
| `subq-api` | an encrypted `reasoning` string | yes, to the same model |
| `opencode-api` | `reasoning_content` (GLM and Kimi ask for it back), or whichever field the gateway gives | yes, to the same model. Not on a tool turn of a model with `flatten_tools`, whose history is rewritten as text |
| `openrouter-api` | `reasoning_details`, else `reasoning` | yes, to the same model |
| `groq-api` | `reasoning` (Groq's own tool example sends the whole message back) | yes, to the same model |
| `meta-api` | nothing on Chat Completions; `reasoning` items on the Responses API only | **no**: needs the runtime moved to the Responses API |
| `cloudflare-api`, `nvidia-nim`, `anyapi-api` | a `reasoning` or `reasoning_content` field | **no**: their documentation does not say that they take it back |
| `llama-server` | thinking is off unless a job asks (`think`) | no |

The `codex` and `opencode` command lines take one prompt and hold no conversation here.
