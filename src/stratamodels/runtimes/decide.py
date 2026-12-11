"""The universal `decide` contract: one request and one answer shape for every model that serves the role (subq-decide, gemini-decide,
llama-decide, and whatever comes next), so a caller (or an eval) never knows which model answered.

Request params (as runtimes/subqdecide.check validates):
  state      text, or any JSON, to judge
  questions  {name: {type, instructions, criteria}}: `noul` (yes/no; criteria {true, false} descriptions, optional), `choice` (criteria {option: description}),
             `score` (criteria: ordered level descriptions)
  images     paths of pictures (or image: one path)
Answer, per question (`canonical` adds what a model did not give, and keeps the provider's own fields beside it):
  type           noul | choice | score
  answer         noul: true or false; choice: the option; score: the most probable level (an int index)
  probabilities  noul {"true": p, "false": 1 - p}; choice {option: p}; score {"0": p, "1": p, ...}; each sums to 1
  confidence     the probability of the answer
  expected       score only: the probability-weighted mean level (can fall between levels)
  calibrated     false: a model's probabilities are its own scores, not measured error rates (eval a model's calibration before relying on them)
Result: {answers, json (the same), model, tokens_in, tokens_out, cost_usd, list_cost_usd, seconds, provider}."""

TYPES = ("noul", "choice", "score")


def canonical(answers, questions):
    """`answers` (a provider's, per question) with the contract's fields added; an answer a provider left out is not invented."""
    out = {}
    for name, a in answers.items():
        a = dict(a)
        t = a.get("type") or (questions.get(name) or {}).get("type")
        if t == "noul" and isinstance(a.get("noul"), (int, float)):
            p = float(a["noul"])
            a.update(type="noul", answer=p > 0.5, probabilities={"true": p, "false": 1 - p}, confidence=max(p, 1 - p))
        elif t == "choice" and a.get("probabilities"):
            p = a["probabilities"]
            best = max(p, key=p.get)
            a.update(type="choice", answer=best, choice=best, confidence=p[best])
        elif t == "score" and a.get("probabilities"):
            p = a["probabilities"]
            best = max(p, key=p.get)
            a.update(
                type="score",
                answer=int(best),
                confidence=p[best],
                expected=sum(int(k) * v for k, v in p.items()),
            )
        a["calibrated"] = False
        out[name] = a
    return out
