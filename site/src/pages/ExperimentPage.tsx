import * as React from "react";
import { Link, useParams } from "react-router";
import { ArrowLeft, ChevronDown, ChevronRight, Download } from "lucide-react";
import {
  Compare,
  CompareText,
  CompositionBar,
  ConfusionMatrix,
  ForestPlot,
  MetricDistribution,
  PipelineDiagram,
  ScatterFrontier,
  SpeakerTimeline,
  Status,
  Tabs,
  type CompareMode,
  type ForestRow,
  type PipelineStep,
  type ScatterAxisOption,
  type ScatterPoint,
  type SpeakerReference,
  type SpeakerTurn,
} from "strata-react";
import { assetUrl, loadExperiment } from "../data";
import {
  formatEffectDelta,
  formatMetricValue,
  isLowerBetter,
  reproducibilityBadge,
  verdictLabel,
  verdictTone,
} from "../formatters";
import type { ExperimentDetail, ExperimentExample } from "../types";

export function ExperimentPage() {
  const { id } = useParams<{ id: string }>();
  const [exp, setExp] = React.useState<ExperimentDetail | null>(null);
  const [error, setError] = React.useState<string | null>(null);
  const [expandedCandidate, setExpandedCandidate] = React.useState<string | null>(null);
  const [selectedCandidate, setSelectedCandidate] = React.useState<string | null>(null);
  const [exampleIdx, setExampleIdx] = React.useState(0);

  React.useEffect(() => {
    if (!id) return;
    setExp(null);
    setError(null);
    setExampleIdx(0);
    setSelectedCandidate(null);
    setExpandedCandidate(null);
    // Ignore a slower response for a previous id (history navigation between experiments).
    let current = true;
    loadExperiment(id)
      .then((e) => { if (current) setExp(e); })
      .catch((e) => { if (current) setError(String(e)); });
    return () => { current = false; };
  }, [id]);

  if (error) {
    return (
      <div className="rounded-surface border border-danger/40 bg-danger-subtle p-6 type-body-sm text-danger">
        {error}
      </div>
    );
  }
  if (!exp) {
    return <div className="py-12 text-center type-body-sm text-muted-foreground">Loading experiment evidence…</div>;
  }

  const primary = exp.primary_metric ?? Object.keys(exp.metrics)[0] ?? "";
  const primarySpec = exp.metrics[primary];
  const primaryLower = isLowerBetter(primary, primarySpec);
  const metricKeys = Object.keys(exp.metrics);
  const repro = reproducibilityBadge(exp.reproducibility);

  const perCandidateDecision = exp.decision?.per_candidate ?? {};
  const adoptedList = Object.entries(perCandidateDecision)
    .filter(([, v]) => v?.verdict === "adopt")
    .map(([k]) => k);

  // Build ForestPlot rows oriented positive = improvement.
  const forestRows: ForestRow[] = exp.candidates.map((cand) => {
    const isBase = cand.name === exp.baseline;
    const comp = exp.comparisons[cand.name]?.[primary];
    const dec = perCandidateDecision[cand.name];
    const res = exp.results[cand.name];
    const sign = primaryLower ? -1 : 1;

    let estimate: number | null = isBase ? 0 : null;
    let low: number | null = null;
    let high: number | null = null;
    if (!isBase && comp && typeof comp.diff === "number") {
      estimate = comp.diff * sign;
      if (typeof comp.low === "number" && typeof comp.high === "number") {
        const a = comp.low * sign;
        const b = comp.high * sign;
        low = Math.min(a, b);
        high = Math.max(a, b);
      }
    }

    const guards = Object.entries(exp.guards).map(([gMetric, gLimit]) => {
      const baseVal = exp.results[exp.baseline]?.metrics?.[gMetric]?.value;
      const candVal = res?.metrics?.[gMetric]?.value;
      let passed: boolean | null = null;
      if (typeof candVal === "number") {
        if (gMetric === "failed") {
          passed = candVal <= 0.0001;
        } else if (typeof baseVal === "number" && baseVal > 0) {
          passed = candVal <= baseVal * gLimit;
        }
      }
      return { label: gMetric, passed };
    });

    return {
      id: cand.name,
      label: cand.name,
      subtitle: cand.model ?? undefined,
      estimate,
      low,
      high,
      n: comp?.n ?? res?.compared ?? res?.done ?? 0,
      baseline: isBase,
      guards: guards.length > 0 ? guards : undefined,
      verdict: isBase
        ? { label: "Baseline", tone: "neutral" }
        : dec?.verdict
          ? { label: verdictLabel(dec.verdict), tone: verdictTone(dec.verdict) }
          : undefined,
    };
  });

  // Build ScatterFrontier axes & points (Primary Quality vs Cost / Latency / Complexity).
  const candidateXMetrics = ["latency_s", "cost_usd", "vec_kb", "vec_nodes", "rtf", "peak_vram_gb"].filter((m) =>
    metricKeys.includes(m),
  );
  const scatterXAxes: ScatterAxisOption[] = candidateXMetrics.map((m) => ({
    id: m,
    label: m,
    direction: isLowerBetter(m, exp.metrics[m]) ? "lower" : "higher",
    format: (v) => formatMetricValue(v, m, exp.metrics[m]),
  }));
  const scatterYAxis: ScatterAxisOption = {
    id: primary,
    label: primary,
    direction: primaryLower ? "lower" : "higher",
    format: (v) => formatMetricValue(v, primary, primarySpec),
  };
  const scatterPoints: ScatterPoint[] = exp.candidates
    .map((cand) => {
      const mMap = exp.results[cand.name]?.metrics ?? {};
      const values: Record<string, number | null | undefined> = {};
      for (const mk of [primary, ...candidateXMetrics]) {
        values[mk] = mMap[mk]?.value;
      }
      const dec = perCandidateDecision[cand.name];
      const isBase = cand.name === exp.baseline;
      const group = cand.steps.length > 0 ? "Pipeline" : cand.model?.includes("claude") || cand.model?.includes("gemini") ? "Cloud API" : "Local";
      return {
        id: cand.name,
        label: cand.name,
        group,
        values,
        yLow: mMap[primary]?.low ?? undefined,
        yHigh: mMap[primary]?.high ?? undefined,
        n: exp.results[cand.name]?.compared ?? exp.results[cand.name]?.done,
        note: cand.note || (cand.model ? `Model: ${cand.model}` : undefined),
        status: isBase
          ? { label: "Baseline", tone: "neutral" as const }
          : dec?.verdict
            ? { label: verdictLabel(dec.verdict), tone: verdictTone(dec.verdict) }
            : undefined,
      };
    })
    .filter((pt) => typeof pt.values?.[primary] === "number");

  // Latency distribution series.
  const distSeries = exp.candidates
    .filter((c) => exp.latency_distributions[c.name]?.items.length)
    .slice(0, 8)
    .map((c) => ({
      id: c.name,
      label: c.name,
      subtitle: c.model ?? undefined,
      baseline: c.name === exp.baseline,
      items: exp.latency_distributions[c.name]!.items,
      missing: exp.latency_distributions[c.name]!.missing,
    }));

  // DER decomposition check (diarize-vhs-mix).
  const hasDerParts =
    metricKeys.includes("der_miss") && metricKeys.includes("der_false") && metricKeys.includes("der_confusion");

  // Pipeline steps preview if any candidate is a multi-stage pipeline.
  const pipelineCands = exp.candidates.filter((c) => c.steps.length > 0);

  const activeExample = exp.examples[exampleIdx] ?? null;

  return (
    <div className="space-y-6">
      <div>
        <Link to="/capabilities" className="inline-flex items-center gap-1 type-caption text-muted-foreground hover:text-foreground">
          <ArrowLeft className="size-3.5" />
          Back to capabilities
        </Link>
      </div>

      {/* Header & Scoped Answer */}
      <header className="rounded-surface border border-border bg-card p-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="type-caption font-medium text-primary">{exp.domain}</span>
            <span className="type-caption text-muted-foreground">·</span>
            <span className="font-mono type-caption text-muted-foreground">role:{exp.role}</span>
            <Status tone={repro.tone}>{repro.label}</Status>
          </div>
          <a
            href={assetUrl(`experiments/${exp.id}.json`)}
            download={`${exp.id}.json`}
            className="inline-flex items-center gap-1.5 rounded-control border border-border bg-background px-3 py-1 type-caption font-medium text-foreground transition-state hover:bg-muted"
          >
            <Download className="size-3.5" />
            Download JSON
          </a>
        </div>

        <h1 className="mt-2 type-title text-foreground">{exp.title}</h1>
        <p className="mt-1.5 type-body text-muted-foreground">{exp.question}</p>

        {/* Scoped empirical answer banner */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-control border border-border bg-surface-sunken px-4 py-3">
          <div className="space-y-0.5">
            <div className="flex flex-wrap items-center gap-2">
              {adoptedList.length > 0 ? (
                <Status tone="success">{`Adopt: ${adoptedList.join(", ")}`}</Status>
              ) : (
                <Status tone="warning">No candidate adopted</Status>
              )}
              <span className="font-mono type-caption text-muted-foreground">
                primary: {primary} · baseline: {exp.baseline}
                {exp.min_effect !== null ? ` · min effect: ${formatEffectDelta(exp.min_effect, primary, primarySpec)}` : ""}
              </span>
            </div>
            {adoptedList[0] && perCandidateDecision[adoptedList[0]]?.why && (
              <p className="type-body-sm text-foreground">{perCandidateDecision[adoptedList[0]]!.why}</p>
            )}
          </div>
          <div className="font-mono type-caption tabular-nums text-muted-foreground">
            Dataset: {exp.dataset.name} ({exp.dataset.public_items}
            {exp.dataset.filtered ? ` public of ${exp.dataset.total_items}` : ""} items)
          </div>
        </div>
      </header>

      {/* Main tabbed views — lead with A/B Examples first so they are never buried! */}
      <Tabs
        param="tab"
        label="Experiment views"
        items={[
          { value: "examples", label: `A/B Examples (${exp.examples.length})` },
          { value: "results", label: "Results & Trade-offs" },
          { value: "distributions", label: "Distributions & Breakdowns" },
          { value: "protocol", label: "Protocol & Reproduce" },
        ]}
      >
        {(tab) => (
          <>
            {tab === "results" && (
              <div className="space-y-6 pt-4">
                {/* ForestPlot */}
                {forestRows.length > 0 && (
                  <ForestPlot
                    label={`Paired ${primary} improvement vs ${exp.baseline}`}
                    note={`95% paired bootstrap CI · positive = ${primaryLower ? `lower ${primary}` : `higher ${primary}`}`}
                    rows={forestRows}
                    formatValue={(v) => formatEffectDelta(v, primary, primarySpec)}
                    minEffect={exp.min_effect ?? undefined}
                    minEffectLabel={
                      exp.min_effect !== null
                        ? `Min worthwhile effect (${formatEffectDelta(exp.min_effect, primary, primarySpec)})`
                        : undefined
                    }
                    selectedId={selectedCandidate}
                    onSelect={(r) => setSelectedCandidate((prev) => (prev === r.id ? null : r.id))}
                  />
                )}

                {/* ScatterFrontier */}
                {scatterXAxes.length > 0 && scatterPoints.length >= 2 && (
                  <ScatterFrontier
                    label={`Trade-off frontier: ${primary} vs resource cost`}
                    points={scatterPoints}
                    xAxis={scatterXAxes}
                    yAxis={scatterYAxis}
                    selectedId={selectedCandidate}
                    onSelect={(p) => setSelectedCandidate(p?.id ?? null)}
                    caveat="Observed frontier on this dataset cohort; overlapping confidence intervals are not proof of strict dominance."
                  />
                )}

                {/* Expandable Comparison Table */}
                <div className="overflow-hidden rounded-surface border border-border bg-card">
                  <div className="border-b border-border px-4 py-2.5">
                    <h2 className="type-label text-foreground">Candidate comparison table</h2>
                    <p className="type-caption text-muted-foreground">
                      Click any candidate row to expand its effective model, parameters, and pipeline steps.
                    </p>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-left">
                      <thead>
                        <tr className="border-b border-border bg-surface-sunken type-caption text-muted-foreground">
                          <th className="px-4 py-2 font-medium">Candidate</th>
                          {metricKeys.slice(0, 6).map((mk) => (
                            <th key={mk} className="px-3 py-2 text-right font-mono font-medium">
                              {mk} {isLowerBetter(mk, exp.metrics[mk]) ? "↓" : "↑"}
                            </th>
                          ))}
                          <th className="px-3 py-2 text-right font-medium">N</th>
                          <th className="px-4 py-2 text-right font-medium">Verdict</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-border">
                        {exp.candidates.map((cand) => {
                          const res = exp.results[cand.name];
                          const dec = perCandidateDecision[cand.name];
                          const isBase = cand.name === exp.baseline;
                          const isExpanded = expandedCandidate === cand.name;
                          return (
                            <React.Fragment key={cand.name}>
                              <tr
                                onClick={() => setExpandedCandidate(isExpanded ? null : cand.name)}
                                className="cursor-pointer transition-state hover:bg-muted/50"
                              >
                                <td className="px-4 py-2.5">
                                  <div className="flex items-center gap-1.5">
                                    {isExpanded ? (
                                      <ChevronDown className="size-3.5 text-muted-foreground" />
                                    ) : (
                                      <ChevronRight className="size-3.5 text-muted-foreground" />
                                    )}
                                    <div>
                                      <div className="type-label text-foreground">{cand.name}</div>
                                      {cand.model && (
                                        <div className="font-mono type-caption text-muted-foreground">{cand.model}</div>
                                      )}
                                    </div>
                                  </div>
                                </td>
                                {metricKeys.slice(0, 6).map((mk) => {
                                  const reading = res?.metrics?.[mk];
                                  return (
                                    <td key={mk} className="px-3 py-2.5 text-right font-mono type-caption tabular-nums">
                                      <div className="font-medium text-foreground">
                                        {formatMetricValue(reading?.value, mk, exp.metrics[mk])}
                                      </div>
                                      {reading?.low !== undefined &&
                                        reading?.low !== null &&
                                        reading?.high !== undefined &&
                                        reading?.high !== null && (
                                          <div className="text-muted-foreground">
                                            [{formatMetricValue(reading.low, mk, exp.metrics[mk])},{" "}
                                            {formatMetricValue(reading.high, mk, exp.metrics[mk])}]
                                          </div>
                                        )}
                                    </td>
                                  );
                                })}
                                <td className="px-3 py-2.5 text-right font-mono type-caption tabular-nums text-muted-foreground">
                                  {res?.compared ?? res?.done ?? 0}
                                </td>
                                <td className="px-4 py-2.5 text-right">
                                  <Status tone={isBase ? "neutral" : verdictTone(dec?.verdict)}>
                                    {isBase ? "Baseline" : verdictLabel(dec?.verdict)}
                                  </Status>
                                </td>
                              </tr>
                              {isExpanded && (
                                <tr className="bg-surface-sunken">
                                  <td colSpan={metricKeys.slice(0, 6).length + 3} className="px-6 py-3">
                                    <div className="space-y-2 type-caption">
                                      {cand.note && <p className="text-foreground">{cand.note}</p>}
                                      {dec?.why && <p className="text-muted-foreground">Decision rule: {dec.why}</p>}
                                      <pre className="overflow-x-auto rounded-control border border-border bg-card p-2.5 font-mono text-foreground">
                                        {JSON.stringify(
                                          { model: cand.model, params: cand.params, options: cand.options, steps: cand.steps },
                                          null,
                                          2,
                                        )}
                                      </pre>
                                    </div>
                                  </td>
                                </tr>
                              )}
                            </React.Fragment>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Pipeline diagram if experiment includes multi-stage candidates */}
                {pipelineCands.length > 0 && (
                  <PipelineDiagram
                    label={`Multi-stage pipeline candidate: ${pipelineCands[0]!.name}`}
                    note="Stage sequence from effective experiment spec"
                    steps={[
                      ...pipelineCands[0]!.steps.map(
                        (st, idx): PipelineStep => ({
                          id: `step-${idx}`,
                          label: String(st.role ?? st.name ?? `Stage ${idx + 1}`),
                          subtitle: String(st.model ?? ""),
                        }),
                      ),
                      ...(pipelineCands[0]!.model
                        ? [
                            {
                              id: "final-stage",
                              label: exp.role,
                              subtitle: pipelineCands[0]!.model,
                            },
                          ]
                        : []),
                    ]}
                  />
                )}
              </div>
            )}
            {tab === "distributions" && (
              <div className="space-y-6 pt-4">
                {distSeries.length > 0 ? (
                  <MetricDistribution
                    label="Per-item runtime distribution across public items"
                    metricLabel="Run time (s)"
                    series={distSeries}
                    formatValue={(v) => `${v.toFixed(2)} s`}
                  />
                ) : (
                  <div className="rounded-surface border border-border bg-card p-6 type-body-sm text-muted-foreground">
                    Per-item timing distributions were not recorded for this run.
                  </div>
                )}

                {hasDerParts && (
                  <div className="space-y-4">
                    <h2 className="type-heading text-foreground">DER Error Decomposition (Miss / False Alarm / Confusion)</h2>
                    <div className="grid gap-4 md:grid-cols-2">
                      {exp.candidates.map((cand) => {
                        const m = exp.results[cand.name]?.metrics;
                        const miss = m?.der_miss?.value ?? 0;
                        const fal = m?.der_false?.value ?? 0;
                        const conf = m?.der_confusion?.value ?? 0;
                        if (miss + fal + conf <= 0) return null;
                        return (
                          <div key={cand.name} className="rounded-surface border border-border bg-card p-4">
                            <CompositionBar
                              label={`${cand.name} (DER ${((miss + fal + conf) * 100).toFixed(1)}%)`}
                              parts={[
                                { key: "miss", label: "Missed speech", value: miss * 100 },
                                { key: "false", label: "False alarm", value: fal * 100 },
                                { key: "conf", label: "Speaker confusion", value: conf * 100 },
                              ]}
                              formatValue={(v) => `${v.toFixed(1)}%`}
                            />
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {exp.confusion_matrix && (
                  <ConfusionMatrix
                    label={`Top-class confusion matrix on public plates (${exp.confusion_matrix.candidate})`}
                    rowAxisLabel="True kind"
                    colAxisLabel="Predicted"
                    rowLabels={exp.confusion_matrix.labels}
                    colLabels={exp.confusion_matrix.column_labels ?? exp.confusion_matrix.labels}
                    counts={exp.confusion_matrix.counts}
                    summary={
                      exp.confusion_matrix.accuracy !== null
                        ? [{ label: "Top-class accuracy", value: `${(exp.confusion_matrix.accuracy * 100).toFixed(1)}%` }]
                        : undefined
                    }
                  />
                )}
              </div>
            )}
            {tab === "examples" && (
              <div className="space-y-5 pt-4">
                {exp.examples.length === 0 ? (
                  <div className="rounded-surface border border-border bg-card p-6 type-body-sm text-muted-foreground">
                    No public examples exported for this experiment.
                  </div>
                ) : (
                  <>
                    {/* Example picker strip — show visual kind labels when available */}
                    <div className="flex flex-wrap items-center gap-2">
                      {exp.examples.map((ex, i) => (
                        <button
                          key={ex.item_id}
                          type="button"
                          onClick={() => setExampleIdx(i)}
                          className={`inline-flex items-center gap-1.5 rounded-control border px-3 py-1 font-mono type-caption transition-state ${
                            i === exampleIdx
                              ? "border-primary bg-primary text-primary-foreground"
                              : "border-border bg-card text-foreground hover:bg-muted"
                          }`}
                        >
                          <span>{ex.reference_kind ?? ex.item_id}</span>
                          {ex.reference_kind && (
                            <span className={i === exampleIdx ? "opacity-80" : "text-muted-foreground"}>
                              ({ex.item_id.split("-")[0]})
                            </span>
                          )}
                        </button>
                      ))}
                    </div>

                    {activeExample && <ExampleInspector exp={exp} example={activeExample} />}
                  </>
                )}
              </div>
            )}
            {tab === "protocol" && (
              <div className="space-y-6 pt-4">
                <div className="grid gap-4 md:grid-cols-2">
                  <div className="rounded-surface border border-border bg-card p-5 space-y-2">
                    <h2 className="type-label text-foreground">Dataset & Provenance</h2>
                    <dl className="space-y-1.5 type-caption">
                      <div>
                        <dt className="text-muted-foreground">Dataset</dt>
                        <dd className="font-mono text-foreground">
                          {exp.dataset.name} {exp.dataset.version ? `(${exp.dataset.version})` : ""}
                        </dd>
                      </div>
                      <div>
                        <dt className="text-muted-foreground">License</dt>
                        <dd className="text-foreground">{exp.license}</dd>
                      </div>
                      <div>
                        <dt className="text-muted-foreground">Provenance</dt>
                        <dd className="text-foreground">{exp.provenance || exp.dataset.description}</dd>
                      </div>
                    </dl>
                  </div>

                  <div className="rounded-surface border border-border bg-card p-5 space-y-2">
                    <h2 className="type-label text-foreground">Reproduce Locally</h2>
                    <pre className="overflow-x-auto rounded-control bg-surface-sunken p-3 font-mono type-caption text-foreground">
                      {`${exp.reproduce.setup}\n${exp.reproduce.run}\n${exp.reproduce.report}`}
                    </pre>
                    <p className="type-caption text-muted-foreground">
                      Spec: <code className="font-mono">{exp.reproduce.spec_path}</code> · revision{" "}
                      <code className="font-mono">{exp.reproduce.code_revision}</code>
                    </p>
                  </div>
                </div>

                {exp.limitations.length > 0 && (
                  <div className="rounded-surface border border-border bg-card p-5">
                    <h2 className="type-label text-foreground">Limitations & Scope Caveats</h2>
                    <ul className="mt-2 list-disc space-y-1 pl-5 type-body-sm text-muted-foreground">
                      {exp.limitations.map((lim, i) => (
                        <li key={i}>{lim}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </Tabs>
    </div>
  );
}

function ExampleInspector({ exp, example }: { exp: ExperimentDetail; example: ExperimentExample }) {
  const [compareCandIdx, setCompareCandIdx] = React.useState(0);
  const [compareMode, setCompareMode] = React.useState<CompareMode>("swipe");
  const [speakerPos, setSpeakerPos] = React.useState(0);
  const audioRef = React.useRef<HTMLAudioElement | null>(null);

  React.useEffect(() => {
    setCompareCandIdx(0);
    setSpeakerPos(0);
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
  }, [example.item_id]);

  // 1. Vectorisation: interactive raster-vs-SVG wipe slider via strata-react Compare!
  if (exp.id === "vectorise-plates" && example.input_media) {
    const svgOutputs = example.outputs.filter((o) => o.media);
    const chosen = svgOutputs[compareCandIdx] ?? svgOutputs[0];
    return (
      <div className="space-y-4 rounded-surface border border-border bg-card p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="type-label text-foreground">Source Raster vs Vectorised SVG ({example.item_id})</h3>
            <p className="type-caption text-muted-foreground">
              Drag the divider to compare pixel fidelity and vector cleanliness.
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {svgOutputs.map((o, idx) => (
              <button
                key={o.candidate}
                type="button"
                onClick={() => setCompareCandIdx(idx)}
                className={`rounded-control border px-2.5 py-1 font-mono type-caption ${
                  idx === compareCandIdx
                    ? "border-primary bg-primary text-primary-foreground"
                    : "border-border bg-background text-foreground hover:bg-muted"
                }`}
              >
                {o.candidate}
              </button>
            ))}
          </div>
        </div>

        {chosen?.media && (
          <>
            <Compare
              label={`Compare ${example.item_id} raster vs ${chosen.candidate}`}
              blind={false}
              missing="Preview unavailable"
              mode={compareMode}
              onModeChange={setCompareMode}
              a={{
                id: "source",
                label: "Source raster",
                media: { kind: "image", src: assetUrl(example.input_media), alt: `${example.item_id} source plate` },
              }}
              b={{
                id: chosen.candidate,
                label: chosen.candidate,
                media: { kind: "image", src: assetUrl(chosen.media), alt: `${chosen.candidate} SVG output` },
              }}
            />
            <div className="flex flex-wrap gap-4 font-mono type-caption text-muted-foreground">
              {chosen.bytes !== null && <span>Size: {(chosen.bytes / 1024).toFixed(1)} KB</span>}
              {chosen.nodes !== null && <span>Nodes: {chosen.nodes}</span>}
              {chosen.paths !== null && <span>Paths: {chosen.paths}</span>}
              {chosen.run_s !== null && <span>Time: {chosen.run_s.toFixed(2)} s</span>}
            </div>
          </>
        )}
      </div>
    );
  }

  // 2. Diarisation: interactive SpeakerTimeline comparing reference turns vs model predictions!
  if (exp.id === "diarize-vhs-mix" && example.reference_turns) {
    const refTurns: SpeakerTurn[] = example.reference_turns.map(([start, end, speaker], i) => ({
      id: `ref-${i}`,
      start,
      end,
      speaker,
    }));
    const references: SpeakerReference[] = example.outputs
      .filter((o) => Array.isArray(o.turns) && o.turns.length > 0)
      .map((o) => ({
        id: o.candidate,
        label: o.candidate,
        turns: o.turns!.map((t, i) => ({
          id: `${o.candidate}-${i}`,
          start: t.start,
          end: t.end,
          speaker: t.speaker,
        })),
      }));
    const maxT = Math.max(
      10,
      ...refTurns.map((t) => t.end),
      ...references.flatMap((r) => r.turns.map((t) => t.end)),
    );
    return (
      <div className="space-y-3 rounded-surface border border-border bg-card p-5">
        <div className="space-y-1">
          <h3 className="type-label text-foreground">Speaker Turn Alignment ({example.item_id})</h3>
          <p className="type-caption text-muted-foreground">
            Reference speaker lanes on top; candidate diarisation predictions shown read-only below. Play the clip or
            click anywhere on the timeline to seek.
          </p>
        </div>
        {example.input_media && (
          <audio
            ref={audioRef}
            controls
            src={assetUrl(example.input_media)}
            onTimeUpdate={(e) => setSpeakerPos(e.currentTarget.currentTime)}
            className="w-full"
          />
        )}
        <SpeakerTimeline
          label={`Speaker turns for ${example.item_id}`}
          turns={refTurns}
          onChange={() => {}}
          references={references}
          to={Math.ceil(maxT)}
          zoom={14}
          position={speakerPos}
          onPositionChange={(t) => {
            setSpeakerPos(t);
            if (audioRef.current && Math.abs(audioRef.current.currentTime - t) > 0.15) {
              audioRef.current.currentTime = t;
            }
          }}
          follow
          legend={false}
        />
      </div>
    );
  }

  // 3. Image generation: prompt + side-by-side generated 1 MP gallery!
  if (exp.id === "image-models") {
    return (
      <div className="space-y-4 rounded-surface border border-border bg-card p-5">
        <div>
          <span className="type-caption font-medium text-primary">Prompt ({example.item_id})</span>
          <p className="mt-1 type-body text-foreground">&ldquo;{example.prompt}&rdquo;</p>
        </div>
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {example.outputs
            .filter((o) => o.media)
            .map((o) => (
              <div key={o.candidate} className="overflow-hidden rounded-surface border border-border bg-background">
                <img
                  src={assetUrl(o.media!)}
                  alt={`${o.candidate} output for ${example.item_id}`}
                  loading="lazy"
                  className="aspect-square w-full object-cover"
                />
                <div className="flex items-center justify-between gap-2 p-2.5">
                  <span className="truncate type-label text-foreground">{o.candidate}</span>
                  <span className="font-mono type-caption text-muted-foreground">
                    {o.run_s !== null ? `${o.run_s.toFixed(1)}s` : ""}
                  </span>
                </div>
              </div>
            ))}
        </div>
      </div>
    );
  }

  // 4. Text / Audio / OCR / Image-kind general rich inspector
  return (
    <div className="space-y-4 rounded-surface border border-border bg-card p-5">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-2">
          <h3 className="type-label text-foreground">Item: {example.item_id}</h3>
          {example.input_text && <p className="type-body-sm text-foreground">&ldquo;{example.input_text}&rdquo;</p>}
          {example.reference_kind && (
            <div className="type-caption text-muted-foreground">
              Ground truth kind: <strong className="text-foreground">{example.reference_kind}</strong>
            </div>
          )}
        </div>
      </div>

      {/* Input media (page scan, cropped plate, or audio clip) */}
      {example.input_media &&
        (/\.(flac|wav|mp3|ogg|opus|m4a)$/i.test(example.input_media) ? (
          <audio controls src={assetUrl(example.input_media)} className="w-full" />
        ) : (
          <img
            src={assetUrl(example.input_media)}
            alt={`Input for ${example.item_id}`}
            className="max-h-96 rounded-control border border-border object-contain"
          />
        ))}

      {/* Candidate outputs */}
      <div className="space-y-3">
        {example.outputs.map((o) => (
          <div key={o.candidate} className="rounded-control border border-border bg-surface-sunken p-3.5 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="type-label text-foreground">{o.candidate}</span>
                <span className="font-mono type-caption text-muted-foreground">{o.model}</span>
              </div>
              <div className="flex items-center gap-2 font-mono type-caption text-muted-foreground">
                {o.kind && (
                  <Status tone={o.kind === example.reference_kind ? "success" : "danger"}>{o.kind}</Status>
                )}
                {o.run_s !== null && <span>{o.run_s.toFixed(2)} s</span>}
              </div>
            </div>

            {o.media && /\.(flac|wav|mp3|ogg|opus|m4a)$/i.test(o.media) && (
              <audio controls src={assetUrl(o.media)} className="w-full" />
            )}

            {example.reference_text && o.text && (
              <CompareText
                label={`${o.candidate} vs reference`}
                blind={false}
                a={{ id: "ref", label: "Reference", media: { kind: "text", text: example.reference_text } }}
                b={{ id: o.candidate, label: o.candidate, media: { kind: "text", text: o.text } }}
              />
            )}

            {!example.reference_text && o.text && (
              <pre className="whitespace-pre-wrap font-mono type-caption text-foreground">{o.text}</pre>
            )}

            {o.error && <div className="type-caption text-danger">Error: {o.error}</div>}
          </div>
        ))}
      </div>
    </div>
  );
}
