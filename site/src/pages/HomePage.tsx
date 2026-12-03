import * as React from "react";
import { Link } from "react-router";
import { ArrowRight, Cpu, Layers, ShieldCheck } from "lucide-react";
import { Metric, MetricStrip, PipelineDiagram, Status, type PipelineStage, type PipelineStep } from "strata-react";
import { GartnerQuadrant } from "../components/GartnerQuadrant";
import { ShowcaseCarousel } from "../components/ShowcaseCarousel";
import type { ArchitectureSnapshot, CapabilityRecord, ReleaseManifest } from "../types";

type HomePageProps = {
  manifest: ReleaseManifest;
  capabilities: CapabilityRecord[];
  architecture: ArchitectureSnapshot;
};

const STAGE_EXPLANATIONS: Record<string, string> = {
  apps: "Client apps (strata-stills, strata-scan, strata-reels, strata-360, bright-horizons) request logical roles through a stdlib-only client with graceful fallback when the service is offline.",
  queue: "One PostgreSQL-backed priority queue (high, normal, low for evals). Within a priority band, already-loaded models run first unless a job has waited longer than max_skip_s.",
  gpu: "Owns the single local GPU: tracks real resident VRAM with nvidia-smi, evicts least-recently-used models to make room, and grants exclusive heartbeat leases for heavy external kernels.",
  cpu: "Zero-VRAM classical runtimes (Tesseract, Potrace, FFmpeg, Pageclean) run concurrently without blocking GPU inference.",
  wait: "Cloud API models (Claude, Gemini, OpenAI) run in the wait lane so multiple calls batch cleanly while their token counts and spend are logged to the expenditure ledger.",
  evals: "Every experiment freezes its question, baseline, primary metric, minimum worthwhile effect and guards, then computes paired bootstrap CIs, Holm-adjusted p-values, and blind pairwise judgments.",
};

export function HomePage({ manifest, capabilities, architecture }: HomePageProps) {
  const [selectedStage, setSelectedStage] = React.useState<string>("gpu");
  const domains = Array.from(new Set(capabilities.map((c) => c.domain)));

  const archSteps: PipelineStep[] = [
    {
      id: "apps",
      label: "Client Apps",
      subtitle: "Ask for roles, not weights",
      metrics: [{ label: "Roles", value: String(architecture.roles.length) }],
      edgeLabel: "role + params",
    },
    {
      id: "queue",
      label: "Priority Queue",
      subtitle: "high · normal · low (evals)",
      metrics: [{ label: "Models", value: String(architecture.models.length) }],
      edgeLabel: "dispatch",
    },
    {
      id: "lanes",
      groupLabel: "Execution lanes (one GPU owner)",
      parallel: architecture.lanes.map((lane) => ({
        id: lane.id,
        label: lane.label,
        subtitle: lane.subtitle,
        status: lane.id === "gpu" ? { label: "VRAM-managed", tone: "info" as const } : undefined,
        metrics: lane.metrics,
      })),
      edgeLabel: "cached outputs",
    },
    {
      id: "evals",
      label: "Eval & Spend Engine",
      subtitle: "Paired CIs · Holm · Blind A/B",
      status: { label: "Allowlisted export", tone: "success" },
      metrics: [{ label: "Public evals", value: String(manifest.counts.experiments) }],
    },
  ];

  const handleStageSelect = (stage: PipelineStage) => setSelectedStage(stage.id);

  return (
    <div className="space-y-10">
      {/* Productised Hero */}
      <section className="rounded-surface border border-border bg-card p-6 md:p-8">
        <div className="flex flex-wrap items-center gap-2">
          <Status tone="info">Eval-guided · Best-in-breed</Status>
          <Status tone="neutral">{`Release ${manifest.release_id}`}</Status>
          <Status tone="success">Local GPU + Cloud API + Classical</Status>
        </div>

        <h1 className="mt-4 max-w-4xl type-display text-foreground">
          Eval-Guided Best-in-Breed Models
        </h1>

        <p className="mt-3 max-w-3xl type-body text-muted-foreground">
          <strong>strata-models</strong> is the single GPU owner and model router behind an entire suite of local
          media, document, and speech apps. Apps never hardcode a model weight or provider — they ask for a{" "}
          <em>capability</em>, and every default is earned through paired, guardrailed experiments with blind human
          judging and full cost/VRAM accounting.
        </p>

        <div className="mt-5 flex flex-wrap gap-3">
          <Link
            to="/capabilities"
            className="inline-flex items-center gap-1.5 rounded-control bg-primary px-4 py-2 type-label text-primary-foreground transition-state hover:opacity-90"
          >
            Explore all {manifest.counts.capabilities_total} capabilities
            <ArrowRight className="size-4" />
          </Link>
          <Link
            to="/methods"
            className="inline-flex items-center gap-1.5 rounded-control border border-border bg-background px-4 py-2 type-label text-foreground transition-state hover:bg-muted"
          >
            Statistical protocol
          </Link>
          <a
            href="https://github.com/jburnhams/strata-models"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 rounded-control border border-border bg-background px-4 py-2 type-label text-foreground transition-state hover:bg-muted"
          >
            GitHub repo
          </a>
        </div>

        <div className="mt-6 border-t border-border pt-5">
          <MetricStrip label="Atlas summary">
            <Metric
              label="Capabilities"
              value={`${manifest.counts.capabilities_evaluated} / ${manifest.counts.capabilities_total}`}
            />
            <Metric label="Public experiments" value={String(manifest.counts.experiments)} />
            <Metric label="A/B examples" value={String(manifest.counts.examples)} />
            <Metric label="Registry roles" value={String(architecture.roles.length)} />
          </MetricStrip>
        </div>
      </section>

      {/* Interactive A/B Slideshow — Front and Centre! */}
      <ShowcaseCarousel />

      {/* Gartner-style Best-in-Breed Evidence Quadrant */}
      <GartnerQuadrant />

      {/* Short Editorial Prose: Why Eval-Guided Routing Matters */}
      <section className="grid gap-4 md:grid-cols-3">
        <article className="rounded-surface border border-border bg-card p-5 space-y-2">
          <span className="type-caption font-medium text-primary">01 · Decoupled Roles</span>
          <h3 className="type-heading text-foreground">Apps Ask for Capabilities, Not Weights</h3>
          <p className="type-body-sm text-muted-foreground">
            When an experiment proves Nemotron 3 cuts speaker confusion to 0.0% at 6× the speed of pyannote, switching
            one role binding upgrades every downstream app without touching a line of application code.
          </p>
        </article>
        <article className="rounded-surface border border-border bg-card p-5 space-y-2">
          <span className="type-caption font-medium text-primary">02 · Local-First Economics</span>
          <h3 className="type-heading text-foreground">Cloud Escalation Only When Earned</h3>
          <p className="type-body-sm text-muted-foreground">
            On 1 MP image generation, Gemini Flash Image wins +50 pts blind preference over local FLUX.3 Klein —
            proving where API spend pays off. On book-plate classification we publish the failures too: hosted and VLM
            runs that errored out are shown as failed, not hidden.
          </p>
        </article>
        <article className="rounded-surface border border-border bg-card p-5 space-y-2">
          <span className="type-caption font-medium text-primary">03 · Guardrails & Eyes</span>
          <h3 className="type-heading text-foreground">No Silent Failures, No Cherry-Picking</h3>
          <p className="type-body-sm text-muted-foreground">
            Every adoption requires clearing a predeclared minimum effect, passing latency/failure guardrails, and
            surviving paired bootstrap CIs — paired with inspectable A/B samples so you can judge the outputs yourself.
          </p>
        </article>
      </section>

      {/* Interactive Architecture Explorer */}
      <section className="space-y-4">
        <div className="flex items-center gap-2">
          <Cpu className="size-5 text-primary" />
          <h2 className="type-heading text-foreground">System Architecture</h2>
        </div>
        <p className="max-w-3xl type-body-sm text-muted-foreground">
          {architecture.summary} Click any stage below to inspect how roles, scheduling, VRAM budgets, and empirical
          evaluations fit together.
        </p>

        <PipelineDiagram
          label="strata-models runtime & evaluation architecture"
          note="Select a stage to inspect its design role"
          steps={archSteps}
          selectedId={selectedStage}
          onSelect={handleStageSelect}
        />

        {STAGE_EXPLANATIONS[selectedStage] && (
          <div className="rounded-surface border border-border bg-surface-sunken px-4 py-3 type-body-sm text-foreground">
            <span className="font-medium text-primary">Selected stage ({selectedStage}): </span>
            {STAGE_EXPLANATIONS[selectedStage]}
          </div>
        )}
      </section>

      {/* Full Capabilities by Domain */}
      <section className="space-y-4">
        <div className="flex items-baseline justify-between gap-2">
          <div className="flex items-center gap-2">
            <Layers className="size-5 text-primary" />
            <h2 className="type-heading text-foreground">All Capabilities by Domain</h2>
          </div>
          <Link to="/capabilities" className="type-caption font-medium text-primary hover:underline">
            Filter & search all {capabilities.length} →
          </Link>
        </div>
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {domains.map((domain) => {
            const domainCaps = capabilities.filter((c) => c.domain === domain);
            return (
              <div key={domain} className="rounded-surface border border-border bg-card p-4">
                <h3 className="type-label text-foreground">{domain}</h3>
                <ul className="mt-3 divide-y divide-border">
                  {domainCaps.map((cap) => {
                    const firstExp = cap.experiments[0];
                    return (
                      <li key={cap.id} className="py-2.5 first:pt-0 last:pb-0">
                        <div className="flex items-baseline justify-between gap-2">
                          {firstExp ? (
                            <Link
                              to={`/experiments/${firstExp}`}
                              className="type-body-sm font-medium text-foreground hover:text-primary hover:underline"
                            >
                              {cap.title}
                            </Link>
                          ) : (
                            <span className="type-body-sm font-medium text-foreground">{cap.title}</span>
                          )}
                          {cap.experiments.length > 0 ? (
                            <Status tone="success">{`${cap.experiments.length} eval${cap.experiments.length === 1 ? "" : "s"}`}</Status>
                          ) : (
                            <span className="font-mono type-caption text-muted-foreground">
                              {cap.configured_models?.[0]?.model ?? "catalogue"}
                            </span>
                          )}
                        </div>
                        <p className="mt-0.5 type-caption text-muted-foreground">{cap.task_contract}</p>
                      </li>
                    );
                  })}
                </ul>
              </div>
            );
          })}
        </div>
      </section>

      {/* Privacy & evidence guarantee footer callout */}
      <section className="flex flex-wrap items-start gap-3 rounded-surface border border-border bg-surface-sunken p-4">
        <ShieldCheck className="mt-0.5 size-5 shrink-0 text-success" />
        <div className="space-y-1">
          <div className="type-label text-foreground">Default-deny public boundary</div>
          <p className="type-caption text-muted-foreground">
            This site is a read-only static export generated locally from allowlisted public/synthetic datasets. Personal
            photos, children&apos;s faces, private home videos, correspondence, personal voice clones, and in-copyright
            book scans are strictly excluded and verified by automated privacy checks on every release.
          </p>
        </div>
      </section>
    </div>
  );
}
