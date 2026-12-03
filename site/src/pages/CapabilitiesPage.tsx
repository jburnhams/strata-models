import * as React from "react";
import { Link } from "react-router";
import { Search } from "lucide-react";
import { Status } from "strata-react";
import { reproducibilityBadge } from "../formatters";
import type { CapabilityRecord, ReleaseManifest } from "../types";

type CapabilitiesPageProps = {
  manifest: ReleaseManifest;
  capabilities: CapabilityRecord[];
};

export function CapabilitiesPage({ manifest, capabilities }: CapabilitiesPageProps) {
  const [query, setQuery] = React.useState("");
  const [domain, setDomain] = React.useState<string>("All");
  const [evidenceFilter, setEvidenceFilter] = React.useState<"all" | "public" | "catalogue">("all");

  const domains = ["All", ...Array.from(new Set(capabilities.map((c) => c.domain)))];
  const expMap = React.useMemo(
    () => new Map(manifest.experiments.map((e) => [e.id, e])),
    [manifest.experiments],
  );

  const filtered = capabilities.filter((cap) => {
    if (domain !== "All" && cap.domain !== domain) return false;
    if (evidenceFilter === "public" && cap.experiments.length === 0) return false;
    if (evidenceFilter === "catalogue" && cap.experiments.length > 0) return false;
    if (!query.trim()) return true;
    const q = query.toLowerCase();
    return (
      cap.title.toLowerCase().includes(q) ||
      cap.task_contract.toLowerCase().includes(q) ||
      cap.domain.toLowerCase().includes(q) ||
      cap.roles.some((r) => r.toLowerCase().includes(q)) ||
      (cap.configured_models ?? []).some((m) => m.model.toLowerCase().includes(q))
    );
  });

  return (
    <div className="space-y-6">
      <div className="space-y-2">
        <h1 className="type-title text-foreground">Capabilities & Evaluations</h1>
        <p className="max-w-3xl type-body-sm text-muted-foreground">
          All {capabilities.length} capabilities across strata-models&apos; role registry. Capabilities with published
          empirical runs link directly to their evidence; capabilities evaluated only on private archives or configured
          without a public benchmark are labelled explicitly.
        </p>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {domains.map((d) => (
            <button
              key={d}
              type="button"
              onClick={() => setDomain(d)}
              className={`rounded-pill border px-3 py-1 type-caption transition-state ${
                domain === d
                  ? "border-primary bg-primary text-primary-foreground"
                  : "border-border bg-card text-foreground hover:bg-muted"
              }`}
            >
              {d}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-control border border-border bg-surface-sunken p-0.5">
            {(
              [
                ["all", `All (${capabilities.length})`],
                ["public", `Public evals (${capabilities.filter((c) => c.experiments.length > 0).length})`],
                ["catalogue", "No public eval"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setEvidenceFilter(key)}
                className={`rounded-control px-2.5 py-1 type-caption transition-state ${
                  evidenceFilter === key ? "bg-card font-medium text-foreground" : "text-muted-foreground hover:text-foreground"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <label className="relative flex items-center">
            <Search className="pointer-events-none absolute left-2.5 size-4 text-muted-foreground" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter capabilities, roles, or models..."
              className="rounded-control border border-border bg-background py-1.5 pr-3 pl-8 type-body-sm text-foreground focus-visible:outline-2 focus-visible:outline-ring"
            />
          </label>
        </div>
      </div>

      {/* Capability cards */}
      <div className="grid gap-4 md:grid-cols-2">
        {filtered.map((cap) => {
          const hasPublic = cap.experiments.length > 0;
          const isPrivate = !hasPublic && Boolean(cap.evidence_note?.toLowerCase().includes("private"));
          return (
            <div key={cap.id} className="flex flex-col justify-between rounded-surface border border-border bg-card p-5">
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="type-caption font-medium text-primary">{cap.domain}</span>
                  <Status tone={hasPublic ? "success" : isPrivate ? "warning" : "neutral"}>
                    {hasPublic ? "Public eval" : isPrivate ? "Private eval only" : "Catalogue"}
                  </Status>
                </div>
                <h2 className="mt-1.5 type-heading text-foreground">{cap.title}</h2>
                <p className="mt-1.5 type-body-sm text-muted-foreground">{cap.task_contract}</p>

                <dl className="mt-3 grid grid-cols-2 gap-2 rounded-control bg-surface-sunken p-2.5 type-caption">
                  <div>
                    <dt className="text-muted-foreground">Input</dt>
                    <dd className="font-medium text-foreground">{cap.input_type}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Output</dt>
                    <dd className="font-medium text-foreground">{cap.output_type}</dd>
                  </div>
                </dl>

                {cap.configured_models && cap.configured_models.length > 0 && (
                  <div className="mt-3 flex flex-wrap gap-1.5">
                    {cap.configured_models.map((cm) => (
                      <span
                        key={cm.role}
                        className="rounded-control border border-border bg-background px-2 py-0.5 font-mono type-caption text-muted-foreground"
                      >
                        <span className="text-foreground">{cm.role}</span> → {cm.model}
                      </span>
                    ))}
                  </div>
                )}
              </div>

              <div className="mt-4 space-y-2 border-t border-border pt-3">
                {cap.experiments.length === 0 ? (
                  <div className="type-caption text-muted-foreground">
                    {cap.evidence_note || "Configured in registry; no public benchmark exported yet."}
                  </div>
                ) : (
                  cap.experiments.map((eid) => {
                    const exp = expMap.get(eid);
                    if (!exp) return null;
                    const repro = reproducibilityBadge(exp.reproducibility);
                    return (
                      <Link
                        key={eid}
                        to={`/experiments/${eid}`}
                        className="flex flex-wrap items-center justify-between gap-2 rounded-control border border-border bg-background px-3 py-2 transition-state hover:border-primary/60 hover:bg-accent/30"
                      >
                        <div>
                          <div className="type-label text-foreground">{exp.title}</div>
                          <div className="font-mono type-caption text-muted-foreground">
                            {exp.candidate_count} candidates · {exp.public_items} items · primary{" "}
                            {exp.primary_metric ?? "—"}
                          </div>
                        </div>
                        <div className="flex items-center gap-1.5">
                          {exp.adopted.length > 0 && <Status tone="success">{`Adopt: ${exp.adopted[0]}`}</Status>}
                          <Status tone={repro.tone}>{repro.label}</Status>
                        </div>
                      </Link>
                    );
                  })
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
