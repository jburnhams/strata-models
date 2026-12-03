import { ShieldCheck } from "lucide-react";
import { Status } from "strata-react";
import type { ReleaseManifest } from "../types";

export function MethodsPage({ manifest }: { manifest: ReleaseManifest }) {
  return (
    <div className="space-y-8">
      <div className="space-y-2">
        <h1 className="type-title text-foreground">Methodology & Publication Policy</h1>
        <p className="max-w-3xl type-body text-muted-foreground">
          Every number on this site is generated directly from strata-models&apos; evaluation engine. Nothing is hand-copied
          into prose, and no experiment is promoted without paired comparisons, uncertainty intervals, and guardrails.
        </p>
      </div>

      <section className="rounded-surface border border-border bg-card p-6 space-y-3">
        <h2 className="type-heading text-foreground">Statistical Protocol</h2>
        <ul className="list-disc space-y-1.5 pl-5 type-body-sm text-muted-foreground">
          <li>
            <strong className="text-foreground">Paired comparisons:</strong> Each candidate is compared with the
            baseline on the exact subset of items both finished. Sampled candidates are compared on their sample only.
          </li>
          <li>
            <strong className="text-foreground">95% uncertainty intervals:</strong> Proportions use Wilson score
            intervals; means and corpus rates (WER, CER, DER) use percentile bootstrapping over items (4,000 resamples).
          </li>
          <li>
            <strong className="text-foreground">Significance & multiplicity:</strong> Paired differences use sign-flip
            permutation tests (exact McNemar for binary outcomes) with Holm correction across candidates.
          </li>
          <li>
            <strong className="text-foreground">Adoption rule:</strong> &ldquo;Adopt&rdquo; requires the 95% interval to
            clear zero on the better side, the improvement to meet the predeclared <code className="font-mono">min_effect</code>,
            and every guardrail (failure rate, latency, RTF, WER) to hold.
          </li>
          <li>
            <strong className="text-foreground">Blind judging:</strong> Tasks without scalar ground truth (image
            generation, SVG vectorisation) use blind A/B human pairwise judging analysed with Bradley–Terry strengths;
            model judges are tracked separately alongside people and never counted as human verdicts.
          </li>
        </ul>
      </section>

      <section className="rounded-surface border border-border bg-card p-6 space-y-3">
        <h2 className="type-heading text-foreground">Cost & Execution Basis</h2>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left type-body-sm">
            <thead>
              <tr className="border-b border-border bg-surface-sunken type-caption text-muted-foreground">
                <th className="px-3 py-2 font-medium">Execution basis</th>
                <th className="px-3 py-2 font-medium">How it is measured and reported</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border text-muted-foreground">
              <tr>
                <td className="px-3 py-2 font-medium text-foreground">Local GPU / CPU</td>
                <td className="px-3 py-2">Per-item model run time (warm), load time reported apart, peak VRAM via nvidia-smi.</td>
              </tr>
              <tr>
                <td className="px-3 py-2 font-medium text-foreground">Cloud API (billed)</td>
                <td className="px-3 py-2">Measured ledger spend with token counts, cache hits, and batch discounts.</td>
              </tr>
              <tr>
                <td className="px-3 py-2 font-medium text-foreground">Subscription quota</td>
                <td className="px-3 py-2">Tracked as quota units, never plotted as $0.00 free inference on cost frontiers.</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section className="rounded-surface border border-border bg-card p-6 space-y-3">
        <div className="flex items-center gap-2">
          <ShieldCheck className="size-5 text-success" />
          <h2 className="type-heading text-foreground">Default-Deny Privacy & Licensing Boundary</h2>
        </div>
        <p className="type-body-sm text-muted-foreground">
          Because strata-models also runs on private home archives (family photos, faces, home VHS tapes, personal
          correspondence), this public site is generated via a strict default-deny allowlist (
          <code className="font-mono">publication/approved.toml</code>).
        </p>
        <ul className="list-disc space-y-1 pl-5 type-body-sm text-muted-foreground">
          <li>Mixed book-plate datasets are filtered by item prefix to 19th-century public-domain scans only.</li>
          <li>Raster images are re-encoded without EXIF/metadata; SVGs are sanitized against scripts and remote URLs.</li>
          <li>Automated release validation scans every staged file for home paths, tokens, forbidden prefixes, and broken checksums.</li>
        </ul>
      </section>

      <section className="rounded-surface border border-border bg-card p-6 space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="type-heading text-foreground">Current Release Manifest</h2>
          <Status tone="info">{manifest.release_id}</Status>
        </div>
        <p className="font-mono type-caption text-muted-foreground">
          Exported {manifest.exported_at} · commit {manifest.code_revision} · {Object.keys(manifest.files).length} SHA-256
          verified artifacts
        </p>
      </section>
    </div>
  );
}
