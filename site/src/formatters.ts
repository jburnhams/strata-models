import type { Tone } from "strata-react";
import type { MetricSpec } from "./types";

export function isLowerBetter(metricId: string, spec?: MetricSpec): boolean {
  if (spec?.better === "lower") return true;
  if (spec?.better === "higher") return false;
  if (spec?.lower_is_better !== undefined) return spec.lower_is_better;
  if (spec?.higher_is_better !== undefined) return !spec.higher_is_better;
  return /^(cer|wer|tts_wer|der|latency|rtf|cost|failed|vec_kb|vec_nodes|pace_spread|fit_err|max_pause_s|peak_vram|mae)/i.test(
    metricId,
  );
}

export function formatMetricValue(value: number | null | undefined, metricId: string, spec?: MetricSpec): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  const unit = spec?.unit ?? "";
  if (unit === "%" || /^(cer|wer|der|failed|vec_ssim|vec_ink_f1|judged|kind_acc|group_acc|tts_wer)/i.test(metricId)) {
    return `${(value * 100).toFixed(1)}%`;
  }
  if (unit === "s" || /latency_s$/i.test(metricId)) {
    return `${value.toFixed(2)} s`;
  }
  if (unit === "$" || /cost_usd$/i.test(metricId)) {
    return value === 0 ? "$0.00" : `$${value.toFixed(4)}`;
  }
  if (/vec_kb$/i.test(metricId)) {
    return `${value.toFixed(1)} KB`;
  }
  if (/vec_nodes$/i.test(metricId)) {
    return `${Math.round(value)}`;
  }
  if (/vram/i.test(metricId)) {
    return `${value.toFixed(1)} GB`;
  }
  return value.toFixed(3);
}

export function formatEffectDelta(value: number, metricId: string, spec?: MetricSpec): string {
  const unit = spec?.unit ?? "";
  const sign = value > 0 ? "+" : "";
  if (unit === "%" || /^(cer|wer|der|failed|vec_ssim|vec_ink_f1|judged|kind_acc|group_acc|tts_wer)/i.test(metricId)) {
    return `${sign}${(value * 100).toFixed(1)} pts`;
  }
  if (unit === "s" || /latency_s$/i.test(metricId)) {
    return `${sign}${value.toFixed(2)} s`;
  }
  return `${sign}${value.toFixed(2)}`;
}

export function verdictTone(verdict: string | undefined): Tone {
  switch (verdict) {
    case "adopt":
      return "success";
    case "reject":
      return "danger";
    case "unclear":
      return "warning";
    case "baseline":
      return "neutral";
    default:
      return "info";
  }
}

export function verdictLabel(verdict: string | undefined): string {
  if (!verdict) return "Evaluated";
  return verdict.charAt(0).toUpperCase() + verdict.slice(1);
}

export function reproducibilityBadge(level: string): { label: string; tone: Tone } {
  switch (level) {
    case "reproducible":
      return { label: "Reproducible", tone: "success" };
    case "reproducible_external":
      return { label: "Reproducible (external access)", tone: "info" };
    case "auditable_aggregate":
      return { label: "Auditable aggregate", tone: "warning" };
    default:
      return { label: "Exploratory", tone: "neutral" };
  }
}
