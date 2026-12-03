export type ManifestExperiment = {
  id: string;
  title: string;
  capability_id: string;
  domain: string;
  question: string;
  role: string;
  baseline: string;
  primary_metric: string | null;
  reproducibility: string;
  license: string;
  featured: boolean;
  featured_summary: string;
  dataset_name: string;
  total_items: number;
  public_items: number;
  candidate_count: number;
  adopted: string[];
  example_count: number;
  computed_at: number | null;
};

export type ReleaseManifest = {
  schema_version: number;
  release_id: string;
  site_title: string;
  code_revision: string;
  exported_at: string;
  counts: {
    capabilities_evaluated: number;
    capabilities_total: number;
    experiments: number;
    examples: number;
  };
  experiments: ManifestExperiment[];
  files: Record<string, string>;
};

export type CapabilityRecord = {
  id: string;
  title: string;
  domain: string;
  task_contract: string;
  input_type: string;
  output_type: string;
  roles: string[];
  configured_models?: Array<{ role: string; model: string }>;
  primary_metrics: string[];
  evidence_note?: string;
  experiments: string[];
};

export type ArchitectureSnapshot = {
  schema_version: number;
  summary: string;
  lanes: Array<{
    id: string;
    label: string;
    subtitle: string;
    metrics: Array<{ label: string; value: string }>;
  }>;
  roles: Array<{
    id: string;
    model: string | null;
    description: string;
    apps: string[];
  }>;
  models: Array<{
    id: string;
    runtime: string;
    roles: string[];
    vram_gb: number | null;
    licence: string;
    note: string;
  }>;
};

export type MetricSpec = {
  unit?: string;
  better?: "lower" | "higher" | string;
  lower_is_better?: boolean;
  higher_is_better?: boolean;
  description?: string;
  kind?: string;
};

export type MetricReading = {
  value: number | null;
  low?: number | null;
  high?: number | null;
  n?: number;
};

export type CandidateSummary = {
  done?: number;
  compared?: number;
  sample?: number | null;
  failed?: number;
  load_s?: number | null;
  metrics?: Record<string, MetricReading>;
};

export type PairedComparison = {
  n?: number;
  items?: number;
  mean_a?: number | null;
  mean_b?: number | null;
  diff?: number | null;
  low?: number | null;
  high?: number | null;
  p?: number | null;
  p_holm?: number | null;
  improves?: boolean;
};

export type CandidateDef = {
  name: string;
  model: string | null;
  params: Record<string, unknown>;
  options: Record<string, unknown>;
  note: string;
  steps: Array<Record<string, unknown>>;
  items: number | null;
};

export type ExampleOutput = {
  candidate: string;
  model: string;
  run_s: number | null;
  error: string | null;
  text: string | null;
  kind: string | null;
  turns: Array<{ start: number; end: number; speaker: string }> | null;
  duration: number | null;
  bytes: number | null;
  nodes: number | null;
  paths: number | null;
  peak_vram_mb: number | null;
  media: string | null;
};

export type ExperimentExample = {
  item_id: string;
  tags: Record<string, unknown>;
  prompt: string | null;
  input_text: string | null;
  reference_text: string | null;
  reference_kind: string | null;
  reference_turns: Array<[number, number, string]> | null;
  input_media: string | null;
  outputs: ExampleOutput[];
};

export type ExperimentDetail = {
  schema_version: number;
  id: string;
  title: string;
  capability_id: string;
  domain: string;
  question: string;
  role: string;
  baseline: string;
  primary_metric: string | null;
  min_effect: number | null;
  guards: Record<string, number>;
  reproducibility: string;
  license: string;
  provenance: string;
  featured: boolean;
  featured_summary: string;
  computed_at: number | null;
  dataset: {
    name: string;
    version: string | null;
    total_items: number;
    public_items: number;
    filtered: boolean;
    item_id_prefixes: string[];
    description: string;
  };
  metrics: Record<string, MetricSpec>;
  candidates: CandidateDef[];
  results: Record<string, CandidateSummary>;
  comparisons: Record<string, Record<string, PairedComparison>>;
  decision: {
    winner?: string | null;
    per_candidate?: Record<string, { verdict?: string; why?: string; gain?: number | null }>;
  };
  judgments: Record<string, unknown>;
  human_judgments_on_public_items: number;
  latency_distributions: Record<string, { items: Array<{ id: string; value: number }>; missing: number }>;
  confusion_matrix: {
    candidate: string;
    labels: string[];
    column_labels?: string[];
    counts: number[][];
    n: number;
    accuracy: number | null;
  } | null;
  examples: ExperimentExample[];
  limitations: string[];
  reproduce: {
    setup: string;
    run: string;
    report: string;
    spec_path: string;
    code_revision: string;
  };
};
