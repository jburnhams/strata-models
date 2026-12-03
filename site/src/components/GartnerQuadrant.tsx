import * as React from "react";
import { Link } from "react-router";
import { ArrowRight } from "lucide-react";
import { ScatterFrontier, Status, type ScatterPoint } from "strata-react";

type QuadrantItem = {
  id: string;
  experimentId: string;
  name: string;
  capability: string;
  baseline: string;
  group: string;
  efficiency: number;
  impact: number;
  summary: string;
  verdict: string;
};

const QUADRANT_ITEMS: QuadrantItem[] = [
  {
    id: "diarize",
    experimentId: "diarize-vhs-mix",
    name: "Nemotron 3",
    capability: "Speaker Diarisation",
    baseline: "pyannote-community-1",
    group: "Local GPU",
    efficiency: 92,
    impact: 88,
    summary: "Cuts DER from 10.9% to 6.3% (-4.6 pts, p < 0.001) with 0.0% speaker confusion, 6× faster in <1 GB VRAM.",
    verdict: "Best-in-breed local",
  },
  {
    id: "transcribe",
    experimentId: "transcribe-en",
    name: "Whisper large-v3-turbo",
    capability: "English ASR",
    baseline: "whisper-large-v3",
    group: "Local GPU",
    efficiency: 85,
    impact: 78,
    summary: "Greedy beam-1 decoding beats large-v3 by 1.66–1.91 pts WER on LibriSpeech while running well inside the 2× latency guard.",
    verdict: "Best-in-breed local",
  },
  {
    id: "speak",
    experimentId: "speak-pace",
    name: "Kokoro Lewis 160",
    capability: "Narration TTS",
    baseline: "kokoro-lewis",
    group: "Local GPU",
    efficiency: 90,
    impact: 82,
    summary: "Cuts narration pace spread by 8.68 pts while heavier neural/cloned TTS engines trip the 4× RTF or 1.5× WER guards.",
    verdict: "Best-in-breed local",
  },
  {
    id: "image-kind",
    experimentId: "image-kind",
    name: "Qwen 3.5 9B VL",
    capability: "Plate Classification",
    baseline: "rules / CLIP",
    group: "Local GPU",
    efficiency: 74,
    impact: 86,
    summary: "Reaches 80% fine-kind accuracy across 20 illustration types — tying Claude Opus locally at $0 marginal API cost.",
    verdict: "Best-in-breed local",
  },
  {
    id: "image-gen",
    experimentId: "image-models",
    name: "Gemini Flash Image",
    capability: "1 MP Image Gen",
    baseline: "flux3-klein",
    group: "Cloud API",
    efficiency: 36,
    impact: 91,
    summary: "Wins +50.0 pts blind human preference over local FLUX.3 Klein — a clear case where cloud API escalation earns its cost.",
    verdict: "Cloud escalation",
  },
  {
    id: "ocr",
    experimentId: "ocr-pages",
    name: "Tesseract + VLM",
    capability: "Historical OCR",
    baseline: "tesseract-eng",
    group: "Hybrid pipeline",
    efficiency: 58,
    impact: 72,
    summary: "Classical Tesseract supplies exact line bounding boxes; a VLM second pass repairs historical print defects and ligatures.",
    verdict: "Hybrid pipeline",
  },
];

const POINTS: ScatterPoint[] = QUADRANT_ITEMS.map((item) => ({
  id: item.id,
  label: item.name,
  group: item.group,
  values: { eff: item.efficiency, gain: item.impact },
  note: item.summary,
  status: { label: item.verdict, tone: item.efficiency >= 50 ? "success" : "info" },
}));

export function GartnerQuadrant() {
  const [selectedId, setSelectedId] = React.useState<string>(QUADRANT_ITEMS[0]!.id);
  const selected = QUADRANT_ITEMS.find((i) => i.id === selectedId) ?? QUADRANT_ITEMS[0]!;

  return (
    <section className="grid gap-6 lg:grid-cols-12 lg:items-stretch">
      <div className="lg:col-span-8">
        <ScatterFrontier
          label="Best-in-Breed Evidence Quadrant"
          showFrontier={false}
          points={POINTS}
          selectedId={selectedId}
          onSelect={(pt) => {
            if (pt) setSelectedId(pt.id);
          }}
          xAxis={{
            id: "eff",
            label: "Editorial local efficiency score (0–100)",
            direction: "higher",
            format: (v) => `${v}`,
          }}
          yAxis={{
            id: "gain",
            label: "Editorial quality impact score (0–100)",
            direction: "higher",
            format: (v) => `${v}`,
          }}
          quadrants={{
            xSplit: 50,
            ySplit: 50,
            highlight: "topRight",
            labels: {
              topLeft: "CLOUD / HEAVY ESCALATION",
              topRight: "BEST-IN-BREED LEADERS",
              bottomLeft: "UNDERPOWERED",
              bottomRight: "CLASSICAL BASELINES",
            },
          }}
        />
      </div>

      <div className="flex flex-col justify-between rounded-surface border border-border bg-card p-5 lg:col-span-4">
        <div className="space-y-3">
          <div className="flex flex-wrap items-center gap-2">
            <Status tone={selected.efficiency >= 50 ? "success" : "info"}>{selected.verdict}</Status>
            <span className="type-caption text-muted-foreground">{selected.capability}</span>
          </div>
          <div>
            <h3 className="type-title text-foreground">{selected.name}</h3>
            <p className="mt-0.5 font-mono type-caption text-muted-foreground">beats baseline: {selected.baseline}</p>
          </div>
          <p className="type-body-sm text-muted-foreground">{selected.summary}</p>
        </div>

        <div className="mt-5 flex flex-wrap gap-2 border-t border-border pt-4">
          <Link
            to={`/experiments/${selected.experimentId}`}
            className="inline-flex items-center gap-1.5 rounded-control bg-primary px-3.5 py-2 type-label text-primary-foreground transition-state hover:opacity-90"
          >
            Inspect full evidence
            <ArrowRight className="size-4" />
          </Link>
          <Link
            to={`/experiments/${selected.experimentId}?tab=examples`}
            className="inline-flex items-center gap-1.5 rounded-control border border-border bg-background px-3.5 py-2 type-label text-foreground transition-state hover:bg-muted"
          >
            See A/B examples
          </Link>
        </div>
      </div>
    </section>
  );
}
