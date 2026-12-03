import * as React from "react";
import { Link } from "react-router";
import { ArrowRight } from "lucide-react";
import { BoxOverlay, Compare, SpecimenDeck, Status, useBoxes, type CompareMode, type SpecimenSlide } from "strata-react";
import { assetUrl, loadExperiment } from "../data";
import type { ExperimentDetail } from "../types";

export function ShowcaseCarousel() {
  const [compareMode, setCompareMode] = React.useState<CompareMode>("swipe");
  const [imgExp, setImgExp] = React.useState<ExperimentDetail | null>(null);
  const [ocrExp, setOcrExp] = React.useState<ExperimentDetail | null>(null);
  const [diarizeExp, setDiarizeExp] = React.useState<ExperimentDetail | null>(null);
  const [kindExp, setKindExp] = React.useState<ExperimentDetail | null>(null);
  const faceBoxState = useBoxes("face-1");

  React.useEffect(() => {
    loadExperiment("image-models").then(setImgExp).catch(() => {});
    loadExperiment("ocr-pages").then(setOcrExp).catch(() => {});
    loadExperiment("diarize-vhs-mix").then(setDiarizeExp).catch(() => {});
    loadExperiment("image-kind").then(setKindExp).catch(() => {});
  }, []);

  const imgExample =
    imgExp?.examples.find((e) => e.item_id === "style-watercolour") ??
    imgExp?.examples.find((e) => e.item_id === "architecture") ??
    imgExp?.examples[0];
  const imgBase = imgExample?.outputs.find((o) => o.candidate === "flux3-klein" && o.media);
  const imgWinner = imgExample?.outputs.find((o) => o.candidate === "gemini-flash-image" && o.media);

  const portraitExample = imgExp?.examples.find((e) => e.item_id === "portrait");
  const syntheticPortrait =
    portraitExample?.outputs.find((o) => o.candidate === "gemini-flash-image" && o.media) ??
    portraitExample?.outputs.find((o) => o.media);

  const ocrExample = ocrExp?.examples[0];
  const ocrBase = ocrExample?.outputs.find((o) => o.candidate === "tesseract");
  const ocrBest =
    ocrExample?.outputs.find((o) => o.candidate !== "tesseract" && o.text) ?? ocrExample?.outputs[1];

  const diarizeExample =
    diarizeExp?.examples.find((e) => e.item_id.includes("vhs") && e.input_media) ?? diarizeExp?.examples[0];

  const kindExample = kindExp?.examples.find((e) => e.reference_kind === "engraving") ?? kindExp?.examples[0];

  const pct = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(0)}%`);
  const kindRows = Object.entries(kindExp?.results ?? {})
    .filter(([, r]) => (r.done ?? 0) > 0)
    .map(([name, r]) => ({
      name,
      kind: pct(r.metrics?.kind_right?.value),
      group: pct(r.metrics?.group_right?.value),
      failed: pct(r.metrics?.failed?.value),
      sort: r.metrics?.kind_right?.value ?? -1,
    }))
    .sort((a, b) => b.sort - a.sort)
    .slice(0, 6);

  const slides: SpecimenSlide[] = [
    {
      id: "image-ab",
      label: "Image Gen A/B",
      content: (
        <div className="grid gap-6 lg:grid-cols-12 lg:items-center">
          <div className="lg:col-span-7">
            {imgBase?.media && imgWinner?.media ? (
              <Compare
                label="FLUX.3 Klein baseline vs Gemini Flash Image"
                blind={false}
                missing="Preview unavailable"
                mode={compareMode}
                onModeChange={setCompareMode}
                a={{
                  id: "flux3-klein",
                  label: "FLUX.3 Klein (local baseline)",
                  media: { kind: "image", src: assetUrl(imgBase.media), alt: "FLUX.3 Klein output" },
                }}
                b={{
                  id: "gemini-flash-image",
                  label: "Gemini Flash Image (adopted)",
                  media: { kind: "image", src: assetUrl(imgWinner.media), alt: "Gemini Flash Image output" },
                }}
              />
            ) : (
              <div className="flex h-64 items-center justify-center rounded-control bg-surface-sunken type-caption text-muted-foreground">
                Loading A/B specimen…
              </div>
            )}
          </div>
          <div className="space-y-3 lg:col-span-5">
            <div className="flex flex-wrap items-center gap-2">
              <Status tone="success">Adopt: gemini-flash-image</Status>
              <span className="font-mono type-caption text-muted-foreground">{imgExp?.human_judgments_on_public_items ?? "…"} blind A/B judgments</span>
            </div>
            <h3 className="type-heading text-foreground">Local 1 MP Diffusion vs Cloud Generation</h3>
            <p className="type-body-sm text-muted-foreground">
              Drag the divider across the 1 MP outputs. In blind human judging, Gemini Flash Image beat the local
              FLUX.3 Klein baseline by <strong>+50.0 pts</strong> (95% interval +25.8 to +50.0), while Qwen-Image 2.1
              Turbo lost by 31 pts and thinking-mode prompt expanders tripped the 2× latency guardrail.
            </p>
            {imgExample?.prompt && (
              <div className="rounded-control border border-border bg-surface-sunken p-3 type-caption text-muted-foreground">
                <span className="font-medium text-foreground">Prompt: </span>&ldquo;{imgExample.prompt}&rdquo;
              </div>
            )}
            <Link
              to="/experiments/image-models?tab=examples"
              className="inline-flex items-center gap-1.5 type-label text-primary hover:underline"
            >
              Inspect all 6 prompt galleries &amp; ForestPlot
              <ArrowRight className="size-4" />
            </Link>
          </div>
        </div>
      ),
    },
    ...(syntheticPortrait?.media
      ? [
          {
            id: "face-boxes",
            label: "Face & Landmark Boxes",
            content: (
              <div className="grid gap-6 lg:grid-cols-12 lg:items-center">
                <div className="lg:col-span-6">
                  <div className="relative mx-auto max-w-md overflow-hidden rounded-surface border border-border bg-surface-sunken">
                    <img
                      src={assetUrl(syntheticPortrait.media)}
                      alt="Synthetic AI-generated portrait illustrating face detection and 5-point landmarks"
                      className="block aspect-square w-full object-cover"
                    />
                    <BoxOverlay
                      label="Illustrative face detection box and 5-point ArcFace landmarks"
                      of={{ w: 1000, h: 1000 }}
                      state={faceBoxState}
                      fillLit={false}
                      boxes={[
                        {
                          id: "face-1",
                          label: "buffalo_l · 0.99 · real person · 5-point landmarks",
                          x: 300,
                          y: 160,
                          w: 400,
                          h: 500,
                          tone: "info",
                          points: [
                            { x: 420, y: 360, label: "Left eye" },
                            { x: 580, y: 360, label: "Right eye" },
                            { x: 500, y: 440, label: "Nose tip" },
                            { x: 440, y: 530, label: "Mouth left" },
                            { x: 560, y: 530, label: "Mouth right" },
                          ],
                        },
                      ]}
                    />
                  </div>
                </div>
                <div className="space-y-3 lg:col-span-6">
                  <div className="flex flex-wrap items-center gap-2">
                    <Status tone="info">Synthetic portrait · Zero private photos</Status>
                    <span className="font-mono type-caption text-muted-foreground">
                      roles: faces · face-judge · face-age
                    </span>
                  </div>
                  <h3 className="type-heading text-foreground">
                    Face Detection, 5-Point Landmarks &amp; Identity Verification
                  </h3>
                  <p className="type-body-sm text-muted-foreground">
                    strata-models runs a unified face pipeline across personal photo and VHS archives: InsightFace{" "}
                    <code className="font-mono">buffalo_l</code> locates faces and 5-point landmarks,{" "}
                    <code className="font-mono">face-kind</code> filters out statues/toys,{" "}
                    <code className="font-mono">adaface-ir101</code> scores identity preservation as an untouched judge,
                    and <code className="font-mono">mivolo-v2</code> estimates chronological age.
                  </p>
                  <div className="grid grid-cols-2 gap-2 rounded-control border border-border bg-surface-sunken p-3 font-mono type-caption">
                    <div>
                      <div className="text-muted-foreground">Detector</div>
                      <div className="text-foreground">buffalo_l (ArcFace 512-d)</div>
                    </div>
                    <div>
                      <div className="text-muted-foreground">Untouched Judge</div>
                      <div className="text-foreground">adaface-ir101-webface12m</div>
                    </div>
                    <div>
                      <div className="text-muted-foreground">Age Estimator</div>
                      <div className="text-foreground">mivolo-v2</div>
                    </div>
                    <div>
                      <div className="text-muted-foreground">Privacy Policy</div>
                      <div className="text-foreground">Real archives never exported</div>
                    </div>
                  </div>
                  <Link
                    to="/capabilities"
                    className="inline-flex items-center gap-1.5 type-label text-primary hover:underline"
                  >
                    Explore all 4 Face &amp; Identity capabilities
                    <ArrowRight className="size-4" />
                  </Link>
                </div>
              </div>
            ),
          },
        ]
      : []),
    {
      id: "ocr-ab",
      label: "Historical OCR A/B",
      content: (
        <div className="grid gap-6 lg:grid-cols-12 lg:items-center">
          <div className="lg:col-span-5">
            {ocrExample?.input_media ? (
              <img
                src={assetUrl(ocrExample.input_media)}
                alt="19th-century book page scan"
                className="mx-auto max-h-80 rounded-control border border-border object-contain"
              />
            ) : (
              <div className="h-64 rounded-control bg-surface-sunken" />
            )}
          </div>
          <div className="space-y-3 lg:col-span-7">
            <div className="flex flex-wrap items-center gap-2">
              <Status tone="info">Ward (1874) &amp; Collier (1828)</Status>
              <span className="font-mono type-caption text-muted-foreground">Public-domain 500 DPI scans</span>
            </div>
            <h3 className="type-heading text-foreground">When Classical OCR + VLM Correction Beats Both Alone</h3>
            <p className="type-body-sm text-muted-foreground">
              On foxed, skewed 19th-century typography, Tesseract preserves exact word/line bounding boxes for searchable
              PDFs, while a vision-language correction pass fixes broken ligatures and misread display type.
            </p>
            <div className="grid gap-3 md:grid-cols-2">
              <div className="rounded-control border border-border bg-surface-sunken p-3">
                <div className="type-caption font-medium text-muted-foreground">A: Tesseract (baseline)</div>
                <pre className="mt-1.5 max-h-32 overflow-hidden whitespace-pre-wrap font-mono type-caption text-foreground">
                  {(ocrBase?.text ?? "").slice(0, 260)}…
                </pre>
              </div>
              <div className="rounded-control border border-primary/40 bg-accent/30 p-3">
                <div className="type-caption font-medium text-primary">B: {ocrBest?.candidate ?? "VLM candidate"}</div>
                <pre className="mt-1.5 max-h-32 overflow-hidden whitespace-pre-wrap font-mono type-caption text-foreground">
                  {(ocrBest?.text ?? "").slice(0, 260)}…
                </pre>
              </div>
            </div>
            <Link
              to="/experiments/ocr-pages?tab=examples"
              className="inline-flex items-center gap-1.5 type-label text-primary hover:underline"
            >
              Open full word-by-word diff &amp; CER analysis
              <ArrowRight className="size-4" />
            </Link>
          </div>
        </div>
      ),
    },
    {
      id: "diarize-ab",
      label: "VHS Diarisation Audio",
      content: (
        <div className="grid gap-6 lg:grid-cols-12 lg:items-center">
          <div className="space-y-3 lg:col-span-7">
            <div className="space-y-3 rounded-surface border border-border bg-surface-sunken p-4">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono type-caption font-medium text-foreground">
                  {diarizeExample?.item_id ?? "conv-018-vhs"} · Simulated VHS audio (CC BY 4.0)
                </span>
                <Status tone="success">6× faster · &lt;1 GB VRAM</Status>
              </div>
              {diarizeExample?.input_media && (
                <audio controls src={assetUrl(diarizeExample.input_media)} className="w-full" />
              )}
              <div className="grid grid-cols-3 gap-2 pt-1 text-center font-mono">
                <div className="rounded-control border border-border bg-card p-2.5">
                  <div className="type-caption text-muted-foreground">pyannote (base)</div>
                  <div className="type-heading text-foreground">10.9%</div>
                  <div className="type-caption text-muted-foreground">4.5% confusion</div>
                </div>
                <div className="rounded-control border border-border bg-card p-2.5">
                  <div className="type-caption text-muted-foreground">DiariZen v2</div>
                  <div className="type-heading text-foreground">11.7%</div>
                  <div className="type-caption text-muted-foreground">6.75 s/clip</div>
                </div>
                <div className="rounded-control border border-success/50 bg-success-subtle p-2.5">
                  <div className="type-caption text-success">Nemotron 3</div>
                  <div className="type-heading text-success">6.3%</div>
                  <div className="type-caption text-success">0.0% confusion</div>
                </div>
              </div>
            </div>
          </div>
          <div className="space-y-3 lg:col-span-5">
            <Status tone="success">Adopt: nemotron-3 (-4.6 pts DER)</Status>
            <h3 className="type-heading text-foreground">Eliminating Speaker Confusion on Degraded Audio</h3>
            <p className="type-body-sm text-muted-foreground">
              Listen to the simulated VHS conversation clip. Nemotron 3 Diarization drops speaker confusion from 4.5% to{" "}
              <strong>0.0%</strong> while running 6× faster than pyannote in under 1 GB VRAM.
            </p>
            <Link
              to="/experiments/diarize-vhs-mix?tab=examples"
              className="inline-flex items-center gap-1.5 type-label text-primary hover:underline"
            >
              Open synced SpeakerTimeline &amp; DER breakdown
              <ArrowRight className="size-4" />
            </Link>
          </div>
        </div>
      ),
    },
    {
      id: "plate-kind",
      label: "Plate Classification",
      content: (
        <div className="grid gap-6 lg:grid-cols-12 lg:items-center">
          <div className="lg:col-span-5">
            {kindExample?.input_media ? (
              <img
                src={assetUrl(kindExample.input_media)}
                alt="1828 historical book plate"
                className="mx-auto max-h-72 rounded-control border border-border object-contain"
              />
            ) : (
              <div className="h-64 rounded-control bg-surface-sunken" />
            )}
          </div>
          <div className="space-y-3 lg:col-span-7">
            <div className="flex flex-wrap items-center gap-2">
              <Status tone="info">{`Measured on ${kindExp?.dataset.public_items ?? "…"} public plates`}</Status>
            </div>
            <h3 className="type-heading text-foreground">Rules vs CLIP vs VLMs on 12+ Visual Mediums</h3>
            <p className="type-body-sm text-muted-foreground">
              Before vectorising a book plate, strata-scan classifies whether it is a line engraving, colour print,
              marbled pattern, diagram, photograph, or handwriting. Results below come straight from the shipped
              release — including candidates whose jobs failed.
            </p>
            <table className="w-full font-mono type-caption">
              <thead>
                <tr className="text-left text-muted-foreground">
                  <th className="py-1">Candidate</th>
                  <th className="py-1 text-right">Fine kind</th>
                  <th className="py-1 text-right">Broad group</th>
                  <th className="py-1 text-right">Jobs failed</th>
                </tr>
              </thead>
              <tbody>
                {kindRows.map((r) => (
                  <tr key={r.name} className="border-t border-border">
                    <td className="py-1 text-foreground">{r.name}</td>
                    <td className="py-1 text-right">{r.kind}</td>
                    <td className="py-1 text-right">{r.group}</td>
                    <td className="py-1 text-right">{r.failed}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <Link
              to="/experiments/image-kind"
              className="inline-flex items-center gap-1.5 type-label text-primary hover:underline"
            >
              Inspect all 16 diverse examples &amp; ConfusionMatrix
              <ArrowRight className="size-4" />
            </Link>
          </div>
        </div>
      ),
    },
  ];

  return (
    <SpecimenDeck
      label="Interactive A/B specimens"
      title="Interactive A/B Specimens"
      slides={slides}
      autoAdvanceMs={7000}
    />
  );
}
