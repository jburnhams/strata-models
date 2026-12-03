import type { ArchitectureSnapshot, CapabilityRecord, ExperimentDetail, ReleaseManifest } from "./types";

const cache = new Map<string, Promise<unknown>>();

export function assetUrl(relativePath: string): string {
  const base = import.meta.env.BASE_URL.endsWith("/") ? import.meta.env.BASE_URL : `${import.meta.env.BASE_URL}/`;
  return `${base}${relativePath.replace(/^\/+/, "")}`;
}

function fetchJson<T>(relativePath: string): Promise<T> {
  const url = assetUrl(relativePath);
  if (!cache.has(url)) {
    cache.set(
      url,
      fetch(url).then((res) => {
        if (!res.ok) throw new Error(`Failed to load ${relativePath} (${res.status})`);
        return res.json();
      }),
    );
  }
  return cache.get(url) as Promise<T>;
}

export const loadManifest = () => fetchJson<ReleaseManifest>("manifest.json");
export const loadCapabilities = () =>
  fetchJson<{ schema_version: number; capabilities: CapabilityRecord[] }>("capabilities.json").then(
    (d) => d.capabilities,
  );
export const loadArchitecture = () => fetchJson<ArchitectureSnapshot>("architecture.json");
export const loadExperiment = (id: string) => fetchJson<ExperimentDetail>(`experiments/${id}.json`);
