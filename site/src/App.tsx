import * as React from "react";
import { Link, NavLink, Route, Routes } from "react-router";
import { ColorSchemeChoice } from "strata-react";
import { loadArchitecture, loadCapabilities, loadManifest } from "./data";
import { CapabilitiesPage } from "./pages/CapabilitiesPage";
import { ExperimentPage } from "./pages/ExperimentPage";
import { HomePage } from "./pages/HomePage";
import { MethodsPage } from "./pages/MethodsPage";
import type { ArchitectureSnapshot, CapabilityRecord, ReleaseManifest } from "./types";

export function App() {
  const [manifest, setManifest] = React.useState<ReleaseManifest | null>(null);
  const [capabilities, setCapabilities] = React.useState<CapabilityRecord[]>([]);
  const [architecture, setArchitecture] = React.useState<ArchitectureSnapshot | null>(null);
  const [error, setError] = React.useState<string | null>(null);

  React.useEffect(() => {
    Promise.all([loadManifest(), loadCapabilities(), loadArchitecture()])
      .then(([m, c, a]) => {
        setManifest(m);
        setCapabilities(c);
        setArchitecture(a);
      })
      .catch((e) => setError(String(e)));
  }, []);

  const navClass = ({ isActive }: { isActive: boolean }) =>
    `rounded-control px-3 py-1.5 type-label transition-state ${
      isActive ? "bg-accent text-accent-foreground" : "text-muted-foreground hover:text-foreground"
    }`;

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="sticky top-0 z-20 border-b border-border bg-card/95 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 py-3">
          <Link to="/" className="flex items-baseline gap-2">
            <span className="type-heading text-foreground">strata-models</span>
            <span className="hidden type-caption text-muted-foreground sm:inline">Evaluation Atlas</span>
          </Link>

          <nav className="flex items-center gap-1" aria-label="Main navigation">
            <NavLink to="/" end className={navClass}>
              Overview
            </NavLink>
            <NavLink to="/capabilities" className={navClass}>
              Capabilities
            </NavLink>
            <NavLink to="/methods" className={navClass}>
              Methods
            </NavLink>
            <div className="ml-2">
              <ColorSchemeChoice />
            </div>
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-8">
        {error ? (
          <div className="rounded-surface border border-danger/40 bg-danger-subtle p-6 type-body-sm text-danger">
            Failed to load public release data: {error}
          </div>
        ) : !manifest || !architecture ? (
          <div className="py-16 text-center type-body-sm text-muted-foreground">Loading evaluation atlas…</div>
        ) : (
          <Routes>
            <Route
              path="/"
              element={<HomePage manifest={manifest} capabilities={capabilities} architecture={architecture} />}
            />
            <Route
              path="/capabilities"
              element={<CapabilitiesPage manifest={manifest} capabilities={capabilities} />}
            />
            <Route path="/experiments/:id" element={<ExperimentPage />} />
            <Route path="/methods" element={<MethodsPage manifest={manifest} />} />
          </Routes>
        )}
      </main>
    </div>
  );
}
