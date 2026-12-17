import { ArrowLeft, Pause, Play } from "lucide-react";
import { useEffect, useState } from "react";
import { api, media, type EpisodeDetail } from "./api";
import { CHECKS, Panel, Status, swatch } from "./ui";

const KINDS = [["rgb", "Colour"], ["depth", "Depth"], ["seg", "Segmentation"]] as const;
// Scanned household objects keep their own textures; only primitives take the sampled colour.
const PRIMITIVES = ["cube", "cylinder", "capsule"];
const LINE = ["#22d3ee", "#a78bfa", "#f472b6", "#fbbf24", "#34d399", "#60a5fa", "#f87171"];

function Chart({ series, t, frame, label }: { series: number[][]; t: number[]; frame: number; label: string }) {
  const W = 560, H = 150;
  const vals = series.flat();
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const x = (i: number) => (i / Math.max(t.length - 1, 1)) * W;
  const y = (v: number) => H - 8 - ((v - lo) / Math.max(hi - lo, 1e-6)) * (H - 16);
  const cols = series[0]?.length ?? 0;
  return (
    <div>
      <div className="mb-1 text-xs text-slate-400">{label}</div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
        {Array.from({ length: cols }, (_, j) => (
          <polyline key={j} fill="none" stroke={LINE[j % LINE.length]} strokeWidth="1.6"
                    points={series.map((r, i) => `${x(i)},${y(r[j])}`).join(" ")} />
        ))}
        <line x1={x(frame)} x2={x(frame)} y1={0} y2={H} stroke="#e2e8f0" strokeOpacity="0.5" strokeDasharray="3 3" />
      </svg>
    </div>
  );
}

export function Episode({ id, back }: { id: string; back: () => void }) {
  const [d, setD] = useState<EpisodeDetail | null>(null);
  const [k, setK] = useState(Number(new URLSearchParams(window.location.search).get("frame") ?? 0));
  const [kind, setKind] = useState<string>(new URLSearchParams(window.location.search).get("kind") ?? "rgb");
  const [playing, setPlaying] = useState(false);
  useEffect(() => void api.episode(id).then(setD), [id]);
  useEffect(() => {
    if (!playing || !d) return;
    const timer = setInterval(() => setK((n) => (n + 1) % d.t.length), 100);
    return () => clearInterval(timer);
  }, [playing, d]);
  if (!d) return null;
  const r = d.meta.randomization;
  const arm = d.joint_pos.map((q) => q.slice(0, 7));
  return (
    <div className="mx-auto max-w-7xl py-8">
      <button type="button" onClick={back} className="flex items-center gap-2 text-sm text-slate-400 hover:text-white"><ArrowLeft className="h-4 w-4" /> Episodes</button>
      <div className="mt-3 flex items-center gap-3">
        <h1 className="text-2xl font-semibold tracking-tight">{d.meta.episode_id}</h1>
        <Status ok={d.passed} />
        <span className="text-sm capitalize text-slate-400">{d.meta.scene.family} scene, seed {r.seed}, {d.split} split</span>
      </div>
      <div className="mt-5 grid grid-cols-[1.45fr_1fr] gap-5">
        <div className="space-y-4">
          <div className="grid grid-cols-[1.45fr_1fr] gap-3">
            {Object.keys(d.cameras).map((cam) => (
              <Panel key={cam} className="overflow-hidden">
                <img src={media(id, cam, kind, k)} alt={`${cam} camera`} className="w-full" />
                <div className="px-3 py-2 text-xs capitalize text-slate-400">{cam} camera</div>
              </Panel>
            ))}
          </div>
          <Panel className="p-4">
            <div className="flex items-center gap-3">
              <button type="button" aria-label={playing ? "Pause" : "Play"} onClick={() => setPlaying(!playing)}
                      className="grid h-9 w-9 place-items-center rounded-lg bg-cyan-500 text-slate-950">{playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}</button>
              <input type="range" min={0} max={d.t.length - 1} value={k} onChange={(e) => setK(Number(e.target.value))} aria-label="Frame" className="flex-1 accent-cyan-400" />
              <span className="w-28 text-right text-sm tabular-nums text-slate-400">frame {k}, {d.t[k].toFixed(1)} s</span>
            </div>
            <div className="mt-3 flex gap-2">
              {KINDS.map(([v, l]) => (
                <button key={v} type="button" onClick={() => setKind(v)}
                        className={`rounded-full px-3 py-1 text-sm ${kind === v ? "bg-slate-700 text-white" : "text-slate-400 ring-1 ring-slate-800 hover:text-white"}`}>{l}</button>
              ))}
            </div>
          </Panel>
          <Panel className="space-y-4 p-4">
            <Chart series={arm} t={d.t} frame={k} label="Arm joint positions (rad)" />
            <Chart series={d.target.map((p) => [p[2]])} t={d.t} frame={k} label="Target height (m)" />
          </Panel>
        </div>
        <div className="space-y-4">
          <Panel className="p-5">
            <h2 className="font-semibold">Checks</h2>
            <ul className="mt-3 space-y-2 text-sm">
              {Object.entries(CHECKS).map(([c, label]) => {
                const bad = d.problems[c];
                return (
                  <li key={c}>
                    <div className="flex items-center justify-between"><span>{label}</span><span className={bad ? "text-rose-300" : "text-emerald-300"}>{bad ? "Flagged" : "Passed"}</span></div>
                    {bad && <div className="mt-0.5 text-xs text-rose-300/80">{bad[0]}</div>}
                  </li>
                );
              })}
            </ul>
          </Panel>
          <Panel className="p-5">
            <h2 className="font-semibold">Randomized for this episode</h2>
            <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2 text-sm">
              <dt className="text-slate-400">Target</dt>
              <dd className="flex items-center gap-2 capitalize"><span className="h-3 w-3 rounded-full" style={{ background: swatch(r.target.color) }} />{r.target.kind.replace("_", " ")}</dd>
              <dt className="text-slate-400">Distractors</dt>
              <dd className="flex flex-wrap gap-x-3 gap-y-1 capitalize">
                {r.distractors.length
                  ? r.distractors.map((x, i) => (
                      <span key={i} className="flex items-center gap-1.5">
                        {PRIMITIVES.includes(x.kind) && <span className="h-3 w-3 rounded-full" style={{ background: swatch(x.color) }} />}
                        {x.kind.replace("_", " ")}
                      </span>
                    ))
                  : "none"}
              </dd>
              <dt className="text-slate-400">Table</dt><dd className="capitalize">{r.table_material.replace("_", " ")}</dd>
              <dt className="text-slate-400">Light</dt><dd>{Math.round(r.lighting.temperature_k)} K, {Math.round(r.lighting.dome_intensity)} intensity</dd>
              <dt className="text-slate-400">Key light</dt><dd>{Math.round(r.lighting.key_azimuth_deg)}° azimuth, {Math.round(r.lighting.key_elevation_deg)}° elevation</dd>
              <dt className="text-slate-400">Front camera</dt><dd>{r.front_camera.focal_mm.toFixed(1)} mm lens</dd>
              <dt className="text-slate-400">Object finish</dt><dd>roughness {r.target.roughness.toFixed(2)}, metallic {r.target.metallic.toFixed(2)}</dd>
            </dl>
          </Panel>
        </div>
      </div>
    </div>
  );
}
