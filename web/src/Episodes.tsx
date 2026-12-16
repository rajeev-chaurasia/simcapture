import { useEffect, useState } from "react";
import { api, media, type EpisodeRow } from "./api";
import { CHECKS, LAYOUTS, Panel, Status } from "./ui";

export function Episodes({ scene, setScene, open }: { scene: string; setScene: (s: string) => void; open: (id: string) => void }) {
  const [rows, setRows] = useState<EpisodeRow[]>([]);
  const [status, setStatus] = useState("");
  useEffect(() => void api.episodes(scene, status).then(setRows), [scene, status]);
  const scenes = Array.from({ length: 12 }, (_, i) => `s${String(i + 1).padStart(2, "0")}`);
  return (
    <div className="mx-auto max-w-7xl py-10">
      <h1 className="text-2xl font-semibold tracking-tight">Episodes</h1>
      <div className="mt-4 flex flex-wrap items-center gap-2">
        <select value={scene} onChange={(e) => setScene(e.target.value)} aria-label="Scene"
                className="rounded-xl bg-slate-900 px-3 py-2 text-sm ring-1 ring-slate-800">
          <option value="">All scenes</option>
          {scenes.map((s) => <option key={s} value={s}>{s.toUpperCase()}</option>)}
        </select>
        {[["", "All"], ["passed", "Valid"], ["flagged", "Flagged"]].map(([v, l]) => (
          <button key={v} type="button" onClick={() => setStatus(v)}
                  className={`rounded-full px-3.5 py-1.5 text-sm ${status === v ? "bg-cyan-500 text-slate-950" : "bg-slate-900 text-slate-300 ring-1 ring-slate-800 hover:bg-slate-800"}`}>{l}</button>
        ))}
        <span className="ml-auto text-sm text-slate-400">{rows.length} episodes</span>
      </div>
      <div className="mt-5 grid grid-cols-3 gap-4">
        {rows.map((r) => (
          <button key={r.episode_id} type="button" onClick={() => open(r.episode_id)} className="group text-left">
            <Panel className="flex gap-4 p-3 transition group-hover:ring-cyan-500/60">
              <img src={media(r.episode_id, "front", "rgb", Math.floor(r.frames / 2))} alt="" loading="lazy" className="h-24 w-32 rounded-lg object-cover" />
              <div className="min-w-0 flex-1">
                <div className="flex items-center justify-between"><span className="font-medium">{r.episode_id}</span><Status ok={r.passed} /></div>
                <div className="mt-1 text-sm capitalize text-slate-400">{r.family}, {LAYOUTS[r.layout] ?? r.layout}</div>
                <div className="mt-1 text-xs text-slate-500">{r.frames} frames, {r.seconds.toFixed(1)} s, {r.split}</div>
                {!r.passed && <div className="mt-1 truncate text-xs text-rose-300">{Object.keys(r.problems).map((k) => CHECKS[k] ?? k).join(", ")}</div>}
              </div>
            </Panel>
          </button>
        ))}
      </div>
    </div>
  );
}
