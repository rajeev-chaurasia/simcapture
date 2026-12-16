import { useEffect, useState } from "react";
import { api, media, type Overview } from "./api";
import { CHECKS, LAYOUTS, Panel, Stat } from "./ui";

export function Dataset({ open }: { open: (scene: string) => void }) {
  const [d, setD] = useState<Overview | null>(null);
  useEffect(() => void api.overview().then(setD), []);
  if (!d) return null;
  return (
    <div className="mx-auto max-w-7xl py-10">
      <h1 className="text-2xl font-semibold tracking-tight">Dataset</h1>
      <p className="mt-1 text-slate-400">Scripted pick-and-place episodes recorded in Isaac Sim, each in its own randomized scene.</p>
      <div className="mt-6 grid grid-cols-4 gap-4">
        <Stat label="Episodes" value={d.episodes.toLocaleString()} note={`${d.passed.toLocaleString()} pass every check`} />
        <Stat label="Annotated frames" value={d.frames.toLocaleString()} note={`${d.passed_frames.toLocaleString()} in valid episodes`} />
        <Stat label="Scene configurations" value={String(d.scenes.length)} />
        <Stat label="Valid episodes by split" value={`${d.splits.train} / ${d.splits.val} / ${d.splits.test}`} note="train / val / test" />
      </div>
      <Panel className="mt-4 p-6">
        <h2 className="font-semibold">Checks</h2>
        <div className="mt-4 grid grid-cols-6 gap-3">
          {Object.entries(CHECKS).map(([k, label]) => (
            <div key={k}>
              <div className="text-sm text-slate-400">{label}</div>
              <div className="mt-1 text-lg font-semibold">{d.checks[k] ?? 0} <span className="text-sm font-normal text-slate-500">of {d.episodes}</span></div>
              <div className="mt-2 h-1.5 rounded-full bg-slate-800"><div className="h-1.5 rounded-full bg-cyan-400" style={{ width: `${(100 * (d.checks[k] ?? 0)) / d.episodes}%` }} /></div>
            </div>
          ))}
        </div>
      </Panel>
      <h2 className="mt-8 font-semibold">Scene configurations</h2>
      <div className="mt-3 grid grid-cols-4 gap-4">
        {d.scenes.map((s) => (
          <button key={s.scene_id} type="button" onClick={() => open(s.scene_id)} className="group text-left">
            <Panel className="overflow-hidden transition group-hover:ring-cyan-500/60">
              <img src={media(s.thumb_episode, "front", "rgb", 0)} alt="" className="aspect-[4/3] w-full object-cover" />
              <div className="p-4">
                <div className="flex items-center justify-between">
                  <span className="font-semibold">{s.scene_id.toUpperCase()}</span>
                  <span className="text-xs text-slate-400">{s.passed}/{s.episodes} valid</span>
                </div>
                <div className="mt-1 text-sm capitalize text-slate-400">{s.family}, {LAYOUTS[s.layout] ?? s.layout}</div>
              </div>
            </Panel>
          </button>
        ))}
      </div>
    </div>
  );
}
