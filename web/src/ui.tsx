import type { ReactNode } from "react";

export const CHECKS: Record<string, string> = {
  files: "Every frame complete",
  timing: "Sensors in sync",
  trajectory: "Joints within limits",
  task: "Object placed",
  collisions: "No collisions",
  actions: "Joints follow actions",
  alignment: "Cameras match the robot",
};

export const LAYOUTS: Record<string, string> = {
  plate_left: "Place left, 1 distractor",
  plate_front: "Place front, 2 distractors",
  mat_right: "Place right, 3 distractors",
};

export function Panel({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <div className={`rounded-2xl bg-slate-900 ring-1 ring-slate-800 ${className}`}>{children}</div>;
}

export function Stat({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <Panel className="px-5 py-4">
      <div className="text-sm text-slate-400">{label}</div>
      <div className="mt-1 text-3xl font-semibold tracking-tight">{value}</div>
      {note && <div className="mt-1 text-xs text-slate-500">{note}</div>}
    </Panel>
  );
}

export function Status({ ok }: { ok: boolean }) {
  return (
    <span className={`inline-flex rounded-full px-2 py-0.5 text-[11px] font-semibold ring-1 ${ok ? "bg-emerald-500/15 text-emerald-300 ring-emerald-500/30" : "bg-rose-500/15 text-rose-300 ring-rose-500/30"}`}>
      {ok ? "Valid" : "Flagged"}
    </span>
  );
}

export function swatch(rgb: number[]): string {
  return `rgb(${rgb.map((v) => Math.round(v * 255)).join(",")})`;
}
