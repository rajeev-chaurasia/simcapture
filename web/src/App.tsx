import { Bot } from "lucide-react";
import { useState } from "react";
import { Dataset } from "./Dataset";
import { Episode } from "./Episode";
import { Episodes } from "./Episodes";

type View = "dataset" | "episodes" | "episode";

export default function App() {
  const params = new URLSearchParams(window.location.search);
  const [view, setView] = useState<View>((params.get("view") as View) ?? "dataset");
  const [scene, setScene] = useState(params.get("scene") ?? "");
  const [id, setId] = useState(params.get("episode") ?? "");
  const nav = [["dataset", "Dataset"], ["episodes", "Episodes"]] as const;
  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="sticky top-0 z-20 border-b border-slate-800 bg-slate-950/85 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-6">
          <div className="flex items-center gap-2.5 text-lg font-semibold tracking-tight">
            <span className="grid h-9 w-9 place-items-center rounded-xl bg-gradient-to-br from-cyan-400 to-violet-500 text-slate-950"><Bot className="h-5 w-5" /></span>
            SimCapture
          </div>
          <nav className="flex gap-1">
            {nav.map(([v, l]) => (
              <button key={v} type="button" onClick={() => setView(v)}
                      className={`rounded-xl px-3.5 py-2 text-sm font-medium ${view === v || (v === "episodes" && view === "episode") ? "bg-slate-800 text-white" : "text-slate-400 hover:text-white"}`}>{l}</button>
            ))}
          </nav>
        </div>
      </header>
      <main className="px-6">
        {view === "dataset" && <Dataset open={(s) => { setScene(s); setView("episodes"); }} />}
        {view === "episodes" && <Episodes scene={scene} setScene={setScene} open={(e) => { setId(e); setView("episode"); }} />}
        {view === "episode" && id && <Episode id={id} back={() => setView("episodes")} />}
      </main>
    </div>
  );
}
