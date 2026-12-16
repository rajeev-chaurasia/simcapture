export interface SceneRow {
  scene_id: string;
  family: string;
  layout: string;
  episodes: number;
  passed: number;
  frames: number;
  thumb_episode: string;
}

export interface Overview {
  episodes: number;
  frames: number;
  passed: number;
  passed_frames: number;
  checks: Record<string, number>;
  splits: Record<string, number>;
  scenes: SceneRow[];
}

export interface EpisodeRow {
  episode_id: string;
  scene_id: string;
  family: string;
  layout: string;
  seed: number;
  frames: number;
  seconds: number;
  passed: boolean;
  split: string;
  problems: Record<string, string[]>;
}

export interface EpisodeDetail {
  meta: {
    episode_id: string;
    scene: { id: string; family: string; layout: string };
    randomization: {
      seed: number;
      lighting: Record<string, number>;
      front_camera: { position: number[]; look_at: number[]; focal_mm: number };
      table_material: string;
      target: { kind: string; color: number[]; scale: number[]; size_m: number; roughness: number; metallic: number };
      distractors: { kind: string; color: number[] }[];
    };
    sim: Record<string, string | number>;
    n_frames: number;
  };
  joints: string[];
  cameras: Record<string, { width: number; height: number }>;
  t: number[];
  joint_pos: number[][];
  action: number[][];
  ee: number[][];
  target: number[][];
  contacts: number[];
  passed: boolean;
  problems: Record<string, string[]>;
  split: string;
}

async function get<T>(path: string): Promise<T> {
  const r = await fetch(`/api${path}`);
  if (!r.ok) throw new Error(`${r.status}`);
  return (await r.json()) as T;
}

export const api = {
  overview: () => get<Overview>("/overview"),
  episodes: (scene: string, status: string) => get<EpisodeRow[]>(`/episodes?scene=${scene}&status=${status}`),
  episode: (id: string) => get<EpisodeDetail>(`/episodes/${id}`),
};

export const media = (id: string, cam: string, kind: string, k: number) => `/media/${id}/${cam}/${kind}/${k}`;
