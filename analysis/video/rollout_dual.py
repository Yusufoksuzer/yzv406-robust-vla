# scripts/rollout_eval.py'nin aynısı; ek olarak blur uygulanmadan önceki (kamera kaymış) görüntüyü .npz'ye kaydeder.
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import rollout_eval as rv

raw, seen = [], []
apply = rv.PerturbedEnv._apply

def both(self, obs):
    blur, self.blur = self.blur, None
    obs = apply(self, obs)
    self.blur = blur
    raw.append(obs["agentview_image"][::-1, ::-1].copy())
    obs = apply_blur(self, obs)
    seen.append(obs["agentview_image"][::-1, ::-1].copy())
    return obs

def apply_blur(self, obs):
    if self.blur is not None:
        for view in self.blur["views"]:
            key = {"image": "agentview_image", "wrist_image": "robot0_eye_in_hand_image"}[view]
            obs[key] = rv.blur_images(obs[key][None], self.blur["sigma"], self.blur.get("method"))[0]
    return obs

run = rv.ev.run_episode

def capture(*a, **k):
    raw.clear(); seen.clear()
    success, frames = run(*a, **k)
    first = np.asarray(frames[0], dtype=float)
    offset = min(range(len(seen) - len(frames) + 1), key=lambda i: np.abs(seen[i] - first).mean())
    error = max(np.abs(seen[offset + i] - np.asarray(f, dtype=float)).mean() for i, f in enumerate(frames))
    name = sys.argv[sys.argv.index("--model") + 1]
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    np.savez_compressed(out / f"{name}.npz", seen=np.stack(frames), raw=np.stack(raw[offset:offset + len(frames)]),
                        success=success)
    print(f"offset={offset} max_frame_error={error:.3f}")
    return success, frames

rv.PerturbedEnv._apply = both
rv.ev.run_episode = capture
rv.main()
