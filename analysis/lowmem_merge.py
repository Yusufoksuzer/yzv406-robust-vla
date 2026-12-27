"""robust_vla.core.merge ile aynı sonucu katman katman, az bellekle üretir (teşhis raporu yok)."""
import numpy as np


def _threshold(vector, keys, density):
    flat = np.concatenate([np.abs(vector[k]).ravel() for k in keys]).astype(np.float32, copy=False)
    count = max(1, int(flat.size * density))
    flat.partition(flat.size - count)
    threshold = flat[flat.size - count]
    return threshold, count - int(np.count_nonzero(flat > threshold))


def merge(vectors, method, alpha=1.0, density=1.0, threshold=None, random_seed=None, collect_diagnostics=True):
    assert (random_seed is None or method.startswith("masked_")) and method in {"average", "ta", "ties", "masked_ta", "masked_ties"}
    keys = sorted(vectors[0])
    ties = method.endswith("ties")
    cuts = [_threshold(v, keys, density) for v in vectors] if ties and density < 1 else None

    def trimmed():  # her çağrıda eşit değerler için kalan kota baştan başlar
        remaining = [c[1] for c in cuts] if cuts else None
        for key in keys:
            out = []
            for i, v in enumerate(vectors):
                value = v[key]
                if cuts:
                    raw = value.ravel()
                    keep = np.abs(raw) > cuts[i][0]
                    if remaining[i]:
                        equal = np.flatnonzero(np.abs(raw) == cuts[i][0])
                        take = min(remaining[i], equal.size)
                        keep[equal[:take]] = True
                        remaining[i] -= take
                    value = np.where(keep, raw, 0).astype(np.float32).reshape(value.shape)
                out.append(value)
            yield key, out

    majority = 0
    if ties:
        balance = 0
        for _, values in trimmed():
            s = np.sign(sum(values))
            balance += np.count_nonzero(s > 0) - np.count_nonzero(s < 0)
        majority = np.sign(balance)

    rng = None if random_seed is None else np.random.default_rng(random_seed)
    result, masks_on, masks_size = {}, 0, 0
    for key, values in trimmed():
        if ties:
            s = np.sign(sum(values))
            sign = np.where(s == 0, majority, s)
            total = np.zeros(sign.shape, dtype=np.float32)
            count = np.zeros(sign.shape, dtype=np.int32)
            for v in values:
                keep = (sign != 0) & (np.sign(v) == sign)
                total += np.where(keep, v, 0)
                count += keep
            merged = total / np.maximum(count, 1).astype(np.float32)
        else:
            merged = np.zeros(values[0].shape, dtype=np.float32)
            for v in values:
                merged += v
            if method == "average":
                merged = merged / np.float32(len(vectors))
        if method.startswith("masked_"):
            mask = np.zeros(merged.shape, dtype=bool)
            for v in vectors:
                x = v[key]
                mask |= np.abs(x) > threshold * np.abs(merged - x)
            if rng is not None:  # core.random_matched_mask ile aynı: sıralı anahtarlar, tek rng
                n = int(mask.sum())
                flat = np.zeros(mask.size, dtype=bool)
                if n:
                    flat[rng.choice(flat.size, n, replace=False)] = True
                mask = flat.reshape(mask.shape)
            masks_on += int(mask.sum())
            masks_size += mask.size
            result[key] = (merged * mask * alpha).astype(np.float32)
        elif method == "average":
            result[key] = merged.astype(np.float32)
        else:
            result[key] = (merged * alpha).astype(np.float32)
    return result, None, {"mask_density": masks_on / masks_size} if masks_size else {}
