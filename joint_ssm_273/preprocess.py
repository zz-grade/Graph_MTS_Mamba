import numpy as np

def _rows(path):
    """Yield only canonical, non-timestamped classification TS records."""
    header, in_data = {}, False
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if not in_data:
                key, _, value = line.partition(" ")
                key = key.lower()
                if key != "@data":
                    header[key] = value.strip()
                    continue
                if header.get("@timestamps", "").lower() != "false":
                    raise ValueError(f"{path}: only timestamps=false TS files are supported")
                if header.get("@classlabel", "").split()[:1] != ["true"]:
                    raise ValueError(f"{path}: classification requires @classLabel true")
                in_data = True
                continue
            parts = line.split(":")
            values, label = parts[:-1], parts[-1].strip()
            lengths = [part.count(",") + 1 if part.strip() else 0 for part in values]
            channels = header.get("@dimensions", header.get("@dimension"))
            if not label or not lengths or min(lengths) < 1 or len(set(lengths)) != 1:
                raise ValueError(f"{path}:{number}: empty data or unequal channel lengths")
            if channels is not None and len(values) != int(channels):
                raise ValueError(f"{path}:{number}: channel count disagrees with TS header")
            yield values, label, lengths[0]
    if not in_data:
        raise ValueError(f"{path}: missing @data section")

def interpolate(values):
    result = np.array(values, dtype=np.float64, copy=True)
    if np.isinf(result).any():
        raise ValueError('Infinite raw input is not supported by author normalization')
    missing = np.isnan(result)
    for channel in np.flatnonzero(missing.any(0)):
        valid = ~missing[:, channel]
        if not valid.any():
            raise ValueError('A wholly missing case/channel cannot be interpolated by the author')
        indices = np.arange(len(result))
        result[:, channel] = np.interp(indices, indices[valid], result[valid, channel])
    return result


def moments(values, lengths):
    count = 0
    mean = np.zeros(values.shape[-1], dtype=np.float64)
    m2 = np.zeros_like(mean)
    missing = 0
    for index, length in enumerate(lengths):
        raw = values[index, :int(length)]
        missing += int(np.isnan(raw).sum())
        case = interpolate(raw)
        n = len(case)
        part_mean = case.mean(0)
        delta = part_mean - mean
        m2 += np.square(case - part_mean).sum(0) + np.square(delta) * count * n / (count + n)
        mean += delta * n / (count + n)
        count += n
    if count < 2:
        raise ValueError('Sample standard deviation needs at least two valid timepoints')
    return dict(count=count, mean=mean.tolist(), std=np.sqrt(m2 / (count - 1)).tolist(),
                interpolated_values=missing)


def transform(case, statistics, ethanol=False):
    values = (interpolate(case) - statistics['mean']) / (np.asarray(statistics['std']) + np.finfo(float).eps)
    if ethanol:
        values -= values.mean(0, keepdims=True)
        values /= np.sqrt(values.var(1, keepdims=True, ddof=0) + 1e-5)
    return values.astype(np.float32)
