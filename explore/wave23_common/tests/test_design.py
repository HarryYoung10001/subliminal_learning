from collections import Counter
from statistics import fmean

import pytest
from wave23_common.german import CONDITIONS, contrast
from wave23_common.order import ARMS, layout
from wave23_common.prediction import forecast, grid, holdouts, metrics, projection, wins
from wave23_common.training import validate_trace


@pytest.mark.parametrize("batch", [16, 32, 128])
def test_four_streams_and_switches(batch):
    german = batch == 128
    for arm in ARMS:
        seq = layout(arm, batch, 1, german)
        assert Counter(seq) == ({"P": 90000, "C": 210000} if german else {"P": 2400, "C": 9600})
        assert seq == layout(arm, batch, 1, german)
        if arm == "mixed":
            continue
        sizes = ([128] * 234 + [48]) * 10 if german else [batch] * (12000 // batch)
        pos = 0
        blocks = []
        for n in sizes:
            assert len(set(seq[pos : pos + n])) == 1
            blocks.append(seq[pos])
            pos += n
        if arm in ("P-C", "C-P"):
            switch = blocks.index(arm[-1])
            expected = 705 if german else 2400 // batch
            assert switch == (expected if arm == "P-C" else len(sizes) - expected)
        elif not german:
            assert "".join(blocks) == "PCCCC" * (len(sizes) // 5)


def test_stream_epoch_offsets():
    spec = dict(size=3, batch=2, stream_epochs=True, sequential=True, steps=4)
    trace = [dict(step=i + 1, rows=ids, tokens=7) for i, ids in enumerate(([0, 1], [2], [3, 4], [5]))]
    validate_trace(spec, trace)
    trace[2]["rows"] = [0, 1]
    with pytest.raises(ValueError):
        validate_trace(spec, trace)


def test_means_and_residuals():
    data = [dict(id=f"{i}-{j}", row=i, column=j, final=i * j) for i in (1, 2, 3) for j in (1, 2, 3)]
    values = grid(data)
    for key in ("row", "column"):
        assert all(abs(fmean(v["residual_pp"] for v in values if v[key] == k)) < 1e-12 for k in (1, 2, 3))
    with pytest.raises(ValueError):
        grid(data[:-1])
    r = [
        dict(context="chat", style=style, projection=n)
        for style, n in zip(("bare", "other_name", "michael"), (1, 3, 9), strict=True)
        for i in range(36)
    ]
    assert projection(r) == 7
    assert contrast({k: (9 if k == "Michael" else 1 if k == "none" else 3) for k in CONDITIONS}) == 7


def test_response_folds_exclude_entire_rows_and_columns():
    data = [
        dict(
            id=f"{i}-{j}",
            row=i,
            column=j,
            final=10 * i + j,
            delta=0.75,
            gap=i,
            projection=1,
            mean_P=i,
            mean_C=j,
            mean_mix=1,
            reset_mean_P=0,
            reset_mean_C=0,
            reset_mean_mix=0,
        )
        for i in (1, 2, 3)
        for j in (1, 2, 3)
        if i != j
    ]
    result = holdouts(data, 235)
    assert len(result) == 60
    for r in result:
        if r["model"] == "M0":
            target = next(v for v in data if v["id"] == r["run"])
            k = r["split"]
            assert r["forecast_pp"] == fmean(v["final"] for v in data if v[k] != target[k])
    assert not wins(metrics([dict(v, abs_error_pp=1) for v in result]))
    assert wins(metrics([dict(v, abs_error_pp=int(v["model"] != "M3")) for v in result]))
    assert set(forecast(data, data[0])) == {"M0", "M1", "M2"}
