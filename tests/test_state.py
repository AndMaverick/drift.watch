import os
import random
import signal
import subprocess
import sys
import threading

import pytest

from drift_watch.state import StateStore

WORKER = r"""
import random, sys
from drift_watch.state import StateStore
path, seed, total, batch = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
st = StateStore(path)
st.create("s", 0.0, 1.0, alpha=0.01, tau=0.5, k=32, seed=4, cooldown=50)
rng = random.Random(seed); data = [rng.gauss(0.4 if i > total // 2 else 0.0, 1.0) for i in range(total)]
off = st.offset("s")
print("start", off, flush=True)
while off < total:
    st.observe("s", data[off:off + batch])
    off = st.offset("s")
print("done", flush=True)
"""


def stream(seed, total):
    rng = random.Random(seed)
    return [rng.gauss(0.4 if i > total // 2 else 0.0, 1.0) for i in range(total)]


def snapshot(st):
    return st.sketch("s").to_json(), st.test_state("s"), [(a.at_offset) for a in st.alerts("s")], st.suppressed("s"), st.offset("s")


def test_sigkill_recovery_equals_uninterrupted_run(tmp_path):
    total, batch, seed = 20000, 7, 21
    ref = StateStore(str(tmp_path / "ref.db"))
    ref.create("s", 0.0, 1.0, alpha=0.01, tau=0.5, k=32, seed=4, cooldown=50)
    data = stream(seed, total)
    for i in range(0, total, batch):
        ref.observe("s", data[i:i + batch])
    expected = snapshot(ref)
    ref.close()

    db = str(tmp_path / "crash.db")
    kills = 0
    for attempt in range(40):
        p = subprocess.Popen([sys.executable, "-c", WORKER, db, str(seed), str(total), str(batch)], stdout=subprocess.PIPE,
                             env={**os.environ, "PYTHONPATH": os.getcwd()}, text=True)
        assert p.stdout.readline().startswith("start")
        try:
            p.wait(timeout=0.15 + 0.05 * attempt)
            break
        except subprocess.TimeoutExpired:
            p.send_signal(signal.SIGKILL)
            p.wait()
            kills += 1
    else:
        pytest.fail("worker never finished")
    assert kills >= 1
    got = StateStore(db)
    assert snapshot(got) == expected
    got.close()


def test_failed_batch_rolls_back_and_keeps_prior_state(tmp_path):
    st = StateStore(str(tmp_path / "a.db"))
    st.create("s", 0, 1)
    st.observe("s", [0.1, 0.2, 0.3])
    before = snapshot(st)
    with pytest.raises(ValueError):
        st.observe("s", [0.5, float("nan")])
    assert snapshot(st) == before


def test_concurrent_streams_are_isolated_and_exact(tmp_path):
    db = str(tmp_path / "c.db")
    st = StateStore(db)
    names = [f"s{i}" for i in range(6)]
    for i, n in enumerate(names):
        st.create(n, 0.0, 1.0, k=16, seed=i)
    data = {n: [random.Random(i).gauss(0, 1) for _ in range(3000)] for i, n in enumerate(names)}

    def work(n):
        for j in range(0, 3000, 25):
            st.observe(n, data[n][j:j + 25])

    ts = [threading.Thread(target=work, args=(n,)) for n in names]
    [t.start() for t in ts]
    [t.join() for t in ts]
    for i, n in enumerate(names):
        solo = StateStore(str(tmp_path / f"solo{i}.db"))
        solo.create(n, 0.0, 1.0, k=16, seed=i)
        for j in range(0, 3000, 25):
            solo.observe(n, data[n][j:j + 25])
        assert st.sketch(n).to_json() == solo.sketch(n).to_json()
        assert st.offset(n) == 3000


def test_cooldown_suppresses_repeat_alerts(tmp_path):
    st = StateStore(str(tmp_path / "d.db"))
    st.create("s", 0, 1, alpha=0.05, tau=1.0, cooldown=10**9)
    st.observe("s", [3.0] * 400)
    assert len(st.alerts("s")) == 1
    assert st.suppressed("s") >= 1


WRITER = r"""
import sys
from drift_watch.state import StateStore
st = StateStore(sys.argv[1])
st.create("shared", 0.0, 1.0, k=16, seed=1)
base = int(sys.argv[2])
for i in range(150):
    st.observe("shared", [base + i * 0.001] * 5)
"""


def test_multi_process_writers_to_one_stream_lose_nothing(tmp_path):
    db = str(tmp_path / "mp.db")
    StateStore(db).create("shared", 0.0, 1.0, k=16, seed=1)
    procs = [subprocess.Popen([sys.executable, "-c", WRITER, db, str(b)], env={**os.environ, "PYTHONPATH": os.getcwd()}) for b in range(4)]
    assert all(p.wait(timeout=120) == 0 for p in procs)
    st = StateStore(db)
    assert st.offset("shared") == 4 * 150 * 5
    sk = st.sketch("shared")
    assert sk.n == 4 * 150 * 5
    assert sum((1 << h) * len(b) for h, b in enumerate(sk.levels)) == sk.n


OLD_COMMIT = "78831e7"
OLD_WRITER = r"""
import random, sys
from drift_watch.state import StateStore
st = StateStore(sys.argv[1])
st.create("s", 0.0, 1.0, alpha=0.01, tau=0.5, k=32, seed=4, cooldown=50)
rng = random.Random(21)
data = [rng.gauss(0.4 if i > 1500 else 0.0, 1.0) for i in range(3000)]
for i in range(0, 1500, 7):
    st.observe("s", data[i:i + 7])
"""


def test_upgrade_from_first_release_format(tmp_path):
    """Create a database with the code of the first release (checked out with git archive), then open it with this code."""
    arch = tmp_path / "old"
    arch.mkdir()
    tar = subprocess.run(["git", "archive", OLD_COMMIT, "drift_watch"], capture_output=True, cwd=os.getcwd())
    if tar.returncode != 0:
        pytest.skip(f"commit {OLD_COMMIT} not available in this checkout")
    subprocess.run(["tar", "-x", "-C", str(arch)], input=tar.stdout, check=True)
    db = str(tmp_path / "old.db")
    subprocess.run([sys.executable, "-c", OLD_WRITER, db], check=True, cwd=str(arch), env={**os.environ, "PYTHONPATH": str(arch)})
    import sqlite3
    raw = sqlite3.connect(db)
    assert raw.execute("PRAGMA user_version").fetchone()[0] == 0
    assert "updated_at" not in {r[1] for r in raw.execute("PRAGMA table_info(streams)")}
    raw.close()

    st = StateStore(db)
    assert st.schema_version() == 2
    assert st.offset("s") == 1505
    # the upgraded file continues exactly like a run that was never interrupted
    rng = random.Random(21)
    data = [rng.gauss(0.4 if i > 1500 else 0.0, 1.0) for i in range(3000)]
    done = st.offset("s")
    for i in range(done, 3000, 7):
        st.observe("s", data[i:i + 7])
    ref = StateStore(str(tmp_path / "ref.db"))
    ref.create("s", 0.0, 1.0, alpha=0.01, tau=0.5, k=32, seed=4, cooldown=50)
    for i in range(0, 1500, 7):
        ref.observe("s", data[i:i + 7])
    for i in range(ref.offset("s"), 3000, 7):
        ref.observe("s", data[i:i + 7])
    assert snapshot(st) == snapshot(ref)
    st.close()
    assert StateStore(db).schema_version() == 2  # reopening is a no-op


def test_newer_schema_is_refused_not_damaged(tmp_path):
    import sqlite3
    db = str(tmp_path / "n.db")
    StateStore(db).close()
    raw = sqlite3.connect(db)
    raw.execute("PRAGMA user_version=99")
    raw.close()
    with pytest.raises(RuntimeError):
        StateStore(db)
    raw = sqlite3.connect(db)
    assert raw.execute("PRAGMA user_version").fetchone()[0] == 99
