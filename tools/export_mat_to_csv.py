
from mat73_reader import load # type: ignore
from pathlib import Path
import pandas as pd
import numpy as np
import re
import gc

# ==========================================
# CONFIGURATION
# ==========================================

MAT_FILE = "Pupil_dataset.mat"
OUTPUT_DIR = Path("rojas_export")
CSV_DIR = OUTPUT_DIR / "sessions"

CSV_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def scalar_value(value):
    """Convert MATLAB metadata to Python scalar."""

    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value, dtype=object)

        if arr.size == 0:
            return None

        return scalar_value(arr.flat[0])

    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")

    if isinstance(value, np.generic):
        return value.item()

    return value


def safe_name(value):
    """Create filename-safe subject identifier."""

    value = str(value)
    return re.sub(r"[^a-zA-Z0-9_-]", "_", value)


def get_metadata(pupil, key, index):
    return scalar_value(pupil[key][index])


# ==========================================
# RECONSTRUCT RAW GAZE
# ==========================================

def reconstruct_gaze(df, subject, group, session):

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"Session {session}: Task_data is not DataFrame"
        )

    required = ["Time", "Diameter", "Position", "Events"]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"Session {session}: Missing columns {missing}"
        )

    total = len(df)

    if total % 2 != 0:
        raise ValueError(
            f"Session {session}: Unexpected odd row count"
        )

    N = total // 2

    # Validate flattened MATLAB table representation
    # Time/Diameter/Events must be empty in second half
    for col in ["Time", "Diameter", "Events"]:
        if df[col].iloc[N:].notna().any():
            raise ValueError(
                f"Session {session}: Unexpected {col} layout. "
                "Check original MATLAB matrix before export."
            )

    # Recover N x 2 Position matrix
    x = df["Position"].iloc[:N].to_numpy(copy=True)
    y = df["Position"].iloc[N:2*N].to_numpy(copy=True)

    gaze = pd.DataFrame({
        "subject": subject,
        "group": group,
        "session": session,
        "time_ms": df["Time"].iloc[:N].to_numpy(),
        "gaze_x": x,
        "gaze_y": y,
        "pupil": df["Diameter"].iloc[:N].to_numpy(),
        "event": df["Events"].iloc[:N].to_numpy()
    })

    return gaze


# ==========================================
# LOAD MATLAB DATASET
# ==========================================

print("Loading MATLAB dataset...")
print("This may require substantial RAM.")

data = load(MAT_FILE)

pupil = data["Pupil_data"]

sessions = pupil["Task_data"]
total_sessions = len(sessions)

print(f"\nFound {total_sessions} sessions")

# ==========================================
# EXPORT ALL SESSIONS
# ==========================================

summary = []
errors = []

for i in range(total_sessions):

    session_id = i + 1

    try:
        subject = get_metadata(pupil, "Subject", i)
        group = get_metadata(pupil, "Group", i)
        age = get_metadata(pupil, "Age", i)

        print(
            f"\n[{session_id}/{total_sessions}] "
            f"Subject={subject}, Group={group}"
        )

        df = sessions[i]

        gaze = reconstruct_gaze(
            df,
            subject=subject,
            group=group,
            session=session_id
        )

        N = len(gaze)

        # ==============================
        # DATA QUALITY STATISTICS
        # ==============================

        valid_time = gaze["time_ms"].notna()
        valid_x = gaze["gaze_x"].notna()
        valid_y = gaze["gaze_y"].notna()

        valid_xy = valid_x & valid_y

        valid_all = valid_xy & valid_time

        n_xy = int(valid_xy.sum())

        # Last row with valid Y
        y_indices = np.flatnonzero(valid_y.to_numpy())
        last_valid_y = (
            int(y_indices[-1])
            if len(y_indices) > 0
            else None
        )

        # ==============================
        # EXPORT CSV
        # ==============================

        filename = (
            f"session_{session_id:02d}_"
            f"sub_{safe_name(subject)}_"
            f"{safe_name(group)}.csv"
        )

        output_path = CSV_DIR / filename

        gaze.to_csv(
            output_path,
            index=False,
            float_format="%.6f"
        )

        # ==============================
        # SUMMARY
        # ==============================

        summary.append({
            "session": session_id,
            "subject": subject,
            "group": group,
            "age": age,
            "total_samples": N,
            "valid_time": int(valid_time.sum()),
            "valid_x": int(valid_x.sum()),
            "valid_y": int(valid_y.sum()),
            "valid_xy": n_xy,
            "valid_xy_pct": round(n_xy / N * 100, 2),
            "valid_time_xy": int(valid_all.sum()),
            "last_valid_y_index": last_valid_y,
            "csv_file": filename
        })

        print(f"  Samples: {N:,}")
        print(f"  Valid X-Y: {n_xy:,} ({n_xy/N*100:.2f}%)")
        print(f"  Saved: {filename}")

        # Save summary incrementally
        pd.DataFrame(summary).to_csv(
            OUTPUT_DIR / "sessions_summary.csv",
            index=False
        )

        del gaze
        gc.collect()

    except Exception as e:

        error = {
            "session": session_id,
            "error": str(e)
        }

        errors.append(error)

        print(f"  ERROR: {e}")

        pd.DataFrame(errors).to_csv(
            OUTPUT_DIR / "export_errors.csv",
            index=False
        )

# ==========================================
# FINAL REPORT
# ==========================================

print("\n" + "=" * 50)
print("EXPORT COMPLETE")
print("=" * 50)

print(f"Total sessions: {total_sessions}")
print(f"Exported: {len(summary)}")
print(f"Failed: {len(errors)}")

if summary:

    result = pd.DataFrame(summary)

    print("\n=== GROUP SUMMARY ===")

    group_summary = result.groupby("group").agg(
        sessions=("session", "count"),
        subjects=("subject", "nunique"),
        samples=("total_samples", "sum"),
        valid_xy=("valid_xy", "sum")
    )

    group_summary["valid_xy_pct"] = (
        group_summary["valid_xy"]
        / group_summary["samples"] * 100
    ).round(2)

    print(group_summary.to_string())

    group_summary.to_csv(
        OUTPUT_DIR / "group_summary.csv"
    )

print("\nOutput directory:", OUTPUT_DIR.resolve())
