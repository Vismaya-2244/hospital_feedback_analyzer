import os
from pathlib import Path

#PROJECT PATHS
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent          # E:\hospital_feedback
SRC_DIR = PROJECT_ROOT / "src"                  # E:\hospital_feedback\src

# List of steps in order: (label, script FILENAME only)
STEPS = [
    ("Step 1: Read raw feedback (optional check)", "read_feedback.py"),
    ("Step 2: Clean feedback", "clean_feedback.py"),
    ("Step 3: Offline classification", "classify_offline.py"),
    ("Step 4: Emotion tagging (DistilBERT GoEmotions)", "emotion_offline.py"),
    ("Step 5: Weekly report", "weekly_report_offline.py"),
    ("Step 6: Generate charts", "generate_charts_offline.py"),
]



def run_step(label: str, script_name: str):
    """Run one step inside src/ folder."""
    script_path = SRC_DIR / script_name  # Build full path

    print("\n")
    print(label)
    print(f"Running: {script_path}")
    print("\n")

    if not script_path.exists():
        print(f"[ERROR] Script not found: {script_path}")
        raise SystemExit(1)

    # Run via python
    exit_code = os.system(f'py "{script_path}"')

    if exit_code != 0:
        print(f"\n[ERROR] {script_name} failed with exit code {exit_code}.")
        raise SystemExit(exit_code)

    print(f"\n[OK] {script_name} completed.\n")


def main():
    # Ensure working directory is project root
    os.chdir(PROJECT_ROOT)

    print("Hospital Feedback Analyzer")
    print("Project root:", PROJECT_ROOT)
    print("Source folder:", SRC_DIR)

    for label, script in STEPS:
        run_step(label, script)

    print("\nPipeline finished successfully.")
    print("Generated files in /data/processed and /charts")


if __name__ == "__main__":
    main()
