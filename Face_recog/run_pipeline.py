# =============================================================================
# run_pipeline.py  –  Execute the full face recognition pipeline end-to-end
# =============================================================================
"""
Usage:
    python run_pipeline.py                  # run all stages
    python run_pipeline.py --stages data    # only run data stage
    python run_pipeline.py --stages siamese classifier evaluate
"""

import argparse
import sys
import time


def run_stage(name: str, fn):
    print(f"\n{'='*60}")
    print(f"  STAGE: {name.upper()}")
    print(f"{'='*60}")
    t0 = time.time()
    fn()
    elapsed = time.time() - t0
    print(f"\n  ✓ Stage '{name}' completed in {elapsed:.1f}s")


# ---------------------------------------------------------------------------
# Stage functions
# ---------------------------------------------------------------------------

def stage_data():
    """Load LFW and print basic statistics."""
    from data_loader import load_lfw_classification, make_pairs
    import config
    from utils import show_sample_images, plot_class_distribution, plot_pixel_histogram
    import os

    (X_train, y_train), (X_val, y_val), (X_test, y_test), le, names = \
        load_lfw_classification()

    show_sample_images(
        X_train, y_train, names, n=20,
        save_path=os.path.join(config.PLOT_DIR, "eda_samples.png"),
    )
    plot_class_distribution(
        y_train, names, top_n=20,
        save_path=os.path.join(config.PLOT_DIR, "eda_class_dist.png"),
    )
    plot_pixel_histogram(
        X_train,
        save_path=os.path.join(config.PLOT_DIR, "eda_pixel_hist.png"),
    )
    print(f"\nDataset: {X_train.shape[0]+X_val.shape[0]+X_test.shape[0]} images, "
          f"{len(names)} identities")


def stage_siamese():
    """Train the Siamese verification network."""
    import runpy
    runpy.run_path("train_siamese.py", run_name="__main__")


def stage_classifier():
    """Train the softmax classifier."""
    import runpy
    runpy.run_path("train_classifier.py", run_name="__main__")


def stage_evaluate():
    """Run full evaluation suite."""
    import evaluate
    evaluate.main()


def stage_demo():
    """Run inference demo on LFW test images."""
    from inference import demo_on_lfw
    demo_on_lfw()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

ALL_STAGES = ["data", "siamese", "classifier", "evaluate", "demo"]

STAGE_FN = {
    "data":       stage_data,
    "siamese":    stage_siamese,
    "classifier": stage_classifier,
    "evaluate":   stage_evaluate,
    "demo":       stage_demo,
}


def main():
    parser = argparse.ArgumentParser(
        description="LFW Face Recognition – Full Pipeline"
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=ALL_STAGES,
        default=ALL_STAGES,
        help=f"Stages to run. Choices: {ALL_STAGES}",
    )
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  LFW FACE RECOGNITION PIPELINE")
    print("  Stages:", ", ".join(args.stages))
    print("="*60)

    pipeline_start = time.time()
    for stage in args.stages:
        run_stage(stage, STAGE_FN[stage])

    total = time.time() - pipeline_start
    print(f"\n{'='*60}")
    print(f"  Pipeline complete! Total time: {total:.1f}s")
    print(f"  Results saved to: plots/ and models/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
