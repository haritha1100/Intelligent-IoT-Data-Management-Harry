import sys
from preprocessor import load_and_prepare
from data_science.detectors import ThresholdAD

def run_pipeline(filepath):
    print(f"[pipeline] Loading data from: {filepath}")
    df, scaler = load_and_prepare(filepath)

    print(f"[pipeline] Shape after preprocessing: {df.shape}")
    print(f"[pipeline] Columns: {list(df.columns)}")
    print(f"[pipeline] Preview:\n{df.head()}\n")

    # --- DETECTORS ---
    detectors = [
        ThresholdAD(low=0.05, high=0.95),  # post-normalisation [0,1] thresholds
    ]
    

    results = {}
    for detector in detectors:
        name = type(detector).__name__
        print(f"[pipeline] Running detector: {name}")
        results[name] = detector.detect(df)

    if not detectors:
        print("[pipeline] Currently no detectors — preprocessing works")
    else:
        for name, anomalies in results.items():
            summary = detectors[0].summary(anomalies) if hasattr(detectors[0], 'summary') else None
            if summary:
                print(f"[pipeline] {name} summary:")
                for col, info in summary.items():
                    print(f"  {col}: {info['count']} anomalies detected")
            total = int(anomalies.sum().sum())
            print(f"[pipeline] {name}: {total} total anomalous points\n")

    return df, scaler, results


if __name__ == "__main__":
    filepath = sys.argv[1] if len(sys.argv) > 1 else "datasets/complex.csv"
    run_pipeline(filepath)
