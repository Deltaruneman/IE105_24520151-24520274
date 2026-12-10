"""Offline training entrypoint for the 8 IE105 fraud & anomaly models."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from core.config import DEFAULT_ARTIFACTS_DIR
from core.features import causal_features
from core.modeling import fit_models, generate_synthetic_smoke_data, load_paysim


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Huấn luyện và xuất artifacts 8 mô hình IE105 (offline)."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Đường dẫn file PaySim CSV cục bộ. Bỏ trống để tải qua kagglehub.",
    )
    parser.add_argument(
        "--max-step",
        type=int,
        default=48,
        help="Số step tối đa giữ lại từ đầu (0 hoặc âm = dùng toàn bộ PaySim). Mặc định: 48.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_ARTIFACTS_DIR),
        help="Thư mục lưu models.joblib, metrics.json và các bảng CSV.",
    )
    parser.add_argument(
        "--demo-synthetic",
        action="store_true",
        help="Dùng dữ liệu giả lập nhỏ để smoke-test pipeline nhanh khi không có PaySim.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)

    if args.demo_synthetic:
        print("Đang tạo dữ liệu giả lập smoke-test (KHÔNG phải PaySim thực tế)...")
        raw = generate_synthetic_smoke_data(n_rows=4_000, n_steps=48)
        dataset_desc = "Synthetic smoke-test dataset (for pipeline verification only)"
    else:
        max_step = None if args.max_step is None or args.max_step <= 0 else args.max_step
        print(f"Đang nạp PaySim (csv={args.csv or 'kagglehub'}, max_step={max_step})...")
        raw = load_paysim(csv_path=args.csv, max_step=max_step)
        dataset_desc = "PaySim: synthetic fraud, not Vietnamese AML ground truth"

    print(f"Đang tính đặc trưng nhân quả cho {len(raw):,} giao dịch...")
    df, X = causal_features(raw)
    del raw

    table, metrics, _ = fit_models(
        df, X, output_dir=output_dir, dataset_description=dataset_desc
    )
    print("\n=== Kết quả huấn luyện 8 mô hình (xếp theo Validation F2, AP) ===")
    cols = [
        "name",
        "group",
        "validation_ap",
        "validation_f2",
        "test_average_precision",
        "test_f2",
        "fit_seconds",
    ]
    comp = table.merge(
        pd.DataFrame(metrics["comparison"])[
            ["name", "test_average_precision", "test_f2"]
        ],
        on="name",
    )
    print(comp[cols].round(5).to_string(index=False))
    print(f"\nĐại diện có giám sát: {metrics['model']}")
    print(f"Đại diện anomaly:     {metrics['anomaly_model']}")
    print(f"Đã xuất artifacts vào: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
