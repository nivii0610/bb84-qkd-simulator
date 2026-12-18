"""Streamlit dashboard for the Hardware-Assisted BB84 QKD Simulator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.dataset import (
    DEFAULT_SEEDS,
    generate_experiment_dataset,
    save_dataset_csv,
    summarize_experiments,
)
from src.analysis.ml_classifier import CLASS_NAMES, evaluate_models, save_evaluation_artifacts
from src.bb84.alice import build_bb84_qiskit_circuit
from src.bb84.engine import run_experiment
from src.hardware.serial_controller import (
    DEFAULT_BAUD_RATE,
    QKDSerialController,
    list_available_ports,
    parse_incoming_json,
)

st.set_page_config(
    page_title="BB84 QKD Hardware-Assisted Simulator",
    page_icon="🔐",
    layout="wide",
)


def _status_badge(status: str) -> str:
    colors = {
        "ACCEPT": "🟢 ACCEPT",
        "REVIEW": "🟡 REVIEW",
        "ABORT": "🔴 ABORT",
        "INSUFFICIENT_SAMPLE": "⚪ INSUFFICIENT_SAMPLE",
    }
    return colors.get(status, status)


def render_manual_tab() -> None:
    """Render single-run manual BB84 simulation controls and Qiskit demo."""
    st.subheader("Interactive BB84 Simulation")

    col1, col2, col3 = st.columns(3)
    with col1:
        n_bits = st.slider("Transmitted Qubits (n_bits)", 50, 10000, 1000, step=50)
        seed = st.number_input("Random Seed", min_value=0, max_value=999999, value=42, step=1)
    with col2:
        eve_enabled = st.checkbox("Enable Eve (Intercept-Resend)", value=False)
        intercept_fraction = st.slider(
            "Eve Intercept Fraction",
            0.0,
            1.0,
            1.0 if eve_enabled else 0.0,
            step=0.05,
            disabled=not eve_enabled,
        )
    with col3:
        noise_level = st.slider("Channel Noise Level", 0.0, 0.30, 0.0, step=0.01)
        sample_fraction = st.slider("Sample Disclosure Fraction", 0.05, 0.50, 0.20, step=0.05)
        qber_threshold = st.slider("QBER Threshold (%)", 1.0, 25.0, 11.0, step=0.5)

    if st.button("Run BB84 Simulation", type="primary"):
        result = run_experiment(
            n_bits=int(n_bits),
            eve_enabled=bool(eve_enabled),
            intercept_fraction=float(intercept_fraction if eve_enabled else 0.0),
            noise_level=float(noise_level),
            sample_fraction=float(sample_fraction),
            qber_threshold=float(qber_threshold),
            seed=int(seed),
        )
        st.session_state["last_manual_result"] = result

    result = st.session_state.get("last_manual_result")
    if result is not None:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Status", _status_badge(result.status))
        qber_text = f"{result.qber_percent:.2f}%" if result.qber_percent is not None else "N/A"
        m2.metric("QBER (%)", qber_text)
        m3.metric("Sifted Bits", f"{result.n_sifted} ({result.sifted_ratio * 100:.1f}%)")
        m4.metric("Sample Errors", f"{result.errors} / {result.sample_size}")
        m5.metric("Final Key Length", f"{result.final_key_length} bits")

        with st.expander("ESP32 Serial RESULT JSON Preview"):
            st.json(result.to_serial_payload())

    with st.expander("Optional Educational Qiskit Single-Qubit Circuit Example"):
        q1, q2, q3 = st.columns(3)
        demo_bit = q1.selectbox("Alice Bit", [0, 1], index=0)
        demo_alice_basis = q2.selectbox("Alice Basis", ["Z", "X"], index=1)
        demo_bob_basis = q3.selectbox("Bob Basis", ["Z", "X"], index=1)
        try:
            qc_info = build_bb84_qiskit_circuit(demo_bit, demo_alice_basis, demo_bob_basis)
            st.code(qc_info["diagram"], language="text")
            st.write("Pre-measurement probabilities:", qc_info["probabilities"])
        except ImportError:
            st.info("Install `qiskit==2.6.3` to view the single-qubit circuit diagram.")


def render_esp32_tab() -> None:
    """Render ESP32 USB Serial panel controls and protocol tester."""
    st.subheader("ESP32 Hardware Serial Panel (115200 Baud JSON)")

    ports = list_available_ports()
    port_options = [p["device"] for p in ports]

    col_left, col_right = st.columns(2)
    with col_left:
        if port_options:
            selected_port = st.selectbox("Detected COM Port", port_options)
        else:
            selected_port = st.text_input("COM Port (no devices auto-detected)", value="COM3")
        hw_noise = st.slider("Simulated Channel Noise for Hardware Runs", 0.0, 0.25, 0.0, step=0.01)

        c1, c2 = st.columns(2)
        if c1.button("Listen for 1 ESP32 Command"):
            controller = QKDSerialController(
                port=selected_port,
                baud_rate=DEFAULT_BAUD_RATE,
                timeout_seconds=5.0,
                default_noise_level=float(hw_noise),
            )
            if not controller.connect():
                st.error(controller.last_error or "Unable to connect to COM port.")
            else:
                try:
                    response = controller.process_once()
                    if response is None:
                        st.warning(controller.last_error or "Timed out waiting for ESP32 JSON line.")
                    else:
                        st.success("Processed ESP32 command.")
                        st.json(response)
                finally:
                    controller.close()

        if c2.button("Refresh COM Ports"):
            st.rerun()

    with col_right:
        st.markdown("**Protocol Simulator (No Hardware Required)**")
        sample_cmd = st.text_area(
            "Incoming ESP32 JSON Line",
            value='{"cmd":"RUN","eve":true,"intercept_fraction":1.0,"n_bits":1000}',
            height=90,
        )
        if st.button("Validate & Dispatch JSON Command"):
            try:
                cmd = parse_incoming_json(sample_cmd)
                controller = QKDSerialController(default_noise_level=float(hw_noise))
                response = controller.handle_command(cmd)
                st.success("Valid command dispatched:")
                st.json(response)
            except Exception as exc:
                st.error(f"Protocol validation failed: {exc}")


def render_experiments_tab() -> None:
    """Render batch Experiments E1-E6 runner, QBER plots, and CSV export."""
    st.subheader("Batch Experiments E1–E6 & QBER Analysis")

    c1, c2 = st.columns(2)
    n_seeds = c1.slider("Number of Random Seeds per Condition", 5, 50, 20, step=5)
    n_bits = c2.selectbox("Qubits per Run (n_bits)", [500, 1000, 2000], index=1)

    if st.button("Run Experiments E1–E6 Batch", type="primary"):
        seeds = list(range(101, 101 + int(n_seeds)))
        df = generate_experiment_dataset(seeds=seeds, n_bits=int(n_bits))
        csv_path = save_dataset_csv(df)
        st.session_state["experiments_df"] = df
        st.session_state["experiments_csv_path"] = str(csv_path)
        st.success(f"Completed {len(df)} runs and saved CSV to `{csv_path}`.")

    df: pd.DataFrame | None = st.session_state.get("experiments_df")
    if df is not None and not df.empty:
        summary = summarize_experiments(df)
        st.dataframe(summary, use_container_width=True)

        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        grouped = (
            df.groupby("experiment_id")["qber_percent"]
            .agg(["mean", "std"])
            .reset_index()
        )
        ax.bar(
            grouped["experiment_id"],
            grouped["mean"],
            yerr=grouped["std"].fillna(0.0),
            capsize=4,
            color="#2563eb",
            alpha=0.85,
        )
        ax.axhline(11.0, color="#dc2626", linestyle="--", linewidth=1.5, label="11% QBER Threshold")
        ax.set_title("Mean QBER (%) Across Experiments E1–E6")
        ax.set_xlabel("Experiment")
        ax.set_ylabel("QBER (%)")
        ax.legend()
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        st.pyplot(fig)
        plt.close(fig)

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Experiments CSV",
            data=csv_bytes,
            file_name="bb84_experiments_e1_e6.csv",
            mime="text/csv",
        )


def render_ml_tab() -> None:
    """Render Random Forest vs fixed 11% QBER-threshold evaluation view."""
    st.subheader("ML Classifier vs Fixed 11% QBER-Threshold Baseline")

    df: pd.DataFrame | None = st.session_state.get("experiments_df")
    if df is None or df.empty:
        st.info("No batch dataset in session yet. Click below to generate E1–E6 data and train the Random Forest.")

    if st.button("Train & Evaluate ML Classifier (Seed-Disjoint Split)", type="primary"):
        if df is None or df.empty:
            df = generate_experiment_dataset(seeds=DEFAULT_SEEDS, n_bits=1000)
            st.session_state["experiments_df"] = df
        _, report, _ = evaluate_models(df)
        save_evaluation_artifacts(report)
        st.session_state["ml_report"] = report

    report = st.session_state.get("ml_report")
    if report is not None:
        st.caption(
            f"Train seeds ({len(report.train_seeds)}): {report.train_seeds} | "
            f"Test seeds ({len(report.test_seeds)}): {report.test_seeds} — Zero seed overlap verified."
        )

        comp_df = pd.DataFrame(
            [
                {
                    "Model": "Random Forest (3-Class Weighted)",
                    "Accuracy": report.rf_accuracy,
                    "Precision": report.rf_precision_weighted,
                    "Recall": report.rf_recall_weighted,
                    "F1": report.rf_f1_weighted,
                },
                {
                    "Model": "Random Forest (Eve Detection)",
                    "Accuracy": report.binary_eve_rf_accuracy,
                    "Precision": report.binary_eve_rf_precision,
                    "Recall": report.binary_eve_rf_recall,
                    "F1": report.binary_eve_rf_f1,
                },
                {
                    "Model": f"Fixed {report.baseline_qber_threshold:.0f}% QBER Baseline (Eve Detection)",
                    "Accuracy": report.binary_eve_baseline_accuracy,
                    "Precision": report.binary_eve_baseline_precision,
                    "Recall": report.binary_eve_baseline_recall,
                    "F1": report.binary_eve_baseline_f1,
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Random Forest 3-Class Confusion Matrix**")
            cm_df = pd.DataFrame(
                report.rf_confusion_matrix,
                index=[f"True: {c}" for c in CLASS_NAMES],
                columns=[f"Pred: {c}" for c in CLASS_NAMES],
            )
            st.dataframe(cm_df, use_container_width=True)
        with c2:
            st.markdown("**Feature Importances**")
            imp_df = pd.DataFrame(
                [
                    {"Feature": k, "Importance": v}
                    for k, v in report.feature_importances.items()
                ]
            ).sort_values("Importance", ascending=False)
            st.bar_chart(imp_df.set_index("Feature"))

        with st.expander("Full Evaluation JSON"):
            st.text(json.dumps(report.to_dict(), indent=2))


def main() -> None:
    st.title("Hardware-Assisted BB84 Quantum Key Distribution Simulator")
    st.caption(
        "NumPy/Python BB84 protocol simulation • ESP32 115200-baud JSON hardware panel • "
        "Experiments E1–E6 & Random Forest vs 11% QBER baseline"
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Manual Simulation",
            "2. ESP32 Serial Control",
            "3. Experiments E1–E6",
            "4. ML vs Threshold",
        ]
    )

    with tab1:
        render_manual_tab()
    with tab2:
        render_esp32_tab()
    with tab3:
        render_experiments_tab()
    with tab4:
        render_ml_tab()


if __name__ == "__main__":
    main()
