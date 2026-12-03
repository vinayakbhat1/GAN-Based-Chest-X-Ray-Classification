
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from PIL import Image

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="GAN Chest X-Ray Classification",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
ARTIFACTS_DIR = BASE_DIR / "GAN_Chest_Xray_Artifacts"
SAMPLES_DIR = ARTIFACTS_DIR / "samples"

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .main-title {
        font-size: 34px;
        font-weight: 750;
        color: #ffffff;
    }

    .subtitle {
        color: #aab4c3;
        font-size: 16px;
    }

    .metric-card {
        background-color: #1c2433;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #30394b;
    }

    .section-title {
        font-size: 23px;
        font-weight: 650;
        margin-top: 20px;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD PROJECT FILES
# ==========================================

def load_csv(filename):
    path = ARTIFACTS_DIR / filename

    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception as e:
            st.error(f"Could not read {filename}: {e}")

    return None


results_df = load_csv("results.csv")
losses_df = load_csv("gan_losses.csv")

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title(" GAN Research Dashboard")
st.sidebar.caption("Chest X-Ray Classification")

page = st.sidebar.radio(
    "Navigate",
    [
        "Project Overview",
        "Dataset & Methodology",
        "Generated X-Ray Images",
        "GAN Training Analysis",
        "A vs B Comparison",
        "Final Conclusion"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Research project comparing a CNN trained "
    "on real images with a CNN trained on real "
    "and GAN-generated NORMAL images."
)

# ==========================================
# PROJECT OVERVIEW
# ==========================================

if page == "Project Overview":

    st.markdown(
        '<div class="main-title">GAN-Based Chest X-Ray Classification</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Using Synthetic Image Generation '
        'to Address Class Imbalance in Medical Image Classification</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### Project Objective")

    st.write("""
    This project investigates whether GAN-generated synthetic NORMAL
    chest X-ray images can improve CNN classification performance
    when the training dataset has class imbalance.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        
        st.metric("Image Resolution", "64 × 64")
        st.caption("Grayscale X-ray images")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.metric("Classification Classes", "2")
        st.caption("NORMAL and PNEUMONIA")
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.metric("Experimental Seeds", "6")
        st.caption("Repeated experiments")
        st.markdown('</div>', unsafe_allow_html=True)

    st.divider()

    st.markdown("### Experimental Workflow")

    steps = [
        "Load and prepare the PneumoniaMNIST dataset",
        "Train a Conditional DCGAN",
        "Generate synthetic NORMAL X-ray images",
        "Train CNN using real images (Method A)",
        "Train CNN using real + synthetic images (Method B)",
        "Compare classification performance"
    ]

    for i, step in enumerate(steps, 1):
        st.markdown(f"**{i}.** {step}")

    st.divider()

    st.warning(
        "This is an educational research experiment. "
        "It is not a clinically validated diagnostic system."
    )


# ==========================================
# DATASET AND METHODOLOGY
# ==========================================

elif page == "Dataset & Methodology":

    st.title("Dataset & Methodology")

    st.markdown("### Dataset Information")

    dataset_info = pd.DataFrame({
        "Parameter": [
            "Dataset",
            "Image Type",
            "Image Resolution",
            "Number of Classes",
            "Class 0",
            "Class 1",
            "Training Subset",
            "Validation Set",
            "Test Set"
        ],
        "Description": [
            "PneumoniaMNIST",
            "Grayscale Chest X-Ray",
            "64 × 64 pixels",
            "2",
            "NORMAL",
            "PNEUMONIA",
            "Stratified 10% of official training split",
            "Original official validation split",
            "Original official test split (624 images)"
        ]
    })

    st.dataframe(dataset_info, use_container_width=True, hide_index=True)

    st.divider()

    st.markdown("### Conditional DCGAN")

    st.write("""
    A Conditional Deep Convolutional GAN is used to generate
    synthetic NORMAL chest X-ray images.

    The generator receives a random latent vector and a class label.
    The discriminator receives an image and its corresponding label
    to distinguish real images from generated images.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Generator")
        st.write("""
        - Latent vector size: 100
        - Label embedding size: 50
        - Transposed convolution layers
        - Batch Normalization
        - ReLU activation
        - Tanh output
        """)

    with col2:
        st.subheader("Discriminator")
        st.write("""
        - Image and label input
        - Convolutional layers
        - LeakyReLU activation
        - Real/fake classification
        """)

    st.divider()

    st.markdown("### CNN Classifier")

    st.write("""
    The CNN classifier contains three convolutional layers with
    32, 64 and 128 filters, followed by ReLU, Max Pooling,
    Adaptive Average Pooling, Dropout and a final two-class
    classification layer.
    """)

    st.markdown("### Experimental Methods")

    st.markdown("""
    **Method A: Real Only**

    CNN trained using the selected real training images.

    **Method B: Real + GAN**

    CNN trained using the same real training images along with
    GAN-generated synthetic NORMAL images.

    Both methods use the same real validation and test sets.
    """)


# ==========================================
# GENERATED X-RAY IMAGES
# ==========================================

elif page == "Generated X-Ray Images":

    st.title("GAN-Generated X-Ray Images")

    st.write(
        "Explore the synthetic chest X-ray images generated "
        "during Conditional DCGAN training."
    )

    # Display GAN result graph
    gan_graph = ARTIFACTS_DIR / "gan_results.png"

    if gan_graph.exists():
        st.subheader("GAN Training Results")
        st.image(
            str(gan_graph),
            caption="GAN loss curves and generated samples",
            use_container_width=True
        )

    st.divider()

    # Real vs generated comparison
    comparison_path = ARTIFACTS_DIR / "real_vs_gan_normal.png"

    if comparison_path.exists():
        st.subheader("Real NORMAL vs GAN-Generated NORMAL")
        st.image(
            str(comparison_path),
            caption="Comparison of real and synthetic NORMAL X-ray images",
            use_container_width=True
        )
    else:
        st.info(
            "The real_vs_gan_normal.png comparison image "
            "has not been added to the artifacts folder yet."
        )

    st.divider()

    st.subheader("Generated Samples Across Training Epochs")

    if SAMPLES_DIR.exists():

        sample_files = sorted(
            SAMPLES_DIR.glob("*.png"),
            key=lambda p: p.name
        )

        if sample_files:

            selected_sample = st.selectbox(
                "Select generated sample image",
                sample_files,
                format_func=lambda p: p.name
            )

            st.image(
                str(selected_sample),
                caption=f"Generated samples: {selected_sample.name}",
                use_container_width=True
            )

            st.caption(
                f"Total generated sample grids available: {len(sample_files)}"
            )

            with st.expander("View all generated sample grids"):

                cols = st.columns(2)

                for i, sample in enumerate(sample_files):
                    with cols[i % 2]:
                        st.image(
                            str(sample),
                            caption=sample.name,
                            use_container_width=True
                        )

        else:
            st.warning("No PNG images found in the samples folder.")

    else:
        st.warning("Samples folder not found.")

    st.divider()


# ==========================================
# GAN TRAINING ANALYSIS
# ==========================================

elif page == "GAN Training Analysis":

    st.title("GAN Training Analysis")

    if losses_df is not None:

        required_columns = {"epoch", "lossesG", "lossesD"}

        if required_columns.issubset(losses_df.columns):

            st.subheader("Generator and Discriminator Loss")

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=losses_df["epoch"],
                y=losses_df["lossesG"],
                mode="lines",
                name="Generator Loss"
            ))

            fig.add_trace(go.Scatter(
                x=losses_df["epoch"],
                y=losses_df["lossesD"],
                mode="lines",
                name="Discriminator Loss"
            ))

            fig.update_layout(
                xaxis_title="Epoch",
                yaxis_title="Loss",
                template="plotly_dark",
                hovermode="x unified",
                height=500
            )

            st.plotly_chart(fig, use_container_width=True)

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Total Epochs",
                    len(losses_df)
                )

            with col2:
                st.metric(
                    "Final Generator Loss",
                    f"{losses_df['lossesG'].iloc[-1]:.4f}"
                )

            with st.expander("View training loss data"):
                st.dataframe(losses_df, use_container_width=True)

        else:
            st.error(
                "gan_losses.csv must contain: "
                "epoch, lossesG, lossesD"
            )

    else:
        st.warning("gan_losses.csv was not found in artifacts.")


# ==========================================
# METHOD A VS METHOD B COMPARISON
# ==========================================

elif page == "A vs B Comparison":

    st.title("Method A vs Method B Comparison")

    st.write("""
    This section compares the performance of the two CNN training
    strategies across six experimental seeds.
    """)

    if results_df is not None:

        required = {"Method", "Metric", "Mean", "Std"}

        if required.issubset(results_df.columns):

            # Convert to percentage for display
            plot_df = results_df.copy()
            plot_df["Mean_Percent"] = plot_df["Mean"] * 100
            plot_df["Std_Percent"] = plot_df["Std"] * 100

            st.subheader("Performance Metrics")

            display_df = plot_df[
                ["Method", "Metric", "Mean_Percent", "Std_Percent"]
            ].copy()

            display_df.columns = [
                "Method",
                "Metric",
                "Mean (%)",
                "Standard Deviation (%)"
            ]

            display_df["Mean (%)"] = display_df["Mean (%)"].round(2)
            display_df["Standard Deviation (%)"] = (
                display_df["Standard Deviation (%)"].round(2)
            )

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            st.subheader("Metric-wise Performance Comparison")

            metric_options = plot_df["Metric"].unique().tolist()

            selected_metric = st.selectbox(
                "Select evaluation metric",
                metric_options
            )

            filtered = plot_df[
                plot_df["Metric"] == selected_metric
            ]

            fig = px.bar(
                filtered,
                x="Method",
                y="Mean_Percent",
                error_y="Std_Percent",
                color="Method",
                text_auto=".2f",
                title=f"{selected_metric}: Method A vs Method B",
                labels={
                    "Mean_Percent": "Mean Score (%)",
                    "Method": "Training Method"
                },
                template="plotly_dark"
            )

            fig.update_layout(
                yaxis_range=[0, 105],
                showlegend=False,
                height=450
            )

            st.plotly_chart(fig, use_container_width=True)

            st.divider()

            st.subheader("All Metrics Comparison")

            all_fig = px.bar(
                plot_df,
                x="Metric",
                y="Mean_Percent",
                color="Method",
                barmode="group",
                error_y="Std_Percent",
                text_auto=".2f",
                labels={
                    "Mean_Percent": "Mean Score (%)",
                    "Metric": "Evaluation Metric"
                },
                template="plotly_dark"
            )

            all_fig.update_layout(height=500)

            st.plotly_chart(
                all_fig,
                use_container_width=True
            )

            st.download_button(
                "Download Comparison Results CSV",
                data=results_df.to_csv(index=False),
                file_name="results_comparison.csv",
                mime="text/csv"
            )

        else:
            st.error(
                "results.csv must contain: "
                "Method, Metric, Mean, Std"
            )

    else:
        st.warning("results.csv was not found in artifacts.")


# ==========================================
# FINAL CONCLUSION
# ==========================================

elif page == "Final Conclusion":

    st.title("Final Results & Conclusion")

    if results_df is not None:

        # Find accuracy results
        accuracy_rows = results_df[
            results_df["Metric"].str.lower() == "accuracy"
        ]

        balanced_rows = results_df[
            results_df["Metric"].str.lower() == "balanced accuracy"
        ]

        if not accuracy_rows.empty:

            st.subheader("Accuracy Comparison")

            for _, row in accuracy_rows.iterrows():
                st.write(
                    f"**{row['Method']}**: "
                    f"{row['Mean'] * 100:.2f}% "
                    f"± {row['Std'] * 100:.2f}%"
                )

            method_a = accuracy_rows[
                accuracy_rows["Method"] == "Method A: Real Only"
            ]

            method_b = accuracy_rows[
                accuracy_rows["Method"] == "Method B: Real + GAN"
            ]

            if not method_a.empty and not method_b.empty:

                improvement = (
                    method_b["Mean"].iloc[0]
                    - method_a["Mean"].iloc[0]
                ) * 100

                st.metric(
                    "Accuracy Improvement",
                    f"{improvement:.2f} percentage points"
                )

        if not balanced_rows.empty:

            st.divider()
            st.subheader("Balanced Accuracy")

            for _, row in balanced_rows.iterrows():
                st.write(
                    f"**{row['Method']}**: "
                    f"{row['Mean'] * 100:.2f}% "
                    f"± {row['Std'] * 100:.2f}%"
                )

    else:
        st.warning(
            "Final comparison data is unavailable. "
            "Please add results.csv to the artifacts folder."
        )

    st.divider()

    st.subheader("Research Conclusion")

    st.write("""
    The experiment evaluates whether GAN-generated synthetic NORMAL
    chest X-ray images can improve CNN classification performance
    under class imbalance.

    Method A uses only real training images, while Method B combines
    real images with GAN-generated NORMAL images.

    The comparison of accuracy, balanced accuracy, NORMAL recall
    and PNEUMONIA recall helps evaluate the effect of synthetic
    data augmentation on classification performance.

    The results should be interpreted as experimental findings
    and not as evidence of clinical diagnostic reliability.
    """)

    st.info(
        "The dashboard displays the results stored in your experiment "
        "files. It does not independently train or validate a model."
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "GAN-Based Chest X-Ray Classification | "
    "Academic Research Project | "
    "Educational Use Only"
)
