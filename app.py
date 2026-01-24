import streamlit as st
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import io

# Import detection logic
from detection import detect_objects_from_image


def main():
    st.set_page_config(
        page_title="Automatic Object Detection",
        layout="wide"
    )

    st.title("Automatic Object Detection System")
    st.markdown(
        """
        Sistem ini **secara otomatis mendeteksi jenis background**
        (putih atau berwarna).
        """
    )

    # ================== SIDEBAR ==================
    with st.sidebar:
        st.header("Upload Image")
        uploaded_file = st.file_uploader(
            "Pilih gambar",
            type=["png", "jpg", "jpeg", "bmp"]
        )

        st.divider()

    # ================== MAIN ==================
    if uploaded_file is not None:
        image = np.array(Image.open(uploaded_file))

        with st.spinner("Mendeteksi objek..."):
            # Deteksi objek (AUTO)
            objects, labels_final, mask, distance, markers = detect_objects_from_image(
                image=image,
                background_mode="auto",
                enable_circularity_filter=None,
                debug=False
            )

        # ================== INFO ==================
        st.success(
            f"**Objek terdeteksi:** `{len(objects)}`"
        )

        # ================== STATS ==================
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Jumlah Objek", len(objects))
        with col2:
            if objects:
                st.metric(
                    "Rata-rata Area",
                    f"{np.mean([o['area'] for o in objects]):.0f} px²"
                )

        # ================== VISUALIZATION ==================
        fig, ax = plt.subplots(2, 3, figsize=(18, 12))

        ax[0, 0].imshow(image)
        ax[0, 0].set_title("Original Image")
        ax[0, 0].axis("off")

        ax[0, 1].imshow(mask, cmap="gray")
        ax[0, 1].set_title("Binary Mask (Auto)")
        ax[0, 1].axis("off")

        ax[0, 2].imshow(distance, cmap="jet")
        ax[0, 2].set_title("Distance Transform")
        ax[0, 2].axis("off")

        ax[1, 0].imshow(markers, cmap="nipy_spectral")
        ax[1, 0].set_title("Watershed Markers")
        ax[1, 0].axis("off")

        ax[1, 1].imshow(labels_final, cmap="nipy_spectral")
        ax[1, 1].set_title("Final Labels")
        ax[1, 1].axis("off")

        ax[1, 2].imshow(image)
        ax[1, 2].set_title(f"Hasil Deteksi ({len(objects)} objek)")
        for obj in objects:
            x1, y1, x2, y2 = map(int, obj["bbox"])
            cx, cy = map(int, obj["centroid"])
            ax[1, 2].plot(
                [x1, x2, x2, x1, x1],
                [y1, y1, y2, y2, y1],
                "r",
                linewidth=2
            )
            ax[1, 2].plot(cx, cy, "go")
        ax[1, 2].axis("off")

        plt.tight_layout()
        st.pyplot(fig)

        # ================== DOWNLOAD ==================
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)

        st.download_button(
            "Download Result Image",
            data=buf,
            file_name=f"result_{uploaded_file.name}",
            mime="image/png"
        )

        plt.close()

        # ================== DETAILS ==================
        with st.expander("Detail Objek"):
            for i, obj in enumerate(objects, 1):
                st.write(
                    f"**Objek {i}** | "
                    f"Area: `{obj['area']} px²` | "
                    f"Centroid: `{tuple(map(int, obj['centroid']))}`"
                )

    else:
        st.info("Upload gambar untuk memulai deteksi objek.")


if __name__ == "__main__":
    main()
