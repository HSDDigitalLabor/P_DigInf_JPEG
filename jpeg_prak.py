import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import scipy.fft
from PIL import Image

# Standard JPEG-Quantisierungstabelle für Helligkeit (Luminanz Y)
JPEG_QUANT_Y = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.float32)

# Standard JPEG-Quantisierungstabelle für Farbe (Chrominanz Cb/Cr)
JPEG_QUANT_C = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
], dtype=np.float32)

# Zickzack-Reihenfolge für einen 8x8-Block (Indizes im flachen 64-Elemente-Array)
# Ordnet DCT-Koeffizienten von tiefen Frequenzen (oben links) zu hohen Frequenzen (unten rechts)
ZIGZAG_ORDER = np.array([
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
])


# =====================================================================
# Vorgegebene Hilfsfunktionen (Einlesen & Bildschirmausgabe)
# =====================================================================

def position_figure_left(x=0, y=30):
    """Richtet das aktuelle Matplotlib-Fenster links oben am Bildschirm aus."""
    manager = plt.get_current_fig_manager()
    window = getattr(manager, "window", None)
    if window is None:
        return

    try:
        if hasattr(window, "wm_geometry"):    # TkAgg
            window.wm_geometry(f"+{x}+{y}")
        elif hasattr(window, "move"):         # QtAgg / Qt5Agg / Qt6Agg / GTK3Agg
            window.move(x, y)
        elif hasattr(window, "SetPosition"):  # WXAgg
            window.SetPosition((x, y))
    except Exception:
        pass


def load_color_image(filepath):
    """Lädt ein Farbbild (RGB) und gibt es als float32-Array (H, W, 3) zurück."""
    img = Image.open(filepath).convert("RGB")
    return np.array(img, dtype=np.float32)


def show_rgb_channels(img_rgb):
    """Zeigt das Originalbild sowie den R-, G- und B-Farbüberschuss (Weiß-/Grauanteil abgezogen)."""
    img_uint8 = np.clip(img_rgb, 0, 255).astype(np.uint8)

    # Unbunten Grau-/Weißanteil (Minimum aus R, G, B) abziehen, damit weißer Hintergrund weiß bleibt.
    # Hinweis: Ohne diesen Abzug wären weiße Pixel (255, 255, 255) in allen drei Kanälen voll eingefärbt.
    gray_base = np.min(img_rgb, axis=-1)
    r_excess = np.clip(img_rgb[:, :, 0] - gray_base, 0, 255)
    g_excess = np.clip(img_rgb[:, :, 1] - gray_base, 0, 255)
    b_excess = np.clip(img_rgb[:, :, 2] - gray_base, 0, 255)

    plt.figure(figsize=(16, 4))
    plt.suptitle("Zwischenschritt 1: RGB-Farbkanäle")

    plt.subplot(1, 4, 1)
    plt.imshow(img_uint8)
    plt.title("Originalbild (RGB)")
    plt.axis("off")

    for idx, (channel, cmap, title) in enumerate([
        (r_excess, "Reds", "Rot (R)"),
        (g_excess, "Greens", "Grün (G)"),
        (b_excess, "Blues", "Blau (B)"),
    ], start=2):
        plt.subplot(1, 4, idx)
        plt.imshow(channel, cmap=cmap, vmin=0, vmax=255)
        plt.title(title)
        plt.axis("off")

    plt.tight_layout()
    position_figure_left(0, 30)
    plt.show()


def show_ycbcr_and_subsampling(y, cb, cr, cb_sub, cr_sub):
    """
    Zeigt den YCbCr-Farbraum sowie die 4:2:0-Farbunterabtastung:
    - Y: Luminanz (Helligkeit) in Graustufen
    - Cb: Blue-difference chroma (Blau-Differenzsignal, proportional zu B - Y)
    - Cr: Red-difference chroma (Rot-Differenzsignal, proportional zu R - Y)
    """
    # Farbskalen entlang der Differenzachsen (niedriger Wert -> neutral 128 -> hoher Wert)
    cmap_cb = LinearSegmentedColormap.from_list("Cb", ["#d4c800", "#808080", "#0055ff"])
    cmap_cr = LinearSegmentedColormap.from_list("Cr", ["#00b3b3", "#808080", "#e60000"])

    plt.figure(figsize=(14, 8))
    plt.suptitle("Zwischenschritt 2: YCbCr-Farbraum & 4:2:0-Farbunterabtastung")

    plots = [
        (1, y, "gray", f"Y – Helligkeit\n(Luminanz) {y.shape}"),
        (2, cb, cmap_cb, f"Cb – Blue-difference chroma\nBlau-Differenzsignal{cb.shape}"),
        (3, cr, cmap_cr, f"Cr – Red-difference chroma\nRot-Differenzsignal{cr.shape}"),
        (5, cb_sub, cmap_cb, f"Cb – unterabgetastet {cb_sub.shape}"),
        (6, cr_sub, cmap_cr, f"Cr – unterabgetastet {cr_sub.shape}"),
    ]
    for pos, data, cmap, title in plots:
        plt.subplot(2, 3, pos)
        plt.imshow(data, cmap=cmap, vmin=0, vmax=255)
        plt.title(title)
        plt.axis("off")

    plt.tight_layout()
    position_figure_left(0, 30)
    plt.show()


def show_block_pipeline(sample_data):
    """Visualisiert den kontrastreichsten 8x8-Block (Y-Kanal) inkl. Zahlenwerten und Farblegende."""
    orig_b, dct_b, q_b, rec_b = sample_data

    plt.figure(figsize=(16, 4))
    plt.suptitle("Zwischenschritt 3: Beispiel-8×8-Block (Y-Kanal)")

    plt.subplot(1, 4, 1)
    plt.imshow(orig_b + 128.0, cmap="gray", vmin=0, vmax=255)
    plt.title("Original-Block (8×8)")

    # DCT (linearer Betrag + gerundete Werte direkt im Gitter)
    abs_dct = np.abs(dct_b)
    max_dct = float(np.max(abs_dct))
    plt.subplot(1, 4, 2)
    plt.imshow(abs_dct, cmap="viridis")
    plt.title("Nach DCT")
    plt.colorbar(fraction=0.046, pad=0.04, label="|DCT-Koeffizient|")
    for (r, c), val in np.ndenumerate(dct_b):
        text_color = "black" if max_dct > 0 and abs(val) > 0.6 * max_dct else "white"
        plt.text(c, r, f"{int(round(val))}", ha="center", va="center", color=text_color, fontsize=6)

    # Quantisiert (linearer Betrag + exakte Ganzzahlen direkt im Gitter)
    abs_q = np.abs(q_b)
    max_q = float(np.max(abs_q))
    plt.subplot(1, 4, 3)
    plt.imshow(abs_q, cmap="viridis")
    plt.title(f"Quantisiert ({int(np.sum(q_b == 0))}/64 Nullen)")
    plt.colorbar(fraction=0.046, pad=0.04, label="|Quantisierter Wert|")
    for (r, c), val in np.ndenumerate(q_b):
        text_color = "black" if max_q > 0 and abs(val) > 0.6 * max_q else "white"
        plt.text(c, r, f"{int(round(val))}", ha="center", va="center", color=text_color, fontsize=7)

    plt.subplot(1, 4, 4)
    plt.imshow(np.clip(rec_b + 128.0, 0, 255), cmap="gray", vmin=0, vmax=255)
    plt.title("Nach IDCT (rekonstruiert)")

    plt.tight_layout()
    position_figure_left(0, 30)
    plt.show()


def show_results(original_rgb, reconstructed_rgb, quality_factor, compression_ratio):
    """Zeigt das Originalbild und das rekonstruierte Bild direkt auf dem Bildschirm an."""
    plt.figure(figsize=(13, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(np.clip(original_rgb, 0, 255).astype(np.uint8))
    plt.title("Originalbild (RGB)")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(np.clip(reconstructed_rgb, 0, 255).astype(np.uint8))
    plt.title(
        f"Rekonstruiert (Qualitätsfaktor={quality_factor}, "
        f"Kompressionsfaktor={compression_ratio:.2f}x)"
    )
    plt.axis("off")

    plt.tight_layout()
    position_figure_left(0, 30)
    plt.show()


# =====================================================================
# Praktikumsaufgabe: JPEG-Quellenkodierung (Vorwärts- & Rückwärtspfad)
# =====================================================================

# --- Aufgabe 1: Farbraumumrechnung (Trennung von Helligkeit und Farbe) ---

def rgb_to_ycbcr(img_rgb):
    """
    Hintergrund (Signalverarbeitung):
    Das menschliche Auge nimmt Helligkeitsunterschiede (Luminanz Y) deutlich schärfer
    wahr als Farbunterschiede (Chrominanz Cb, Cr). Durch die Umrechnung von RGB nach
    YCbCr werden Helligkeit und Farbe voneinander getrennt, um sie später unterschiedlich
    stark komprimieren zu können.
    """
    r = img_rgb[:, :, 0]
    g = img_rgb[:, :, 1]
    b = img_rgb[:, :, 2]

    y = # TODO A1
    cb = # TODO A1
    cr = # TODO A1

    return y, cb, cr


def ycbcr_to_rgb(y, cb, cr):
    """Inverse Farbraumumrechnung von YCbCr zurück in den RGB-Farbraum zur Darstellung."""
    r = # TODO A1
    g = # TODO A1
    b = # TODO A1

    img_rgb = np.stack([r, g, b], axis=-1)
    return np.clip(img_rgb, 0, 255)


# --- Aufgabe 2: Reduzieren der Farbinformation (4:2:0-Farbunterabtastung) ---

def subsample_chroma(channel):
    """Reduziert die räumliche Auflösung eines Farbkanals in Höhe und Breite um Faktor 2."""
    # Einfache Unterabtastung ohne Tiefpassfilter (in der Praxis oft 2x2-Mittelung gegen Aliasing)
    subsampled = # TODO A2
    return subsampled


def upsample_chroma(channel):
    """Hochabtastung: Rekonstruiert die ursprüngliche Bildgröße eines unterabgetasteten Farbkanals."""
    upsampled_rows = # TODO A2
    upsampled = # TODO A2
    return upsampled


# --- Aufgabe 3: Bildung von 8x8-Blöcken (inkl. Pegelverschiebung) ---

def split_into_blocks(channel):
    """Teilt einen Kanal in 8x8-Blöcke auf und führt die Pegelverschiebung (-128) durch."""
    h, w = channel.shape
    assert h % 8 == 0 and w % 8 == 0, "Bildabmessungen müssen durch 8 teilbar sein!"

    blocks = []
    for i in range(0, h, 8):
        for j in range(0, w, 8):
            block = # TODO A3
            blocks.append(block)

    return np.array(blocks), channel.shape


def merge_blocks(blocks, original_shape):
    """Fügt 8x8-Blöcke wieder zu einem Kanal zusammen (inkl. +128 und Begrenzung auf [0, 255])."""
    h, w = original_shape
    reconstructed = np.zeros((h, w), dtype=np.float32)

    idx = 0
    for i in range(0, h, 8):
        for j in range(0, w, 8):
            reconstructed[i : i + 8, j : j + 8] = # TODO A3
            idx += 1

    return np.clip(reconstructed, 0, 255)


# --- Aufgabe 4: Diskrete Kosinustransformation (Ortsbereich <-> Frequenzbereich) ---

def apply_dct(block):
    """Wendet die 2D-DCT-II (orthonormal) auf einen 8x8-Block an."""
    dct_block = # TODO A4
    return dct_block


def apply_idct(dct_block):
    """Wendet die inverse 2D-DCT-II (orthonormal) auf einen 8x8-Block an."""
    spatial_block = # TODO A4
    return spatial_block


# --- Aufgabe 5: Quantisierung (eigentliche verlustbehaftete Kompression) ---

def quantize(dct_block, q_table):
    """Quantisiert die DCT-Koeffizienten mithilfe der Quantisierungstabelle."""
    q_block = # TODO A5
    return q_block


def dequantize(q_block, q_table):
    """Skaliert die quantisierten Koeffizienten wieder zurück."""
    dequant_block =# TODO A5
    return dequant_block


# --- Aufgabe 6: Lauflängencodierung (RLE mit Zickzack-Abtastung -> Redundanzreduktion) ---

def rle_encode(q_block):
    """Liest einen 8x8-Block im Zickzack aus und codiert ihn als Liste von (Wert, Anzahl)-Tupeln."""
    flat_zigzag = q_block.flatten()[ZIGZAG_ORDER]

    encoded = []
    current_val = flat_zigzag[0]
    count = 1

    for val in flat_zigzag[1:]:
        # TODO A6

    encoded.append((current_val, count))
    return encoded


def rle_decode(encoded_block):
    """Decodiert eine RLE-Liste zurück in einen 8x8-Block (inkl. inverser Zickzack-Abtastung)."""
    flat_zigzag = []
    for val, count in encoded_block:
        # TODO A6

    flat_block = np.zeros(64, dtype=np.float32)
    flat_block[ZIGZAG_ORDER] = flat_zigzag
    return flat_block.reshape((8, 8))


# =====================================================================
# Vorgegebene Verarbeitungskette & main()
# =====================================================================

def process_channel(channel, q_table):
    """Führt Blockbildung, DCT, Quantisierung, RLE und den kompletten Rückweg für einen Kanal aus."""
    blocks, shape = split_into_blocks(channel)
    sample_idx = int(np.argmax(np.var(blocks, axis=(1, 2))))  # Block mit dem stärksten Kontrast
    sample_orig = sample_dct = sample_q = sample_rec = None

    # Vorwärtspfad: DCT -> Quantisierung -> RLE
    encoded_blocks = []
    for i, block in enumerate(blocks):
        dct_block = apply_dct(block)
        q_block = quantize(dct_block, q_table)
        rle_data = rle_encode(q_block)
        encoded_blocks.append(rle_data)

        if i == sample_idx:
            sample_orig, sample_dct, sample_q = block, dct_block, q_block

    original_values = blocks.size
    rle_values = sum(len(b) * 2 for b in encoded_blocks)

    # Rückwärtspfad: Inverse RLE -> Dequantisierung -> IDCT
    reconstructed_blocks = []
    for i, rle_data in enumerate(encoded_blocks):
        q_block = rle_decode(rle_data)
        dequant_block = dequantize(q_block, q_table)
        spatial_block = apply_idct(dequant_block)
        reconstructed_blocks.append(spatial_block)

        if i == sample_idx:
            sample_rec = spatial_block

    reconstructed_channel = merge_blocks(reconstructed_blocks, shape)
    sample_data = (sample_orig, sample_dct, sample_q, sample_rec)
    return reconstructed_channel, original_values, rle_values, sample_data


def main():
    SHOW_STEPS = False  # Auf False setzen, um nur das Endergebnis anzuzeigen

    # 1. Farbbild einlesen (vorgegeben)
    original_rgb = load_color_image("Red_Apple_512px.bmp")
    if SHOW_STEPS:
        show_rgb_channels(original_rgb)

    # Qualitätsfaktor (höher = stärkere Kompression, z. B. 1, 2, 5, 10)
    quality_factor = 10
    dct_scale = 16  # bzw. kalibrierter Wert für 8x8 2D-DCT-II
    q_table_y = np.maximum(JPEG_QUANT_Y * quality_factor * dct_scale, 1.0)
    q_table_c = np.maximum(JPEG_QUANT_C * quality_factor * dct_scale, 1.0)

    # 2. Farbraumumrechnung (RGB -> YCbCr)
    y, cb, cr = rgb_to_ycbcr(original_rgb)

    # 3. Farbinformation reduzieren (4:2:0-Farbunterabtastung für Cb und Cr)
    cb_sub = subsample_chroma(cb)
    cr_sub = subsample_chroma(cr)
    if SHOW_STEPS:
        show_ycbcr_and_subsampling(y, cb, cr, cb_sub, cr_sub)

    # 4. Blockbildung, DCT, Quantisierung, RLE & jeweils invers pro Kanal
    y_rec, orig_y, rle_y, sample_y = process_channel(y, q_table_y)
    cb_rec_sub, orig_cb, rle_cb, _ = process_channel(cb_sub, q_table_c)
    cr_rec_sub, orig_cr, rle_cr, _ = process_channel(cr_sub, q_table_c)
    if SHOW_STEPS:
        show_block_pipeline(sample_y)

    # 5. Farbinformation wieder hochabtasten (Hochabtastung)
    cb_rec = upsample_chroma(cb_rec_sub)
    cr_rec = upsample_chroma(cr_rec_sub)

    # 6. Rückumrechnung (YCbCr -> RGB)
    reconstructed_rgb = ycbcr_to_rgb(y_rec, cb_rec, cr_rec)

    # Kompressionsstatistik auf Wertebene (vor Entropie-/Huffman-Codierung)
    total_original = original_rgb.size
    after_subsampling = y.size + cb_sub.size + cr_sub.size
    total_rle = rle_y + rle_cb + rle_cr
    compression_ratio = total_original / total_rle
    reduction_pct = (1 - total_rle / total_original) * 100

    print(f"Qualitätsfaktor:                 {quality_factor}")
    print(f"Originalwerte (RGB):             {total_original}")
    print(f"Nach 4:2:0-Farbunterabtastung:   {after_subsampling} Werte ({total_original / after_subsampling:.2f}x)")
    print(f"Nach DCT + Quantisierung + RLE:  {total_rle} Werte")
    print(f"Kompressionsfaktor (Werte):      {compression_ratio:.2f}x ({reduction_pct:.1f} % weniger Werte)")

    # 7. Direkte Bildschirmausgabe (vorgegeben)
    show_results(original_rgb, reconstructed_rgb, quality_factor, compression_ratio)


if __name__ == "__main__":
    main()