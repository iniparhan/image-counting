"""Object detection logic for Streamlit app."""
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, distance_transform_edt, label, gaussian_filter
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

# Parameters
BORDER_THICKNESS = 8
MIN_DISTANCE_WATERSHED = 10
MIN_AREA = 100  # lowered to capture smaller objects
MIN_CIRCULARITY = 0.4

# ==================== HELPERS ====================
def _rgb(img):
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    return img[..., :3] if img.shape[-1] == 4 else img

def _corner_stats(img):
    img = _rgb(img).astype(np.float32)
    h, w = img.shape[:2]
    sz = max(10, min(h, w) // 15)
    c = np.concatenate([
        img[:sz, :sz].reshape(-1, 3), img[:sz, -sz:].reshape(-1, 3),
        img[-sz:, :sz].reshape(-1, 3), img[-sz:, -sz:].reshape(-1, 3)
    ], axis=0)
    return np.median(c, axis=0), float(np.median(np.mean(c, axis=1))), c

def _suppress_shadows(mask, img):
    rgb = _rgb(img).astype(np.float32) / 255.0
    mx, mn = np.max(rgb, axis=-1), np.min(rgb, axis=-1)
    sat = np.zeros_like(mx)
    m = mx > 1e-6
    sat[m] = (mx[m] - mn[m]) / mx[m]
    gray = np.mean(rgb, axis=-1)
    grad_x = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    grad_y = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    gradient = np.sqrt(grad_x**2 + grad_y**2)
    is_shadow = (sat < 0.12) & (gradient < 0.04) & (mx > 0.25) & (mx < 0.75)
    result = mask.copy()
    result[is_shadow] = 0
    return result

# ==================== SEGMENTATION ====================
def _segment_by_diff(img):
    img_f = _rgb(img).astype(np.float32)
    gray = np.mean(img_f, axis=2)
    h, w = gray.shape
    bg_rgb, bg_gray, samples = _corner_stats(img)
    s_gray = np.mean(samples, axis=1)
    diff_bg = np.abs(s_gray - bg_gray)
    dist_bg = np.sqrt(np.sum((samples - bg_rgb[None, :]) ** 2, axis=1))
    diff_thr = min(55.0, max(6.0, float(np.percentile(diff_bg, 80)) + 6.0))
    dist_thr = min(120.0, max(18.0, float(np.percentile(dist_bg, 80)) + 18.0))
    diff = np.abs(gray - bg_gray)
    dist = np.sqrt(np.sum((img_f - bg_rgb[None, None, :]) ** 2, axis=2))
    fg = (diff > diff_thr) | (dist > dist_thr)
    k = np.ones((2, 2), dtype=bool)
    fg = binary_dilation(binary_erosion(fg, k), k)
    lab, n = label(fg)
    if n > 0:
        counts = np.bincount(lab.ravel())
        for g in np.where(counts > int(0.60 * h * w))[0]:
            if g != 0:
                fg[lab == g] = 0
    return fg.astype(np.uint8)

def _segment_color_distance(img):
    img_f = _rgb(img).astype(np.float32)
    bg_rgb, _, _ = _corner_stats(img)
    color_dist = np.sqrt(np.sum((img_f - bg_rgb[None, None, :]) ** 2, axis=2))
    h, w = img_f.shape[:2]
    sz = max(10, min(h, w) // 15)
    corners = np.concatenate([
        img_f[:sz, :sz].reshape(-1, 3), img_f[:sz, -sz:].reshape(-1, 3),
        img_f[-sz:, :sz].reshape(-1, 3), img_f[-sz:, -sz:].reshape(-1, 3)
    ])
    bg_std = float(np.std(np.sqrt(np.sum((corners - bg_rgb[None, :]) ** 2, axis=1))))
    threshold = max(2.5 * bg_std + 10.0, 25.0)
    fg = (color_dist > threshold).astype(np.uint8)
    k = np.ones((5, 5), dtype=bool)
    fg = binary_erosion(fg, k)
    fg = binary_dilation(fg, k, iterations=2)
    return binary_fill_holes(fg).astype(np.uint8)

def _segment_white_bg(img):
    gray = np.mean(_rgb(img).astype(np.float32), axis=2)
    h, w = gray.shape
    sz = max(10, min(h, w) // 15)
    corners = np.concatenate([
        gray[:sz, :sz].ravel(), gray[:sz, -sz:].ravel(),
        gray[-sz:, :sz].ravel(), gray[-sz:, -sz:].ravel()
    ])
    bg_median = float(np.median(corners))
    bg_std = float(np.std(corners))
    k = 2.5 if bg_std < 10 else (2.0 if bg_std < 20 else 1.5)
    threshold = max(min(bg_median - (k * bg_std), bg_median - 15), 100)
    fg = (gray < threshold).astype(np.uint8)
    k2 = np.ones((2, 2), dtype=bool)
    return binary_dilation(binary_erosion(fg, k2), k2)

def _mask_stats(binary):
    binary = (binary > 0).astype(np.uint8)
    h, w = binary.shape
    total = h * w
    fg = int(np.sum(binary))
    lab, n = label(binary)
    if n > 0:
        counts = np.bincount(lab.ravel())
        areas = counts[1:] if len(counts) > 1 else np.array([], dtype=int)
        largest = int(np.max(areas)) if len(areas) else 0
    else:
        largest, areas = 0, np.array([], dtype=int)
    holes = int(np.sum(binary_fill_holes(binary)) - fg)
    return {
        "fg_ratio": fg / max(1, total),
        "components": n,
        "largest_ratio": largest / max(1, total),
        "hole_ratio": holes / max(1, total),
        "median_area": float(np.median(areas)) if len(areas) else 0.0,
        "small_ratio": float(np.mean(areas < max(200, 2 * MIN_AREA))) if len(areas) else 0.0,
    }

def _score_mask(binary):
    s = _mask_stats(binary)
    score = 0.0
    if s["fg_ratio"] < 0.01 or s["fg_ratio"] > 0.70:
        score -= 3.0
    else:
        score += 2.0 + (1.0 if 0.05 <= s["fg_ratio"] <= 0.50 else 0)
    if s["components"] == 0:
        score -= 3.0
    elif s["components"] > 300:
        score -= 4.0
    elif s["components"] > 180:
        score -= 3.0
    elif s["components"] > 120:
        score -= 2.0
    elif s["components"] > 80:
        score -= 1.0
    else:
        score += 1.0
    if s["components"] > 80 and s["median_area"] < 600:
        score -= 3.0
    if s["components"] > 120 and s["small_ratio"] > 0.65:
        score -= 3.0
    if s["largest_ratio"] > 0.80:
        score -= 3.0
    elif s["largest_ratio"] > 0.60:
        score -= 1.5
    score += 0.5 if s["hole_ratio"] < 0.03 else (-0.5 if s["hole_ratio"] < 0.10 else -1.5)
    return score

def _morph_cleanup(m, open_k=2, close_k=3):
    m = (m > 0).astype(np.uint8)
    if open_k > 0:
        k_o = np.ones((open_k, open_k), bool)
        m = binary_dilation(binary_erosion(m, k_o), k_o)
    if close_k > 0:
        k_c = np.ones((close_k, close_k), bool)
        m = binary_erosion(binary_dilation(m, k_c), k_c)
    return m.astype(np.uint8)

def segment_auto(img):
    mask_white_bg = _segment_white_bg(img)
    mask_color_dist = _segment_color_distance(img)
    mask_union = ((mask_white_bg > 0) | (mask_color_dist > 0)).astype(np.uint8)
    candidates = [
        ("union", mask_union, 1, 1),
        ("color_dist", mask_color_dist, 1, 1),
        ("white_bg", mask_white_bg, 1, 1),
        ("diff", _segment_by_diff(img), 1, 2),
    ]
    best_score, best_mask = -1e9, None
    for _name, m, ok, ck in candidates:
        m2 = _morph_cleanup(m, ok, ck)
        m2 = _suppress_shadows(m2, img)
        m2 = binary_fill_holes(m2).astype(np.uint8)
        sc = _score_mask(m2)
        if sc > best_score:
            best_score, best_mask = sc, m2
    return best_mask if best_mask is not None else _morph_cleanup(candidates[0][1], 2, 2)

def segment_objects(img, mode="auto"):
    return segment_auto(img)

# ==================== MORPHOLOGY ====================
def morph_open(binary, k=3):
    kernel = np.ones((k, k), bool)
    return binary_dilation(binary_erosion(binary, kernel), kernel)

def morph_close(binary, k=5):
    kernel = np.ones((k, k), bool)
    return binary_erosion(binary_dilation(binary, kernel), kernel)

def remove_border_objects(binary, thickness):
    labeled, _ = label(binary)
    h, w = binary.shape
    border_labels = set()
    for i in range(thickness):
        border_labels |= set(labeled[i, :]) | set(labeled[-i - 1, :]) | set(labeled[:, i]) | set(labeled[:, -i - 1])
    border_labels.discard(0)
    for lbl in border_labels:
        binary[labeled == lbl] = 0
    return binary

# ==================== WATERSHED ====================
def apply_watershed(binary, min_distance=MIN_DISTANCE_WATERSHED, debug=False):
    if np.sum(binary) == 0:
        return np.zeros_like(binary, dtype=int), np.zeros_like(binary, dtype=float), np.zeros_like(binary, dtype=int)
    labeled_cc, num_cc = label(binary)
    if num_cc > 0:
        counts = np.bincount(labeled_cc.ravel())
        areas_cc = counts[1:] if len(counts) > 1 else np.array([], dtype=int)
        areas_cc = areas_cc[areas_cc >= MIN_AREA]
        median_area_cc = float(np.median(areas_cc)) if areas_cc.size else 0.0
    else:
        median_area_cc = 0.0
    if median_area_cc > 0:
        min_distance = max(int(np.sqrt(median_area_cc / np.pi) * 0.35), 8)
    split_thr = 1.25 * median_area_cc if median_area_cc > 0 else 0.0
    final_labels = np.zeros_like(binary, dtype=int)
    current_label = 1
    markers_vis = np.zeros_like(binary, dtype=int)
    for i in range(1, num_cc + 1):
        comp = labeled_cc == i
        area = int(np.sum(comp))
        if area >= MIN_AREA:
            if split_thr > 0 and area <= split_thr and num_cc > 1:
                final_labels[comp] = current_label
                markers_vis[comp] = current_label
                current_label += 1
                continue
            is_very_large = median_area_cc > 0 and area > median_area_cc * 1.5
            
            ys, xs = np.where(comp)
            if len(xs) > 0:
                bbox_h = ys.max() - ys.min() + 1
                bbox_w = xs.max() - xs.min() + 1
                bbox_area = bbox_h * bbox_w
                compactness = area / max(bbox_area, 1)
                is_irregular = compactness < 0.65  # More sensitive to merged objects
                
                # Calculate circularity to detect round/intact objects
                perimeter = float(np.sum(comp ^ binary_erosion(comp)))
                circularity = (4 * np.pi * area / (perimeter**2)) if perimeter > 0 else 0.0
                is_round = circularity > 0.72  # Only very round objects
            else:
                is_irregular = False
                is_round = False
            
            # Skip watershed only for very round small objects
            if is_round and area < median_area_cc * 1.2:
                final_labels[comp] = current_label
                markers_vis[comp] = current_label
                current_label += 1
                continue
            
            if is_very_large and is_irregular:
                comp_eroded = comp
            else:
                comp_eroded = binary_erosion(comp, iterations=1 if area < median_area_cc * 2.0 else 0)
            
            if np.sum(comp_eroded) > 0:
                dist_eroded = distance_transform_edt(comp_eroded)
                if is_very_large:
                    h = max(dist_eroded.max() * 0.12, 1.5)
                    dist_eroded = np.maximum(dist_eroded - h, 0)
                
                # Smooth distance map to reduce noise from texture/gradient
                dist_smoothed = gaussian_filter(dist_eroded, sigma=1.2)
                
                # Dynamic threshold based on peak of this component (h-maxima suppression)
                dist_max = dist_smoothed.max()
                # Lower threshold to detect more merged objects
                threshold_abs = 0.48 * dist_max if is_very_large else 0.52 * dist_max
                
                # More sensitive peak detection for merged objects
                if is_irregular and is_very_large:
                    adaptive_min_dist = max(int(min_distance * 0.45), 6)
                else:
                    adaptive_min_dist = max(int(min_distance * (0.42 if is_very_large else 0.95)), 6)
                
                coords = peak_local_max(
                    dist_smoothed, min_distance=adaptive_min_dist,
                    labels=comp_eroded, exclude_border=False, threshold_abs=threshold_abs
                )
                
                # Cap maximum markers per component to prevent over-splitting
                if len(coords) > 1 and median_area_cc > 0:
                    max_seeds = max(1, int(area / (0.9 * median_area_cc)))
                    if len(coords) > max_seeds:
                        # Keep only top-k peaks by distance value
                        peak_values = [dist_smoothed[r, c] for r, c in coords]
                        top_indices = np.argsort(peak_values)[-max_seeds:]
                        coords = coords[top_indices]
                
                if len(coords) > 1:
                    markers = np.zeros_like(dist_eroded, dtype=int)
                    for j, (r, c) in enumerate(coords, 1):
                        markers[r, c] = j
                    labels_ws = watershed(-dist_eroded, markers, mask=comp)
                    for j in np.unique(labels_ws):
                        if j == 0:
                            continue
                        markers_vis[labels_ws == j] = current_label
                        final_labels[labels_ws == j] = current_label
                        current_label += 1
                else:
                    final_labels[comp] = current_label
                    if len(coords) == 1:
                        markers_vis[comp] = current_label
                    current_label += 1
            else:
                final_labels[comp] = current_label
                markers_vis[comp] = current_label
                current_label += 1
        else:
            final_labels[comp] = current_label
            markers_vis[comp] = current_label
            current_label += 1
    distance = distance_transform_edt(binary)
    if debug:
        print(f"watershed: cc={num_cc}, labels={len(np.unique(final_labels)) - 1}")
    return final_labels, distance, markers_vis

# ==================== FILTERING ====================
def calculate_props(mask):
    area = int(np.sum(mask))
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return {
        "area": area,
        "centroid": (float(xs.mean()), float(ys.mean())),
        "bbox": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
    }

def calculate_circularity(mask):
    area = float(np.sum(mask))
    perimeter = float(np.sum(mask ^ binary_erosion(mask)))
    return float(min(4 * np.pi * area / (perimeter**2), 1.0)) if perimeter > 0 else 0.0

def filter_objects(labels_in, min_area, min_circularity=0):
    filtered = np.zeros_like(labels_in)
    new_label = 1
    objects = []
    for lbl in np.unique(labels_in):
        if lbl == 0:
            continue
        mask = labels_in == lbl
        props = calculate_props(mask)
        if props is None or props["area"] < int(min_area):
            continue
        if min_circularity > 0:
            circ = calculate_circularity(mask)
            props["circularity"] = circ
            if circ < float(min_circularity):
                continue
        else:
            props["circularity"] = None
        filtered[mask] = new_label
        objects.append(props)
        new_label += 1
    return filtered, objects

# ==================== MAIN DETECTION ====================
def detect_objects_from_image(image, background_mode="auto", enable_circularity_filter=None, debug=False):
    if enable_circularity_filter is None:
        circ_threshold = MIN_CIRCULARITY
    elif enable_circularity_filter is True:
        circ_threshold = 0.5
    elif enable_circularity_filter is False:
        circ_threshold = 0
    else:
        circ_threshold = float(enable_circularity_filter)

    mask = segment_objects(image, mode=background_mode)
    mask = morph_open(mask, 1)
    # Use smaller closing to avoid merging close objects
    kernel_close = np.ones((2, 2), bool)
    mask = binary_erosion(binary_dilation(mask, kernel_close), kernel_close)
    mask = binary_fill_holes(mask)

    if BORDER_THICKNESS > 0 and np.sum(mask) > 0:
        mask = remove_border_objects(mask.copy(), BORDER_THICKNESS)

    labels_ws, distance, markers = apply_watershed(mask, debug=debug)
    labels_final, objects = filter_objects(labels_ws, MIN_AREA, min_circularity=0)
    return objects, labels_final, mask, distance, markers
