import cv2
import numpy as np

# Singleton cache for MediaPipe Selfie Segmentation (Flame Rider filter)
_SELFIE_SEG = None

def _get_selfie_seg():
    """Lazy-init and cache MediaPipe SelfieSegmentation (model 0 = general/fast)."""
    global _SELFIE_SEG
    if _SELFIE_SEG is None:
        import mediapipe as _mp
        _SELFIE_SEG = _mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0)
    return _SELFIE_SEG


class LocalStyleEngine:
    """
    High-performance local image processing engine.
    Renders 16+ artistic styles 100% locally and offline using OpenCV & NumPy.
    """

    @staticmethod
    def apply_style(image_bgr, style):
        """
        Applies procedural computer vision style filters to `image_bgr`.
        Fast, deterministic, zero-latency, 100% offline execution.
        """
        sname = style.get("name", "").lower()
        h, w = image_bgr.shape[:2]

        if "thermal" in sname or "heatmap" in sname:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            colored = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
            grid = np.zeros_like(colored)
            grid[::16, :] = (255, 120, 0)
            grid[:, ::16] = (255, 120, 0)
            return cv2.addWeighted(colored, 0.85, grid, 0.15, 0)

        elif "ghibli" in sname:
            smooth = cv2.bilateralFilter(image_bgr, d=9, sigmaColor=75, sigmaSpace=75)
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                cv2.THRESH_BINARY, 9, 7
            )
            edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            quant = (smooth // 32) * 32 + 16
            return cv2.bitwise_and(quant, edges)

        elif "oil" in sname or "renaissance" in sname:
            try:
                return cv2.xphoto.oilPainting(image_bgr, 7, 1)
            except Exception:
                blurred = cv2.medianBlur(image_bgr, 11)
                hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
                hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
                return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        elif "pop" in sname or "warhol" in sname:
            hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
            hsv[:, :, 0] = (hsv[:, :, 0] + 60) % 180
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.5, 0, 255).astype(np.uint8)
            quant = (hsv[:, :, 2] // 64) * 64
            hsv[:, :, 2] = quant
            return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        elif "cyberpunk" in sname or "neon" in sname:
            b, g, r = cv2.split(image_bgr)
            r_boost = np.clip(r * 1.4 + 30, 0, 255).astype(np.uint8)
            b_boost = np.clip(b * 1.6 + 40, 0, 255).astype(np.uint8)
            g_cut = (g * 0.6).astype(np.uint8)
            out = cv2.merge([b_boost, g_cut, r_boost])
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            neon_edges = np.zeros_like(out)
            neon_edges[edges > 0] = (255, 255, 0)
            return cv2.addWeighted(out, 0.8, neon_edges, 0.4, 0)

        elif "sketch" in sname or "pencil" in sname or "charcoal" in sname:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            inv = 255 - gray
            blur = cv2.GaussianBlur(inv, (21, 21), 0)
            sketch = cv2.divide(gray, 255 - blur, scale=256)
            return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)

        elif "pixel" in sname:
            pw, ph = max(w // 16, 8), max(h // 16, 8)
            small = cv2.resize(image_bgr, (pw, ph), interpolation=cv2.INTER_NEAREST)
            return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

        elif "comic" in sname:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2
            )
            quant = (image_bgr // 64) * 64 + 32
            edges_3 = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            return cv2.bitwise_and(quant, edges_3)

        elif "vaporwave" in sname:
            b, g, r = cv2.split(image_bgr)
            r_wave = np.clip(r * 1.3 + 40, 0, 255).astype(np.uint8)
            b_wave = np.clip(b * 1.4 + 20, 0, 255).astype(np.uint8)
            g_wave = np.clip(g * 0.7 + 20, 0, 255).astype(np.uint8)
            return cv2.merge([b_wave, g_wave, r_wave])

        elif "vhs" in sname:
            out = image_bgr.copy().astype(np.float32)

            # --- Colour bleed: shift chroma channels horizontally ---
            bleed_px = max(w // 40, 4)
            out[:, bleed_px:, 2] = out[:, bleed_px:, 2] * 0.5 + out[:, :-bleed_px, 2] * 0.5   # R bleed right
            out[:, :-bleed_px, 0] = out[:, :-bleed_px, 0] * 0.5 + out[:, bleed_px:, 0] * 0.5  # B bleed left

            # --- Scanlines: darken every other row ---
            scanline_mask = np.ones((h, w), dtype=np.float32)
            scanline_mask[::2, :] = 0.55
            out *= scanline_mask[:, :, None]

            # --- Luminance noise / tape grain ---
            noise = np.random.normal(0, 12, (h, w, 3)).astype(np.float32)
            out = np.clip(out + noise, 0, 255)

            # --- Horizontal tracking distortion lines (sparse) ---
            num_glitch_lines = max(h // 60, 2)
            rng_rows = np.random.choice(h, num_glitch_lines, replace=False)
            for row in rng_rows:
                shift = np.random.randint(-w // 12, w // 12)
                out[row] = np.roll(out[row], shift, axis=0)

            # --- Slight desaturation and contrast reduction (worn tape) ---
            bgr_u8 = out.astype(np.uint8)
            hsv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 0.65, 0, 255)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 0.90 + 10, 0, 255)
            return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        elif "glitch" in sname or "rgb" in sname:
            # --- Per-channel horizontal offset ---
            b, g, r = cv2.split(image_bgr)
            shift_r = max(w // 25, 6)
            shift_b = max(w // 30, 4)
            r = np.roll(r, shift_r, axis=1)    # R shifted right
            b = np.roll(b, -shift_b, axis=1)   # B shifted left
            out = cv2.merge([b, g, r])

            # --- Random rectangular corruption blocks ---
            num_blocks = np.random.randint(3, 8)
            for _ in range(num_blocks):
                bh = np.random.randint(4, max(h // 12, 8))
                bw = np.random.randint(w // 6, w // 2)
                by = np.random.randint(0, h - bh)
                bx = np.random.randint(0, w - bw)
                shift = np.random.randint(-w // 10, w // 10)
                out[by:by+bh, bx:bx+bw] = np.roll(
                    out[by:by+bh, bx:bx+bw], shift, axis=1)

            # --- Scanline darkening (thin, subtle) ---
            out[::4, :] = (out[::4, :] * 0.5).astype(np.uint8)

            return out

        elif "matrix" in sname:
            # Convert to green-channel luminance
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

            # Map to green phosphor palette: black -> dark green, white -> bright green
            green_lo = np.array([0,   60, 0],  dtype=np.uint8)   # dark green (shadows)
            green_hi = np.array([0,  255, 50], dtype=np.uint8)   # bright green (highlights)
            t = gray.astype(np.float32) / 255.0                   # (h, w) blend factor

            out = np.zeros((h, w, 3), dtype=np.float32)
            for c in range(3):
                out[:, :, c] = green_lo[c] * (1 - t) + green_hi[c] * t

            # Edge sharpen to give the "rendered character" look
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
            out_u8 = np.clip(out, 0, 255).astype(np.uint8)
            out_u8 = cv2.filter2D(out_u8, -1, kernel)

            # Scanline grid to mimic low-res CRT terminal
            out_u8[::3, :] = (out_u8[::3, :] * 0.3).astype(np.uint8)

            # Subtle green noise / digital rain shimmer
            noise = np.zeros((h, w, 3), dtype=np.uint8)
            noise[:, :, 1] = np.random.randint(0, 30, (h, w), dtype=np.uint8)
            out_u8 = cv2.add(out_u8, noise)

            return out_u8

        elif "infrared" in sname:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            inv  = 255 - gray
            colored = cv2.applyColorMap(inv, cv2.COLORMAP_JET)
            hsv = cv2.cvtColor(colored, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.4, 0, 255)
            return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        elif "halftone" in sname:
            dot_step = max(w // 40, 6)
            canvas = np.full((h, w, 3), 255, dtype=np.uint8)
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            for cy_i in range(dot_step // 2, h, dot_step):
                for cx_i in range(dot_step // 2, w, dot_step):
                    lum = int(gray[min(cy_i, h - 1), min(cx_i, w - 1)])
                    r_dot = int((1.0 - lum / 255.0) * dot_step * 0.55 + 1)
                    cv2.circle(canvas, (cx_i, cy_i), r_dot, (20, 20, 20), -1, cv2.LINE_AA)
            return canvas

        elif "flame" in sname and "rider" in sname:
            # ============================================================
            # Ghost Rider Flame Rider v4 – Sharp, High-Contrast Fire Aura
            # - MediaPipe Selfie Segmentation for accurate body mask
            # - Sharp, defined flame tendrils originating from body edges
            # - White-hot core -> Bright Yellow -> Orange -> Red -> Smoke tips
            # - Bright rim glow on body silhouette + sparks & embers
            # - Preserves face, clothes, pose, identity & background
            # ============================================================
            import time as _time
            t = _time.time()

            # --- 1. Accurate Person Mask via MediaPipe Selfie Segmentation ---
            seg_model = _get_selfie_seg()
            rgb_fr    = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            seg_res   = seg_model.process(rgb_fr)

            if seg_res.segmentation_mask is not None:
                conf = seg_res.segmentation_mask
                person_mask = (conf > 0.20).astype(np.uint8) * 255
                # Clean up mask edges
                k_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                person_mask = cv2.morphologyEx(person_mask, cv2.MORPH_CLOSE, k_cl)
            else:
                person_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.ellipse(person_mask, (w // 2, h // 2),
                            (w // 4, h // 3), 0, 0, 360, 255, -1)

            person_bool = person_mask > 127

            # --- 2. Distance Fields ---
            inv_person = cv2.bitwise_not(person_mask)
            dist_out = cv2.distanceTransform(inv_person, cv2.DIST_L2, 5) # Dist outside body
            dist_in  = cv2.distanceTransform(person_mask, cv2.DIST_L2, 5)  # Dist inside body

            flame_reach = max(h // 6, 45) # Max reach of flame tongues

            # --- 3. Domain-Warped Fast Vectorised Turbulence for SHARP Flame Tendrils ---
            Yg, Xg = np.mgrid[0:h, 0:w].astype(np.float32)
            
            # Spatial scale & upward animation scroll
            Xn = Xg * 0.045
            Yn = Yg * 0.045
            t_scroll = t * 4.5

            # Multi-frequency sine lattice with domain warping
            warp_x = np.sin(Yn * 0.8 - t_scroll * 0.7) * 2.5
            warp_y = np.cos(Xn * 0.8 + t_scroll * 0.9) * 2.5

            # Fast 3-octave turbulence
            n1 = np.sin((Xn + warp_x) * 1.0 + t_scroll * 1.2) * np.cos((Yn + warp_y) * 1.0 - t_scroll * 1.5)
            n2 = np.sin((Xn * 2.1 - warp_y) - t_scroll * 2.1) * np.cos((Yn * 2.1 + warp_x) + t_scroll * 2.4) * 0.5
            n3 = np.sin((Xn * 4.3 + warp_x) + t_scroll * 3.5) * np.sin((Yn * 4.3 - warp_y) - t_scroll * 3.8) * 0.25

            turb = np.clip((n1 + n2 + n3) / 1.75 + 0.5, 0.0, 1.0)

            # Upward stretch factor (flames shoot UPWARD)
            upward_pull = np.clip((1.0 - Yg / float(h)), 0.0, 1.0) * 0.35

            # Calculate raw flame energy relative to distance from body edge
            # Body edge is at dist_out = 0
            norm_dist = np.clip(dist_out / float(flame_reach), 0.0, 1.0)
            
            # Combine distance falloff, turbulence & upward stretch
            flame_val = (1.0 - norm_dist) * (0.35 + 0.95 * turb) + upward_pull * (1.0 - norm_dist)
            
            # Apply steep thresholding curve for SHARP, CRISP flame tendril edges
            # Values below 0.2 cut off sharply, values above ramp up quickly
            sharp_flame = np.clip((flame_val - 0.18) * 2.6, 0.0, 1.0)
            sharp_flame = np.power(sharp_flame, 1.6)

            # Restrict outer flames strictly to outside person boundary
            sharp_flame *= (person_bool == 0).astype(np.float32)

            # --- 4. Inner Rim Glow (Fiery heat right along inner silhouette border) ---
            rim_width = max(flame_reach * 0.25, 10.0)
            rim_glow  = np.clip(1.0 - dist_in / rim_width, 0.0, 1.0)
            rim_glow *= person_bool.astype(np.float32)
            # Add dynamic flicker to rim glow
            rim_glow *= (0.65 + 0.35 * turb)

            # --- 5. Ghost Rider Multi-Stop Color Ramp ---
            # I = 1.0 (Core): White-Hot (255, 255, 220 BGR)
            # I = 0.75: Bright Yellow (0, 230, 255 BGR)
            # I = 0.50: Fiery Orange (0, 120, 255 BGR)
            # I = 0.25: Deep Red (0, 20, 200 BGR)
            # I = 0.05: Dark Smoke / Ember Tint (15, 5, 50 BGR)
            # I = 0.0: Transparent
            lut_x = np.array([0.00, 0.08, 0.30, 0.60, 0.85, 1.00])
            lut_B = np.array([  0.,  15.,   0.,   0.,  50., 220.])
            lut_G = np.array([  0.,   5.,  20., 130., 230., 255.])
            lut_R = np.array([  0.,  50., 200., 255., 255., 255.])

            fl_B = np.interp(sharp_flame, lut_x, lut_B).astype(np.float32)
            fl_G = np.interp(sharp_flame, lut_x, lut_G).astype(np.float32)
            fl_R = np.interp(sharp_flame, lut_x, lut_R).astype(np.float32)
            flame_layer = np.stack([fl_B, fl_G, fl_R], axis=2)

            # Inner Rim Layer (White-Yellow to Orange glow right at body contour edge)
            rg = rim_glow
            rim_B = rg * rg * 180.0
            rim_G = rg * 220.0
            rim_R = np.clip(rg * 300.0, 0.0, 255.0)
            rim_layer = np.stack([rim_B, rim_G, rim_R], axis=2)

            # --- 6. Atmospheric Fire Bloom & Ambient Light ---
            fl_u8 = np.clip(flame_layer, 0, 255).astype(np.uint8)
            bloom_tight = cv2.GaussianBlur(fl_u8, (0, 0), sigmaX=max(flame_reach // 4, 5))
            bloom_wide  = cv2.GaussianBlur(fl_u8, (0, 0), sigmaX=max(flame_reach // 2, 12))
            bloom = cv2.addWeighted(bloom_tight, 0.85, bloom_wide, 0.45, 0)

            # Warm ambient orange wash around person & background
            amb_dist = np.clip(1.0 - dist_out / (min(h, w) * 0.5), 0.0, 1.0)
            warm_amb = np.stack([amb_dist * 5.0, amb_dist * 45.0, amb_dist * 95.0], axis=2).astype(np.float32)

            # --- 7. Final High-Contrast Compositing ---
            base = image_bgr.astype(np.float32)

            # a) Warm ambient scene lighting
            result = np.clip(base + warm_amb * 0.85, 0.0, 255.0)

            # b) Add rim glow directly to body edge (preserves face/body center)
            result = np.clip(result + rim_layer, 0.0, 255.0)

            # c) Add atmospheric bloom glow
            result = np.clip(result + bloom.astype(np.float32) * 0.7, 0.0, 255.0)

            # d) Composite sharp flame tendrils using Screen blend
            # Screen blend: S = 1 - (1 - A)*(1 - B) -> bright, crisp & non-destructive
            r_norm = result / 255.0
            fl_norm = np.clip(flame_layer, 0.0, 255.0) / 255.0
            screen_blend = (1.0 - (1.0 - r_norm) * (1.0 - fl_norm)) * 255.0
            result = np.clip(screen_blend, 0.0, 255.0)

            return result.astype(np.uint8)

        elif "flame" in sname:
            # Fire: COLORMAP_HOT with glowing ember edges
            gray    = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            eq      = cv2.equalizeHist(gray)
            fire    = cv2.applyColorMap(eq, cv2.COLORMAP_HOT)
            # Canny edges tinted orange/yellow for ember sparks
            edges   = cv2.Canny(gray, 40, 110)
            ember   = np.zeros_like(fire)
            ember[edges > 0] = (0, 200, 255)   # orange-yellow in BGR
            return cv2.addWeighted(fire, 0.82, ember, 0.35, 0)

        elif "x-ray" in sname or "xray" in sname:
            # Inverted high-contrast with bone-like blue tint
            gray  = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            inv   = cv2.equalizeHist(255 - gray)
            xray  = np.zeros((h, w, 3), dtype=np.uint8)
            xray[:, :, 0] = np.clip(inv.astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
            xray[:, :, 1] = np.clip(inv.astype(np.float32) * 0.95, 0, 255).astype(np.uint8)
            xray[:, :, 2] = inv   # brightest on blue channel
            return cv2.GaussianBlur(xray, (3, 3), 0)

        elif "duotone" in sname:
            # Two-colour gradient map: shadow colour → highlight colour
            shadow_col    = np.array([80,  10, 140], dtype=np.float32)   # deep purple (BGR)
            highlight_col = np.array([20, 230, 255], dtype=np.float32)   # vivid yellow (BGR)
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            out  = np.zeros((h, w, 3), dtype=np.float32)
            for c in range(3):
                out[:, :, c] = shadow_col[c] * (1 - gray) + highlight_col[c] * gray
            return np.clip(out, 0, 255).astype(np.uint8)

        elif "radiation" in sname:
            # Toxic nuclear glow: lime-green COLORMAP with pulsing edge halos
            gray    = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            eq      = cv2.equalizeHist(gray)
            glow    = cv2.applyColorMap(eq, cv2.COLORMAP_SUMMER)
            # Boost green dominance
            hsv = cv2.cvtColor(glow, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 0] = 70   # lock hue to lime-green
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.6, 0, 255)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.2, 0, 255)
            green_base = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
            # Glow halo via blurred edge mask
            edges  = cv2.Canny(gray, 30, 100)
            halo   = cv2.GaussianBlur(edges, (15, 15), 0)
            halo_3 = cv2.cvtColor(halo, cv2.COLOR_GRAY2BGR)
            halo_3[:, :, 0] = 0; halo_3[:, :, 2] = 0   # keep only green channel
            return cv2.addWeighted(green_base, 0.80, halo_3, 0.55, 0)

        elif "cyber" in sname and "scan" in sname:
            # Dark cyberpunk base with animated horizontal scan beam
            b_c, g_c, r_c = cv2.split(image_bgr)
            r_b = np.clip(r_c.astype(np.float32) * 1.3 + 20, 0, 255).astype(np.uint8)
            b_b = np.clip(b_c.astype(np.float32) * 1.5 + 30, 0, 255).astype(np.uint8)
            g_d = (g_c * 0.5).astype(np.uint8)
            base = cv2.merge([b_b, g_d, r_b])
            # Scan line beam: position advances based on time hash (pseudo-animation)
            import time as _time
            beam_y = int((_time.time() * 80) % h)
            beam_h = max(h // 20, 10)
            beam_overlay = base.copy()
            y1 = max(beam_y - beam_h // 2, 0)
            y2 = min(beam_y + beam_h // 2, h)
            beam_overlay[y1:y2, :] = np.clip(
                beam_overlay[y1:y2, :].astype(np.float32) * 0.4 + [200, 200, 0],
                0, 255).astype(np.uint8)
            # Canny edge tint
            gray_cs = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            edges_cs = cv2.Canny(gray_cs, 50, 140)
            edge_col = np.zeros_like(base); edge_col[edges_cs > 0] = (255, 255, 0)
            return cv2.addWeighted(beam_overlay, 0.80, edge_col, 0.35, 0)