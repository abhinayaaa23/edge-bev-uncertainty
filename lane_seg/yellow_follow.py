#!/usr/bin/env python3
"""yellow_follow.py - follow the YELLOW centre line only. No neural network, no white boundaries, no gyro.

Pipeline (cheap, one small image per decision):
  1. live compressed image -> shrink to 320x240 -> HSV threshold for yellow (+ small close/open)
  2. B3RB-style row-to-ground map (no warp): for image row v, with camera height h and tilt p:
        q=(v-cy)/fy, down=sin p+q cos p, forward=cos p-q sin p, D=h*forward/down, px_per_m=fx*down/h
        lateral(m, + right) = (u-cx)/px_per_m
  3. walk up the image from the nearest row, keeping the yellow run closest to the previous row (dashes: gaps up to --gap m are bridged)
  4. quadratic (or linear) fit lateral(D), smoothed over time (EMA)
  5. pure pursuit: aim at distance --look, w = -v * 2 sin(alpha) / look   (+ w = left on ROS)
  6. publish /cmd_vel (only with --drive).  Ctrl-C publishes zero.

Dry run (no --drive) publishes nothing.  The camera sits ~6.5 cm left of the body centre, so the yellow line should appear
--target-offset (0.065) m to the RIGHT of the camera when the body is centred on it.
"""
import argparse, math, time, os, signal
from collections import deque
import numpy as np, cv2

K = dict(fx=607.57, fy=607.52, cx=323.53, cy=249.92, W=640, H=480)        # RealSense D435I colour, 640x480


class Yellow:
    def __init__(s, a):
        s.h, s.p = a.height, math.radians(a.tilt)
        sc = a.scale; s.sc = sc
        s.fx, s.fy, s.cx, s.cy = K["fx"] * sc, K["fy"] * sc, K["cx"] * sc, K["cy"] * sc
        s.W, s.Hh = int(K["W"] * sc), int(K["H"] * sc)
        s.s_far, s.v_far = a.s_far, a.v_far
        s.crop_row = int(max(0, min(s.Hh, (s.cy - s.fy * math.tan(math.radians(a.tilt)) - 4) if a.crop_top < 0 else a.crop_top * s.Hh)))
        s.lo = np.array([a.h_lo, a.s_min, a.v_min], np.uint8); s.hi = np.array([a.h_hi, 255, 255], np.uint8)
        s.dmin, s.dmax, s.gap, s.target, s.look = a.dmin, a.dmax, a.gap, a.target_offset, a.look
        s.min_px = max(2, int(a.min_px * sc)); s.min_area = int(a.min_area * sc * sc); s.min_area_far = max(6, int(a.min_area_far * sc * sc))
        s.coef, s.last_u, s.seen_t = None, None, 0.0
        v = np.arange(s.Hh, dtype=np.float32)
        q = (v - s.cy) / s.fy
        s.down = math.sin(s.p) + q * math.cos(s.p); fwd = math.cos(s.p) - q * math.sin(s.p)
        with np.errstate(divide="ignore", invalid="ignore"):
            s.D = np.where(s.down > 1e-3, s.h * fwd / s.down, np.inf)
            s.ppm = s.fx * s.down / s.h
        s.k_open = np.ones((3, 3), np.uint8); s.k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9))

    def mask(s, bgr):
        if s.sc != 1.0: bgr = cv2.resize(bgr, (s.W, s.Hh), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, s.lo, s.hi)
        m[:s.crop_row] = 0                                                         # everything above the horizon (walls, windows, cardboard) is never the road
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, s.k_open)
        big = m
        if 0 < s.s_far < s.lo[1]:                                                    # dim far dashes: a more sensitive threshold, FLOOR rows only (never the cardboard/windows above the horizon) and only used to carry on a track that already started
            fl = np.zeros_like(m); fl[int(s.cy + 0.03 * s.Hh):] = 255
            mf = cv2.inRange(hsv, np.array([s.lo[0], s.s_far, s.v_far], np.uint8), s.hi)
            mf = cv2.morphologyEx(cv2.bitwise_and(mf, fl), cv2.MORPH_OPEN, s.k_open)
            m = cv2.bitwise_or(m, mf)
        if s.min_area > 0:                                                         # two masks: BIG blobs only (to start the track on a real, near dash) and small blobs too (to carry on to the thin far dashes in a bend)
            nl, lab, stt, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            keep = np.zeros(nl, np.uint8); keep[1:] = (stt[1:, cv2.CC_STAT_AREA] >= s.min_area)
            big = (keep[lab] * 255).astype(np.uint8)
            keep2 = np.zeros(nl, np.uint8); keep2[1:] = (stt[1:, cv2.CC_STAT_AREA] >= s.min_area_far)
            m = (keep2[lab] * 255).astype(np.uint8)
        k = s.k_close
        return bgr, cv2.morphologyEx(m, cv2.MORPH_CLOSE, k), cv2.morphologyEx(big, cv2.MORPH_CLOSE, k)

    def runs(s, row):
        xs = np.flatnonzero(row)
        if xs.size < s.min_px: return []
        cut = np.flatnonzero(np.diff(xs) > 3) + 1
        return [g for g in np.split(xs, cut) if g.size >= s.min_px]

    def walk(s, m, mb):
        """returns list of (D, lateral_right_m, v, u) from the nearest valid row upward"""
        rows = [v for v in range(s.Hh - 1, -1, -2) if s.dmin <= s.D[v] <= s.dmax]
        pts, u_prev, d_prev, started = [], None, None, False
        for v in rows:
            rs = s.runs(m[v] if started else mb[v])
            if u_prev is None:                                                   # start: yellow run closest to where we expect it
                u_exp = s.last_u if s.last_u is not None else s.cx + s.target * s.ppm[v]
            else: u_exp = u_prev
            if rs:
                g = min(rs, key=lambda g: abs(g.mean() - u_exp))
                u = float(g.mean())
                if abs(u - u_exp) > (0.12 * s.ppm[v] if started else 0.30 * s.ppm[v]) + 6:       # a different thing, not the continuation of the line
                    if started and d_prev is not None and s.D[v] - d_prev > s.gap: break
                    continue
                pts.append((float(s.D[v]), (u - s.cx) / float(s.ppm[v]), v, u)); u_prev, d_prev, started = u, float(s.D[v]), True
            elif started and d_prev is not None and s.D[v] - d_prev > s.gap: break          # long gap: the line has ended (dashes have shorter gaps)
        return pts

    def curve_px(s, lo=None, hi=None, n=40):
        """pixels of the fitted yellow curve (one smooth line through all the dashes), for the overlay"""
        if s.coef is None: return []
        out = []
        for D in np.linspace(lo or s.dmin, hi or s.dmax, n):
            q = (s.h * math.cos(s.p) - D * math.sin(s.p)) / (D * math.cos(s.p) + s.h * math.sin(s.p))
            v = s.cy + s.fy * q; down = math.sin(s.p) + q * math.cos(s.p)
            y = s.coef[0] * D * D + s.coef[1] * D + s.coef[2]
            u = s.cx + y * s.fx * down / s.h
            if 0 <= v < s.Hh and 0 <= u < s.W: out.append((int(u), int(v)))
        return out

    def step(s, bgr, now):
        img, m, mb = s.mask(bgr)
        pts = s.walk(m, mb)
        info = dict(n=len(pts), ok=False, img=img, mask=m, pts=pts)
        if len(pts) < 3: return info
        d = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
        span = float(d.max() - d.min())
        w = 1.0 + (d.max() - d.min() - (d - d.min())) / max(span, 0.05)           # near rows count more
        if span < 0.12 and span >= 0.05 and len(pts) >= 6:                       # one dash (5-12 cm long): take its own direction, limited to +-0.6 (about 31 deg)
            c1 = np.polyfit(d, y, 1, w=w); b1 = float(np.clip(0.5 * c1[0], -0.3, 0.3))       # halved: the direction of one short dash is noisy
            c = np.array([0.0, b1, float(np.average(y - b1 * d, weights=w))]); deg = 1
        elif span < 0.12:                                                         # a sliver of a dash: take its position, keep the slope we already had
            b0 = 0.0 if s.coef is None else 0.5 * float(s.coef[1])                  # old slope fades out instead of being extrapolated for ever
            c = np.array([0.0, b0, float(np.average(y - b0 * d, weights=w))]); deg = 0
        else:
            deg = 2 if (len(pts) >= 9 and span >= 0.25) else 1
            c = np.polyfit(d, y, deg, w=w)
            c = np.concatenate([np.zeros(3 - c.size), c])                         # always [a,b,c]
        s.coef = c if (s.coef is None or deg == 0) else 0.5 * c + 0.5 * s.coef
        s.last_u, s.seen_t = pts[0][3], now
        a, b, c0 = s.coef
        ext = 0.04 if span < 0.12 else 0.10                                        # never extrapolate the line far beyond the dashes we really see (a single dash's slope is noisy)
        look = float(np.clip(s.look, d.min() + 0.05, d.max() + ext))
        y_a = float(np.clip(a * look * look + b * look + c0, -0.6, 0.6))
        y_near = float(a * s.dmin ** 2 + b * s.dmin + c0)
        head = math.degrees(math.atan(2 * a * look + b))                           # slope of the line at the look-ahead point; + = the line leads to the right of the nose
        info.update(curve=s.curve_px(d.min(), min(d.max() + 0.15, s.dmax)), coef=s.coef.copy(), dmin_seen=float(d.min()), ok=True, y_a=y_a, look=look, head=head, y_near=y_near, deg=deg, span=float(d.max() - d.min()))
        return info



class Learner:
    """Learns while driving (no fixed buffers):
       A) how much and how LATE the base turns: sent turn rate u(t) vs gyro y(t); fit y = g * lowpass_tau(u(t - d)). Picks the gyro axis itself.
          -> w-scale = 1/g, early-turn time T = d + tau, look-ahead = blind-zone edge + v*T  (so it follows speed)
       B) where the BODY really passes the line: line points seen 0.4 m ahead are kept in an odometry frame (gyro yaw + speed);
          when the body reaches them the real cross-track error is known (the camera cannot see that part). In bends the target shift
          is nudged until that error is zero."""
    def __init__(s, a):
        s.a = a; s.imu = deque(); s.cmd = deque(); s.t0 = None; s.bias = None; s.bias_buf = []; s.off = False
        s.axis, s.sign = (1, -1.0) if "camera" in a.imu_topic else (2, 1.0)           # prior; replaced as soon as turning data says otherwise
        s.g = s.d = s.tau = None; s.r2 = 0.0; s.last_id = 0.0
        s.x = s.y = s.th = 0.0; s.v = 0.0; s.t_prev = None; s.pts = []; s.perr = 0.0; s.sh = 0.0; s.n_imu = 0

    def on_imu(s, t, g):
        s.n_imu += 1
        if s.bias is None: s.bias_buf.append(g)
        s.imu.append((t, g[0], g[1], g[2]))
        while s.imu and t - s.imu[0][0] > s.a.id_window: s.imu.popleft()
        if s.bias is not None:                                                       # dead-reckon in the odometry frame
            if s.t_prev is not None:
                dt = min(t - s.t_prev, 0.05); r = s.rate(g)
                s.th += r * dt; s.x += s.v * math.cos(s.th) * dt; s.y += s.v * math.sin(s.th) * dt
            s.t_prev = t

    def rate(s, g): return s.sign * (g[s.axis] - s.bias[s.axis])                       # + = turning left

    def ready(s, now):
        if s.off: return True
        if s.t0 is None: s.t0 = now
        if s.bias is not None: return True
        if now - s.t0 < s.a.bias_time: return False
        if s.n_imu < 10: s.off = True; return True                                   # no IMU data: fall back to the fixed settings
        s.bias = np.mean(np.array(s.bias_buf), axis=0); return True

    def scale(s):
        if s.g is None or s.off: return s.a.w_scale
        return float(np.clip(1.0 / s.g, 1.0, s.a.scale_max))

    def T(s): return None if (s.d is None or s.off) else s.d + s.tau

    def identify(s, now):
        a = s.a
        if s.off or s.bias is None or now - s.last_id < 1.0 or len(s.cmd) < 10 or len(s.imu) < 20: return
        s.last_id = now; dt = 0.04
        tg = np.arange(now - a.id_window, now, dt)
        tc = np.array([c[0] for c in s.cmd]); uc = np.array([c[1] for c in s.cmd])
        u = np.interp(tg, tc, uc)
        if u.std() < a.id_min or len(tg) < 40: return                               # not enough turning to learn from
        im = np.array(s.imu); best = None
        for ax in range(3):
            y = np.interp(tg, im[:, 0], im[:, 1 + ax] - s.bias[ax]); n2 = float(y @ y)
            if n2 < 1e-6: continue
            for k in range(0, 14):
                for m in range(0, 9):
                    uu = np.concatenate([np.full(k, u[0]), u[:len(u) - k]]) if k else u
                    if m: h = np.exp(-np.arange(0, 5 * m + 1) * dt / (0.1 * m)); h /= h.sum(); pr = np.convolve(uu, h)[:len(u)]
                    else: pr = uu
                    pp = float(pr @ pr)
                    if pp < 1e-9: continue
                    g = float(pr @ y) / pp; sse = n2 - g * g * pp
                    if best is None or 1.0 - sse / n2 > best[5]: best = (sse, ax, g, k * dt, 0.1 * m, 1.0 - sse / n2)
        if best is None or best[5] < a.id_r2 or abs(best[2]) < 0.1: return
        _, ax, g, d, tau, r2 = best
        s.axis = ax; s.sign = 1.0 if g > 0 else -1.0
        g = abs(g); r2 = float(r2)
        s.g = g if s.g is None else 0.7 * s.g + 0.3 * g
        s.d = d if s.d is None else 0.7 * s.d + 0.3 * d
        s.tau = tau if s.tau is None else 0.7 * s.tau + 0.3 * tau; s.r2 = r2

    def aim(s, Lb):
        """left coordinate (body frame) of the REMEMBERED line at Lb metres ahead of the body, or None if not remembered"""
        if s.off or s.bias is None or not s.pts: return None
        P = np.array(s.pts); dx, dy = P[:, 0] - s.x, P[:, 1] - s.y; c, sn = math.cos(s.th), math.sin(s.th)
        fw = dx * c + dy * sn; lf = -dx * sn + dy * c
        sel = (np.abs(fw - Lb) < 0.03) & (np.abs(lf) < 0.4)
        return float(lf[sel].mean()) if sel.sum() >= 2 else None

    def feed(s, info, now, bend):
        """store the line seen now, and measure where the body is relative to the line it already passed"""
        if s.off or s.bias is None: return
        a = s.a; c, sn = math.cos(s.th), math.sin(s.th)
        if info["ok"]:
            qa, qb, qc = info["coef"]
            for D in np.arange(info["dmin_seen"], info["dmin_seen"] + 0.13, 0.04):
                lat = qa * D * D + qb * D + qc; fw = D + a.cam_fwd; lf = a.target_offset - lat    # body frame: forward, left (camera is target_offset left of the body)
                s.pts.append((s.x + fw * c - lf * sn, s.y + fw * sn + lf * c, now))
        if not s.pts: return
        P = np.array(s.pts); dx, dy = P[:, 0] - s.x, P[:, 1] - s.y
        fw = dx * c + dy * sn; lf = -dx * sn + dy * c
        keep = (fw > -0.35) & (now - P[:, 2] < 15.0); s.pts = [tuple(r) for r in P[keep]]; fw, lf = fw[keep], lf[keep]
        win = (np.abs(fw) < 0.04) & (np.abs(lf) < 0.35)
        if win.sum() >= 3:
            e = float(lf[win].mean()); s.perr = 0.8 * s.perr + 0.2 * e                 # + = the line is on the LEFT of the body = body is right of the line
            if bend > 0.3:
                s.sh = float(np.clip(s.sh + a.adapt_rate * e * (1.0 / a.rate) * bend, 0.0, a.shift_max))


def command(info, a, F, now):
    """pure pursuit on the yellow line. returns v, w (ROS: + w = left), text"""
    if info["ok"] and a.controller == "stanley":
        qa0, qb0, qc0 = info["coef"]; D0 = max(info["dmin_seen"], 0.30)            # evaluate at the nearest part of the line we really SEE (the curve is never extrapolated back to the wheels)
        if abs(math.atan(2 * qa0 * D0 + qb0)) > math.radians(40) or abs(qa0 * D0 * D0 + qb0 * D0 + qc0) > 0.30:
            info["ok"] = False                                                      # nonsense fit (line far off / steeper than 40 deg): do not steer on it, treat as a dropout
    if info["ok"] and a.controller == "stanley":
        F["last_ok"] = now
        qa, qb, qc = info["coef"]                                                   # lateral(D) = qa D^2 + qb D + qc  (m, + = right of the camera), D = ground distance ahead
        cte = float(np.clip(qa * D0 * D0 + qb * D0 + qc, -0.4, 0.4)) - a.target_offset   # cross-track error at D0 (+ = line is right of where it should be)
        psi = math.atan(2 * qa * D0 + qb) - math.radians(a.yaw_bias)                                                         # heading error: + = the line leads to the right of the nose
        kap = float(np.clip(2.0 * qa / (1.0 + qb * qb) ** 1.5, -3.0, 3.0))         # curvature of the line (+ = curving right), 1/m
        v = a.speed * (1.0 - 0.4 * min(abs(kap) * 0.5, 1.0))                        # a little slower in a tight bend
        st = (a.k_ff * math.atan(a.wheelbase * kap) + a.k_head * psi + math.atan(a.k_cte * cte / (v + a.k_soft)))     # Stanley: feed-forward + heading + cross-track
        st = float(np.clip(st, -math.radians(a.max_alpha), math.radians(a.max_alpha)))
        w = -v * math.tan(st) / a.wheelbase
        F["w_last"] = w
        if a.max_cte > 0 and abs(cte) > a.max_cte:                                  # far from where we should be for too long: stop rather than ride into a boundary
            F.setdefault("far_since", now)
            if now - F["far_since"] > a.far_time:
                return 0.0, 0.0, f"STOP off the line: cte {cte*100:+.0f}cm for {now - F['far_since']:.1f}s psi {math.degrees(psi):+.0f}"
        else:
            F.pop("far_since", None)
        return v, float(np.clip(w, -a.max_w, a.max_w)), f"STANLEY cte {cte*100:+.0f}cm psi {math.degrees(psi):+.1f} kappa {kap:+.2f} st {math.degrees(st):+.1f} span {info['span']*100:.0f}cm fit{info['deg']}"
    if info["ok"]:
        F["last_ok"] = now
        Tl = F.get("T")
        if a.adapt and Tl is not None:                                               # look-ahead = edge of the blind zone + what the rover travels before a turn command bites (measured, so it follows speed)
            L0 = info["dmin_seen"] + 0.05; Lm = info["dmin_seen"] + max(info["span"], 0.05) + 0.08
            Lq = float(np.clip(L0 + a.speed * Tl, L0, Lm)); qa_, qb_, qc_ = info["coef"]
            info["look"] = Lq; info["y_a"] = float(np.clip(qa_ * Lq * Lq + qb_ * Lq + qc_, -0.6, 0.6)); info["head"] = math.degrees(math.atan(2 * qa_ * Lq + qb_))
        hs = float(np.clip((info["head"] - a.bend_on) / 30.0, 0.0, 1.0))             # how far the line ahead leads to the right (works for a short straight fit too, unlike curvature)
        F["bend"] = 0.6 * F.get("bend", 0.0) + 0.4 * hs                              # smoothed so the shift never switches on and off between frames
        F["bendv"] = F["bend"]
        shift = (a.bend_shift + (F.get("sh", 0.0) if a.adapt else 0.0)) * F["bend"]  # in a right bend keep the body further to the LEFT (outer side) so the inner corner stays off the white line
        e = info["y_a"] - (a.target_offset + shift)                                # + = the aim point is right of where it should be
        e0 = info["y_a"] - a.target_offset
        if abs(e0) > 0.03: F["side"] = 1.0 if e0 > 0 else -1.0                      # remember which side the line was on (+ = right of the camera) for the search below
        elif abs(info["head"]) > 10.0: F["side"] = 1.0 if info["head"] > 0 else -1.0
        alpha = math.atan2(e, info["look"])
        alpha = float(np.clip(alpha, -math.radians(a.max_alpha), math.radians(a.max_alpha)))
        v = a.speed * (1.0 - 0.5 * min(abs(alpha) / math.radians(a.max_alpha), 1.0))     # slower in sharp corrections
        w = -a.gain * v * 2.0 * math.sin(alpha) / info["look"]
        hd = math.radians(float(np.clip(info["head"], 0.0, 60.0)))                  # the line ahead already leads to the right of the nose: start turning with it, do not wait for the aim point to move over
        if hd > math.radians(a.bend_head): w -= a.k_bend * v * (hd - math.radians(a.bend_head)) / info["look"]
        bl = F.get("body_lf"); Tb = F.get("T")
        if a.body_aim and a.adapt and bl is not None and Tb is not None:             # in a bend steer on the REMEMBERED line a short way ahead of the BODY (not the camera view), so the turn starts when the body is at the bend
            Lb = a.wheelbase + a.speed * Tb; lft = bl + shift; dist = math.hypot(Lb, lft)
            wb = a.gain * v * 2.0 * (lft / dist) / dist; w = (1.0 - F["bend"]) * w + F["bend"] * wb
            F["bodytxt"] = f" body {bl*100:+.0f}cm@{Lb:.2f}"
        else: F["bodytxt"] = ""
        F["w_last"] = w
        return v, float(np.clip(w, -a.max_w, a.max_w)), f"aim {info['y_a']*100:+.0f}cm look {info['look']:.2f} alpha {math.degrees(alpha):+.1f} head {info['head']:+.1f} span {info['span']*100:.0f}cm near {info['y_near']*100:+.0f}cm n{info['n']} fit{info['deg']}" + F.get("bodytxt", "")
    lost = now - F["last_ok"]
    if lost <= a.hold:                                                              # dash gap / line left the view: creep on and keep turning the way we were, at least --hold-w
        wl = F["w_last"]; wh = math.copysign(max(abs(wl), a.hold_w), wl) if (abs(wl) > 0.06 and lost > 0.4) else wl   # short dropouts keep the last turn rate only; hold-w kicks in for real losses (bend)
        return a.speed * 0.6, float(np.clip(wh, -a.max_w, a.max_w)), f"HOLD {lost:.1f}s (no yellow, n{info['n']})"
    if lost <= a.hold + a.search:                                                   # the line is gone: turn on the spot toward the side it was last seen on until it comes back
        sd = F.get("side", 0.0) or (1.0 if F["w_last"] < 0 else -1.0)
        return 0.0, -sd * a.search_w, f"SEARCH {lost - a.hold:.1f}s turning {'right' if sd > 0 else 'left'} (no yellow)"
    return 0.0, 0.0, f"STOP no yellow for {lost:.1f}s"


def ros_main(a):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage
    from geometry_msgs.msg import Twist
    rclpy.init()
    n = Node("yellow_follow"); Y = Yellow(a)
    st = dict(img=None, t=0.0, rx=0); F = dict(last_ok=time.time(), w_last=0.0)
    LR = Learner(a) if a.adapt else None
    if LR is not None:
        from sensor_msgs.msg import Imu
        def imu_cb(m): LR.on_imu(time.time(), (m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z))
        n.create_subscription(Imu, a.imu_topic, imu_cb, qos_profile_sensor_data)
    pub = n.create_publisher(Twist, a.cmd_topic, 10)
    if a.save_dir: os.makedirs(os.path.expanduser(a.save_dir), exist_ok=True)

    def cb(m):
        arr = np.frombuffer(bytes(m.data), np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is not None: st["img"], st["t"] = im, time.time(); st["rx"] += 1
    n.create_subscription(CompressedImage, a.image_topic, cb, qos_profile_sensor_data)

    def send(v, w):
        if not a.drive: return
        t = Twist(); t.linear.x = float(v); t.angular.z = float(w); pub.publish(t)

    def tick():
        now = time.time()
        if st["img"] is None or now - st["t"] > a.max_age:
            send(0.0, 0.0); n.get_logger().warn("no fresh image -> STOP"); return
        im, st["img"] = st["img"], None                                              # always the newest frame, never a queue
        if LR is not None and not LR.ready(now):
            send(0.0, 0.0); n.get_logger().info("measuring gyro bias, standing still ..."); return
        t0 = time.time(); info = Y.step(im, now)
        if LR is not None:
            F["T"] = LR.T(); F["sh"] = LR.sh; LR.feed(info, now, F.get("bendv", 0.0))
            Tq = LR.T(); F["body_lf"] = LR.aim(a.wheelbase + a.speed * Tq) if (a.body_aim and Tq is not None) else None
        v, w, txt = command(info, a, F, now)
        ws = LR.scale() if LR is not None else a.w_scale
        if LR is not None:
            LR.v = v; LR.cmd.append((now, w * ws))
            while LR.cmd and now - LR.cmd[0][0] > a.id_window: LR.cmd.popleft()
            LR.identify(now)
            txt += (f" | LEARN {'OFF no imu' if LR.off else ('g %.2f d %.2f tau %.2f r2 %.2f ax%d' % (LR.g, LR.d, LR.tau, LR.r2, LR.axis) if LR.g is not None else 'waiting for turns')} sh {LR.sh*100:+.1f}cm pass {LR.perr*100:+.1f}cm scale {ws:.2f}")
        ms = (time.time() - t0) * 1000
        send(v, w * ws)
        n.get_logger().info(f"rx {st['rx']} | {txt} | v {v:.2f} w {w:+.2f} (sent {w*ws:+.2f}) | {ms:.0f} ms" + ("" if a.drive else " | DRY"))
        lost_now = (not info["ok"]) and not F.get("was_lost")
        F["was_lost"] = not info["ok"]
        if a.save_dir and (st["rx"] % a.save_every == 0 or lost_now):
            vis = info["img"].copy(); vis[info["mask"] > 0] = (0, 255, 255)
            for (_, _, vv, uu) in info["pts"]: cv2.circle(vis, (int(uu), int(vv)), 2, (0, 0, 255), -1)
            if len(info.get("curve", [])) > 1: cv2.polylines(vis, [np.array(info["curve"], np.int32)], False, (255, 0, 0), 2)
            cv2.imwrite(os.path.join(os.path.expanduser(a.save_dir), f"y_{st['rx']:06d}{'_LOST' if lost_now else ''}.jpg"), vis)
    n.create_timer(1.0 / a.rate, tick)
    n.get_logger().info(f"{'DRIVE' if a.drive else 'DRY RUN (publishing nothing)'} | {a.image_topic} -> {a.cmd_topic} | speed {a.speed} m/s | height {a.height} tilt {a.tilt} | yellow HSV H {a.h_lo}-{a.h_hi} S>={a.s_min} V>={a.v_min}")
    def _term(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    try: rclpy.spin(n)
    except KeyboardInterrupt: pass
    finally:
        if a.drive:
            for _ in range(30): send(0.0, 0.0); time.sleep(0.04)                    # keep sending zero for ~1.2 s so it really reaches the base before we shut down
        n.destroy_node()
        try: rclpy.shutdown()
        except Exception: pass


def offline(a):
    Y = Yellow(a); F = dict(last_ok=0.0, w_last=0.0)
    for i, f in enumerate(sorted(os.listdir(a.offline))):
        if not f.lower().endswith((".jpg", ".png")): continue
        im = cv2.imread(os.path.join(a.offline, f)); info = Y.step(im, float(i)); v, w, txt = command(info, a, F, float(i))
        print(f"{f}: {txt} | v {v:.2f} w {w:+.2f}")
        if a.save_dir:
            vis = info["img"].copy(); vis[info["mask"] > 0] = (0, 255, 255)
            for (_, _, vv, uu) in info["pts"]: cv2.circle(vis, (int(uu), int(vv)), 2, (0, 0, 255), -1)
            if len(info.get("curve", [])) > 1: cv2.polylines(vis, [np.array(info["curve"], np.int32)], False, (255, 0, 0), 2)
            os.makedirs(os.path.expanduser(a.save_dir), exist_ok=True); cv2.imwrite(os.path.join(os.path.expanduser(a.save_dir), "y_" + f), vis)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drive", action="store_true", help="really publish /cmd_vel (default: dry run)")
    ap.add_argument("--offline", help="folder of images instead of ROS")
    ap.add_argument("--image-topic", default="/camera/camera/color/image_raw/compressed"); ap.add_argument("--cmd-topic", default="/cmd_vel")
    ap.add_argument("--rate", type=float, default=15.0, help="decisions per second (newest frame only)")
    ap.add_argument("--max-age", type=float, default=0.5, help="stop if the newest frame is older than this (s)")
    ap.add_argument("--height", type=float, default=0.1565); ap.add_argument("--tilt", type=float, default=21.5)
    ap.add_argument("--scale", type=float, default=0.5, help="image shrink factor (0.5 = 320x240, much faster)")
    ap.add_argument("--h-lo", type=int, default=12); ap.add_argument("--h-hi", type=int, default=42)
    ap.add_argument("--s-min", type=int, default=70); ap.add_argument("--v-min", type=int, default=70)
    ap.add_argument("--min-area", type=int, default=120, help="smallest yellow blob (pixels at full size); smaller specks are ignored")
    ap.add_argument("--min-area-far", type=int, default=20, help="smallest yellow blob (pixels at full size) accepted once a track has started on a big dash; lets the thin far dashes of a bend in")
    ap.add_argument("--min-px", type=int, default=4, help="smallest yellow run in a row (pixels at full size)")
    ap.add_argument("--dmin", type=float, default=0.18); ap.add_argument("--dmax", type=float, default=0.85)
    ap.add_argument("--gap", type=float, default=0.30, help="longest ground gap (m) between dashes that is bridged")
    ap.add_argument("--look", type=float, default=0.45, help="pure-pursuit look-ahead (m)")
    ap.add_argument("--target-offset", type=float, default=0.065, help="where the yellow line should sit to the right of the camera (m)")
    ap.add_argument("--controller", choices=["pursuit", "stanley"], default="pursuit", help="pure pursuit on one aim point, or Stanley (feed-forward curvature + heading error + cross-track) on the fitted line")
    ap.add_argument("--wheelbase", type=float, default=0.20); ap.add_argument("--k-cte", type=float, default=0.25); ap.add_argument("--k-head", type=float, default=1.0)
    ap.add_argument("--s-far", type=int, default=0, help="min saturation for dim far dashes on the floor (0 or >= --s-min = off)"); ap.add_argument("--v-far", type=int, default=50)
    ap.add_argument("--crop-top", type=float, default=-1.0, help="ignore image rows above this fraction of the height (-1 = auto: above the horizon, 0 = off)")
    ap.add_argument("--max-cte", type=float, default=0.15, help="m: stop if the cross-track error stays beyond this (0 = off)"); ap.add_argument("--far-time", type=float, default=0.8)
    ap.add_argument("--bend-shift", type=float, default=0.0, help="m: extra sideways shift of the target toward the outer side at full bend curvature")
    ap.add_argument("--bend-on", type=float, default=10.0, help="deg: line heading above which the bend shift starts (full shift 30 deg above this)")
    ap.add_argument("--search", type=float, default=6.0, help="s: after the hold, turn on the spot toward the last-seen side of the line for this long before stopping (0 = off)"); ap.add_argument("--search-w", type=float, default=0.25, help="turn rate (rad/s, before --w-scale) while searching")
    ap.add_argument("--adapt", action="store_true", help="learn turn gain/delay from the IMU, set look-ahead from it, and learn the bend shift from where the body really passes the line")
    ap.add_argument("--imu-topic", default="/camera/camera/imu"); ap.add_argument("--bias-time", type=float, default=1.0, help="s standing still at the start to measure the gyro bias")
    ap.add_argument("--id-window", type=float, default=8.0, help="s of command/gyro history used to learn the turn response"); ap.add_argument("--id-min", type=float, default=0.05, help="smallest std of the sent turn rate needed to learn from")
    ap.add_argument("--id-r2", type=float, default=0.4); ap.add_argument("--scale-max", type=float, default=3.0)
    ap.add_argument("--cam-fwd", type=float, default=0.0, help="m: camera ahead of the body centre (wheel axle)"); ap.add_argument("--adapt-rate", type=float, default=0.5); ap.add_argument("--shift-max", type=float, default=0.15)
    ap.add_argument("--body-aim", action="store_true", help="with --adapt: in bends steer on the remembered line a short way ahead of the body instead of the camera view (stops the early turn)")
    ap.add_argument("--k-bend", type=float, default=0.0, help="extra turn-in from the line direction ahead (pursuit only)"); ap.add_argument("--bend-head", type=float, default=12.0, help="deg: heading of the line ahead above which --k-bend acts")
    ap.add_argument("--yaw-bias", type=float, default=0.0, help="deg: heading the camera reads when the rover is truly parallel to the line (camera yaw on its mount)")
    ap.add_argument("--k-ff", type=float, default=1.3); ap.add_argument("--k-soft", type=float, default=0.05)
    ap.add_argument("--speed", type=float, default=0.08); ap.add_argument("--gain", type=float, default=2.0)
    ap.add_argument("--max-alpha", type=float, default=40.0); ap.add_argument("--max-w", type=float, default=0.5)
    ap.add_argument("--w-scale", type=float, default=1.7, help="the base delivers ~58%% of a commanded turn rate")
    ap.add_argument("--hold", type=float, default=2.5, help="seconds to keep turning (at creeping speed) when the line is lost")
    ap.add_argument("--hold-w", type=float, default=0.15, help="smallest turn rate (rad/s, before --w-scale) kept while the line is lost and we were turning")
    ap.add_argument("--save-dir", help="save overlay pictures here (yellow mask + tracked points)"); ap.add_argument("--save-every", type=int, default=15)
    a = ap.parse_args()
    offline(a) if a.offline else ros_main(a)
