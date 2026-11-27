"""Simulated camera calibration, done the way it would be done in a gym:

1. Film a printed checkerboard (9 x 6 inner corners, 120 mm squares, A0 size) at ~25 poses, seen by both cameras.
2. OpenCV estimates each camera's lens (focal length, centre, distortion) and the pair's relative pose.
3. One "anchor" shot: the board held at a measured spot in the throwing lane fixes the world frame
   (where the throwing mark is, which way is down the line). Tape-measure error is simulated.

The tracker only ever sees the *estimated* calibration, never the true camera parameters.
"""
import numpy as np
import cv2
from .camera import W, H

NX, NY, SQ = 9, 6, 0.12          # inner corners and square size (m): an A0 foam board, 120 mm squares
PPM = 500                         # board image pixels per metre
MARGIN = SQ


def board_image():
    nx, ny = NX + 1, NY + 1
    w = int(round((nx * SQ + 2 * MARGIN) * PPM)); h = int(round((ny * SQ + 2 * MARGIN) * PPM))
    img = np.full((h, w), 235, np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                x0 = int(round((MARGIN + i * SQ) * PPM)); y0 = int(round((MARGIN + j * SQ) * PPM))
                img[y0:y0 + int(SQ * PPM), x0:x0 + int(SQ * PPM)] = 25
    c = int(round((MARGIN + SQ / 2) * PPM))
    cv2.circle(img, (c, c), int(SQ * 0.28 * PPM), 235, -1)        # orientation dot (a ChArUco board does this job in real life)
    return img


BOARD = board_image()
OBJ = np.array([[i * SQ, j * SQ, 0] for j in range(NY) for i in range(NX)], np.float32)  # board frame


def rot(rx, ry, rz):
    return cv2.Rodrigues(np.array([rx, ry, rz], float))[0]


BOARD_BASE = np.stack([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], 1).astype(float)  # board faces the cameras (+z): x -> world -x, y -> down


def render_board(cam, R_wb, o_w, rng):
    """Camera image of the board whose first inner corner sits at world o_w with orientation R_wb."""
    R_cb = cam.R @ R_wb; t_cb = cam.R @ o_w + cam.t
    Hbf = cam.K @ np.column_stack([R_cb[:, 0], R_cb[:, 1], t_cb])
    S = np.array([[1 / PPM, 0, -(SQ + MARGIN)], [0, 1 / PPM, -(SQ + MARGIN)], [0, 0, 1]])
    ideal = np.full((H, W), 110, np.float32) + rng.normal(0, 8, (H, W)).astype(np.float32)
    warped = cv2.warpPerspective(BOARD.astype(np.float32), Hbf @ S, (W, H), flags=cv2.INTER_LINEAR, borderValue=-1)
    ideal = np.where(warped >= 0, warped, ideal)
    mx, my = cam._distort_map()
    img = cv2.remap(ideal, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img = cv2.GaussianBlur(img, (0, 0), 0.7) + rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def find(img):
    ok, c = cv2.findChessboardCorners(img, (NX, NY), cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    c = cv2.cornerSubPix(img, c, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3))
    return fix_order(img, c)


def fix_order(img, c):
    """Put the corners in the board's own order: the one that lands the orientation dot on a bright spot."""
    ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    pts = np.array([[-SQ / 2, -SQ / 2]] + [[-SQ / 2 + 0.42 * SQ * np.cos(q), -SQ / 2 + 0.42 * SQ * np.sin(q)] for q in ang], np.float32)
    best = None
    for o in orderings(c):
        Hm, _ = cv2.findHomography(OBJ[:, :2], o.reshape(-1, 2))
        uv = cv2.perspectiveTransform(pts[None], Hm)[0]
        if np.any(uv < 0) or np.any(uv[:, 0] >= img.shape[1]) or np.any(uv[:, 1] >= img.shape[0]):
            continue
        vals = img[uv[:, 1].astype(int), uv[:, 0].astype(int)].astype(float)
        score = vals[0] - vals[1:].mean()            # bright dot on a black square
        if best is None or score > best[0]:
            best = (score, o)
    return best[1] if best else c


def orderings(c):
    g = c.reshape(NY, NX, 2)
    for v in (g, g[::-1], g[:, ::-1], g[::-1, ::-1]):
        yield np.ascontiguousarray(v.reshape(-1, 1, 2))


def simulate_calibration(camA, camB, rng, n_views=25, anchor_centre=(1.6, 2.6, 0.0),
                         anchor_pos_err=0.01, anchor_rot_err_deg=1.0, return_images=False):
    target = np.array(anchor_centre, float)
    objs, ptsA, ptsB, shots = [], [], [], []
    tries = 0
    while len(objs) < n_views and tries < n_views * 6:
        tries += 1
        R_wb = BOARD_BASE @ rot(*np.radians(rng.uniform([-35, -35, -20], [35, 35, 20])))
        centre = target + rng.uniform([-1.0, -0.7, -0.5], [1.0, 0.7, 0.8])
        o_w = centre - R_wb @ np.array([(NX - 1) * SQ / 2, (NY - 1) * SQ / 2, 0])
        iA, iB = render_board(camA, R_wb, o_w, rng), render_board(camB, R_wb, o_w, rng)
        cA, cB = find(iA), find(iB)
        if cA is None or cB is None:
            continue
        objs.append(OBJ); ptsA.append(cA); ptsB.append(cB); shots.append((iA, iB))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rmsA, K1, d1, _, _ = cv2.calibrateCamera(objs, ptsA, (W, H), None, None, criteria=crit)
    rmsB, K2, d2, _, _ = cv2.calibrateCamera(objs, ptsB, (W, H), None, None, criteria=crit)
    rmsS, K1, d1, K2, d2, R_ab, T_ab, _, _ = cv2.stereoCalibrate(objs, ptsA, ptsB, K1, d1, K2, d2, (W, H),
                                                                 flags=cv2.CALIB_FIX_INTRINSIC, criteria=crit)
    # anchor: the board held in the lane at a measured spot, with tape-measure error
    R_true = BOARD_BASE
    o_true = target - R_true @ np.array([(NX - 1) * SQ / 2, (NY - 1) * SQ / 2, 0])
    R_meas_err = rot(*np.radians(rng.normal(0, anchor_rot_err_deg, 3)))
    R_act = R_true @ R_meas_err                                # where the board really was...
    o_act = o_true + rng.normal(0, anchor_pos_err, 3)          # ...versus where we wrote down it was (R_true, o_true)
    iA = render_board(camA, R_act, o_act, rng)
    cA = find(iA)
    if cA is None:
        raise RuntimeError('anchor board not found in camera A: move it to where both cameras see it clearly')
    ok, rvec, tvec = cv2.solvePnP(OBJ, cA, K1, d1)
    R_cb = cv2.Rodrigues(rvec)[0]
    R1 = R_cb @ R_true.T; t1 = tvec.ravel() - R1 @ o_true      # world -> camA
    R2 = R_ab @ R1; t2 = R_ab @ t1 + T_ab.ravel()
    cal = dict(K1=K1, d1=d1.ravel(), R1=R1, t1=t1, K2=K2, d2=d2.ravel(), R2=R2, t2=t2,
               rms=(float(rmsA), float(rmsB), float(rmsS)), views=len(objs))
    if return_images:
        cal['shots'] = shots
    return cal
