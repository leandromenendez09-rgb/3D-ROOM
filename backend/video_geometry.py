"""Selección de fotogramas y geometría multivista ligera con OpenCV."""
from __future__ import annotations

import base64
import math

import cv2
import numpy as np


def sample_frames(path, max_frames=14):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("No se pudo abrir el video. Prueba MP4 con H.264.")
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 2:
            raise ValueError("El video necesita al menos dos fotogramas legibles.")
        frames = []
        for index in np.unique(np.linspace(0, count-1, min(max_frames, count)).astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            scale = min(1, 1280/max(w, h))
            if scale < 1:
                frame = cv2.resize(frame, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            frames.append((int(index), frame, gray, sharpness))
        if not frames:
            raise ValueError("No se encontraron fotogramas decodificables.")
        return frames
    finally:
        cap.release()


def camera_matrix(width, height):
    focal = height / (2 * math.tan(math.radians(35)))
    return np.array([[focal, 0, width/2], [0, focal, height/2], [0, 0, 1]], np.float64)


def ground_scale(points, pixels, height, camera_height, rng):
    """Ajustar un plano horizontal en coordenadas de la cámara inicial nivelada."""
    mask = (pixels[:, 1] > height*.58) & np.isfinite(points).all(axis=1)
    cloud = points[mask]
    if len(cloud) < 18:
        return None
    best = None
    for _ in range(180):
        a, b, c = cloud[rng.choice(len(cloud), 3, replace=False)]
        normal = np.cross(b-a, c-a)
        norm = np.linalg.norm(normal)
        if norm < 1e-8:
            continue
        normal /= norm
        if abs(normal[1]) < .82:
            continue
        distance = abs(float(normal @ a))
        if distance < 1e-4:
            continue
        residual = np.abs(cloud @ normal - normal @ a)
        inliers = residual < max(.015, distance*.035)
        score = int(inliers.sum())
        if best is None or score > best[0]:
            best = (score, distance)
    if best is None or best[0] < 14 or best[0] < len(cloud)*.28:
        return None
    return camera_height / best[1], best[0]


def pair_depth(gray_a, gray_b, features_a, features_b, camera_height, rng):
    kp_a, des_a = features_a
    kp_b, des_b = features_b
    if des_a is None or des_b is None or len(des_b) < 2:
        return None
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    matches = matcher.knnMatch(des_a, des_b, k=2)
    good = [a for pair in matches if len(pair)==2 for a,b in [pair] if a.distance < .72*b.distance]
    if len(good) < 35:
        return None
    pa = np.float32([kp_a[m.queryIdx].pt for m in good])
    pb = np.float32([kp_b[m.trainIdx].pt for m in good])
    h, w = gray_a.shape
    K = camera_matrix(w, h)
    E, mask = cv2.findEssentialMat(pa, pb, K, method=cv2.RANSAC, prob=.999, threshold=1.5)
    if E is None or E.shape != (3,3):
        return None
    count, R, t, pose_mask = cv2.recoverPose(E, pa, pb, K, mask=mask)
    if count < 25:
        return None
    keep = pose_mask.ravel() > 0
    pa, pb = pa[keep], pb[keep]
    P = K @ np.hstack((np.eye(3), np.zeros((3,1))))
    Q = K @ np.hstack((R, t))
    homogeneous = cv2.triangulatePoints(P, Q, pa.T, pb.T)
    valid = np.abs(homogeneous[3]) > 1e-8
    xyz = (homogeneous[:3,valid]/homogeneous[3,valid]).T
    pa, pb = pa[valid], pb[valid]
    if len(xyz) < 25:
        return None
    in_b = (R @ xyz.T + t).T
    # Reproyección y paralaje filtran puntos inestables y giros casi puros.
    reproj = (K @ xyz.T).T
    reproj = reproj[:,:2] / np.maximum(reproj[:,2:3], 1e-8)
    rays_a = np.column_stack((pa, np.ones(len(pa)))) @ np.linalg.inv(K).T
    rays_b = np.column_stack((pb, np.ones(len(pb)))) @ np.linalg.inv(K).T
    rays_b = rays_b @ R
    cosine = np.sum(rays_a*rays_b,axis=1)/(np.linalg.norm(rays_a,axis=1)*np.linalg.norm(rays_b,axis=1))
    valid = ((xyz[:,2]>0) & (in_b[:,2]>0) & (np.linalg.norm(reproj-pa,axis=1)<2.5)
             & (cosine < math.cos(math.radians(.6))) & (xyz[:,2]<100))
    xyz, pa = xyz[valid], pa[valid]
    scale = ground_scale(xyz, pa, h, camera_height, rng)
    if scale is None:
        return {"matches": int(len(xyz)), "front": None}
    factor, ground_inliers = scale
    xyz *= factor
    # Profundidad candidata de superficies frontales en la zona central.
    wall = xyz[(pa[:,0]>.22*w)&(pa[:,0]<.78*w)&(pa[:,1]>.2*h)&(pa[:,1]<.62*h)
               &(xyz[:,2]>.8)&(xyz[:,2]<15)&(xyz[:,1]<camera_height*.85)]
    front = float(np.median(wall[:,2])) if len(wall)>=12 else None
    camera_center = (-R.T @ t).ravel() * factor
    lateral = np.quantile(wall[:,0], [.05,.95]).tolist() if len(wall)>=12 else None
    return {"matches": int(len(xyz)), "ground_inliers": ground_inliers, "front": front,
            "camera": camera_center.tolist(), "lateral": lateral}


def analyze_video_geometry(path, camera_height=1.5):
    frames = sample_frames(path)
    # Preferir un fotograma nítido cerca del centro temporal.
    middle = (len(frames)-1)/2
    max_sharp = max(1, max(f[3] for f in frames))
    anchor = max(range(len(frames)), key=lambda i: frames[i][3]/max_sharp - .18*abs(i-middle)/max(1,middle))
    _, image, gray, sharp = frames[anchor]
    sift = cv2.SIFT_create(nfeatures=2200)
    features = [sift.detectAndCompute(f[2], None) for f in frames]
    rng = np.random.default_rng(42)
    pairs = []
    for i, (_, _, other, _) in enumerate(frames):
        if i == anchor or other.shape != gray.shape:
            continue
        try:
            result = pair_depth(gray, other, features[anchor], features[i], camera_height, rng)
            if result:
                pairs.append(result)
        except cv2.error:
            continue
    fronts = [p["front"] for p in pairs if p.get("front") is not None and p.get("ground_inliers",0)>=18]
    front = float(np.median(fronts)) if len(fronts)>=2 else None
    if front and np.median(np.abs(np.asarray(fronts)-front)) > front*.22:
        front = None
    scaled = [p for p in pairs if p.get("ground_inliers",0)>=18 and p.get("front") is not None]
    lateral = [p["lateral"] for p in scaled if p.get("lateral")]
    observed_width = None
    if front and len(lateral)>=2:
        bounds = np.median(np.asarray(lateral), axis=0)
        observed_width = float(bounds[1]-bounds[0])
    backwards = [max(0, -p["camera"][2]) for p in scaled if p.get("camera")]
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("No se pudo preparar el fotograma principal.")
    return image, {
        "preview": "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii"),
        "frames": len(frames), "pairs": len(pairs), "scaledPairs": len(fronts),
        "frontM": round(front, 3) if front else None, "anchorFrame": frames[anchor][0],
        "observedWidthM": round(observed_width, 3) if observed_width else None,
        "backTravelM": round(float(np.median(backwards)), 3) if backwards else None,
        "method": "multiview" if front else "keyframe",
    }
