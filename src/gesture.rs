use crate::hands::Hand;

pub fn classify(hand: &Hand) -> &'static str {
    let pts: Vec<(f32, f32)> = hand.landmarks.iter().map(|p| (p.0, p.1)).collect();
    let open = finger_status(&pts);
    let angles = hand_angles(&pts);
    let thumb_open = open[0];
    let index_open = open[1];
    let middle_open = open[2];
    let ring_open = open[3];
    let pinky_open = open[4];

    let count = open.iter().filter(|v| **v).count();
    if count == 0 {
        return "poing";
    }
    if index_open && middle_open && !ring_open && !pinky_open && !thumb_open {
        return "deux";
    }
    if index_open && !middle_open && !ring_open && !pinky_open {
        return "index";
    }
    if thumb_open && index_open && middle_open && ring_open && pinky_open {
        return "ouverte";
    }
    if thumb_open && pinky_open && !index_open && !middle_open && !ring_open {
        return "signe";
    }
    if pinch(&pts) {
        return "pincement";
    }
    let _ = angles;
    match count {
        1 => "un",
        2 => "deux",
        3 => "trois",
        4 => "quatre",
        _ => "ouverte",
    }
}

fn finger_status(pts: &[(f32, f32)]) -> [bool; 5] {
    let wrist = pts[0];
    let tips = [4, 8, 12, 16, 20];
    let bases = [2, 6, 10, 14, 18];
    let mut open = [false; 5];
    for i in 0..5 {
        let tip = pts[tips[i]];
        let base = pts[bases[i]];
        open[i] = dist(tip, wrist) > dist(base, wrist) * 1.05;
    }
    open
}

fn hand_angles(pts: &[(f32, f32)]) -> [f32; 5] {
    let pairs = [(2, 4), (6, 8), (10, 12), (14, 16), (18, 20)];
    let mut out = [0.0; 5];
    for (i, (a, b)) in pairs.iter().enumerate() {
        out[i] = angle(sub(pts[0], pts[*a]), sub(pts[*b], pts[*a]));
    }
    out
}

fn pinch(pts: &[(f32, f32)]) -> bool {
    dist(pts[4], pts[8]) < dist(pts[0], pts[9]) * 0.35
}

fn dist(a: (f32, f32), b: (f32, f32)) -> f32 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

fn sub(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    (a.0 - b.0, a.1 - b.1)
}

fn angle(a: (f32, f32), b: (f32, f32)) -> f32 {
    let na = dist(a, (0.0, 0.0)).max(1e-5);
    let nb = dist(b, (0.0, 0.0)).max(1e-5);
    let dot = ((a.0 * b.0 + a.1 * b.1) / (na * nb)).clamp(-1.0, 1.0);
    dot.acos().to_degrees()
}
