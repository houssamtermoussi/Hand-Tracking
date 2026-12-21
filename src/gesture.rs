use crate::hands::Hand;

pub fn classify(hand: &Hand) -> &'static str {
    let open = fingers_up(hand);
    let pts: Vec<(f32, f32)> = hand.landmarks.iter().map(|p| (p.0, p.1)).collect();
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
    if is_spider_fingers(&open) {
        return "spider";
    }
    if pinch(&pts) {
        return "pincement";
    }
    match count {
        1 => "un",
        2 => "deux",
        3 => "trois",
        4 => "quatre",
        _ => "ouverte",
    }
}

/// Nombre de doigts levés sur une main (0 à 5).
pub fn count_fingers(hand: &Hand) -> u8 {
    fingers_up(hand).iter().filter(|v| **v).count() as u8
}

/// Total des doigts levés sur toutes les mains visibles.
pub fn count_all(hands: &[Hand]) -> u8 {
    hands.iter().map(count_fingers).sum()
}

/// Geste Spider-Man : index et auriculaire levés, majeur et annulaire pliés.
pub fn is_spider(hand: &Hand) -> bool {
    is_spider_fingers(&fingers_up(hand))
}

pub fn any_spider(hands: &[Hand]) -> bool {
    hands.iter().any(is_spider)
}

fn is_spider_fingers(open: &[bool; 5]) -> bool {
    open[1] && open[4] && !open[2] && !open[3]
}

pub fn fingers_up(hand: &Hand) -> [bool; 5] {
    let pts = &hand.landmarks;
    [
        thumb_up(pts),
        finger_up(pts, 5, 6, 8),
        finger_up(pts, 9, 10, 12),
        finger_up(pts, 13, 14, 16),
        finger_up(pts, 17, 18, 20),
    ]
}

fn finger_up(pts: &[(f32, f32, f32); 21], mcp: usize, pip: usize, tip: usize) -> bool {
    let angle = joint_angle(pts[mcp], pts[pip], pts[tip]);
    let wrist = pts[0];
    angle > 145.0 && dist3(pts[tip], wrist) > dist3(pts[pip], wrist) * 0.92
}

fn thumb_up(pts: &[(f32, f32, f32); 21]) -> bool {
    let angle = joint_angle(pts[2], pts[3], pts[4]);
    let palm = pts[5];
    angle > 140.0 && dist3(pts[4], palm) > dist3(pts[3], palm) * 1.08
}

fn pinch(pts: &[(f32, f32)]) -> bool {
    dist(pts[4], pts[8]) < dist(pts[0], pts[9]) * 0.35
}

fn dist(a: (f32, f32), b: (f32, f32)) -> f32 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

fn dist3(a: (f32, f32, f32), b: (f32, f32, f32)) -> f32 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    let dz = a.2 - b.2;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn joint_angle(a: (f32, f32, f32), b: (f32, f32, f32), c: (f32, f32, f32)) -> f32 {
    let ba = (a.0 - b.0, a.1 - b.1, a.2 - b.2);
    let bc = (c.0 - b.0, c.1 - b.1, c.2 - b.2);
    let na = dist3(a, b).max(1e-5);
    let nc = dist3(c, b).max(1e-5);
    let dot = ((ba.0 * bc.0 + ba.1 * bc.1 + ba.2 * bc.2) / (na * nc)).clamp(-1.0, 1.0);
    dot.acos().to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hands::Hand;

    fn hand_from(landmarks: [(f32, f32, f32); 21]) -> Hand {
        Hand {
            landmarks,
            world: landmarks,
            bbox: [0.0, 0.0, 200.0, 200.0],
            handedness: 1.0,
            score: 1.0,
        }
    }

    fn open_hand() -> [(f32, f32, f32); 21] {
        [
            (100.0, 200.0, 0.0),
            (78.0, 182.0, 0.0),
            (62.0, 164.0, 0.0),
            (50.0, 148.0, 0.0),
            (38.0, 132.0, 0.0),
            (88.0, 150.0, 0.0),
            (88.0, 118.0, 0.0),
            (88.0, 94.0, 0.0),
            (88.0, 70.0, 0.0),
            (100.0, 148.0, 0.0),
            (100.0, 112.0, 0.0),
            (100.0, 86.0, 0.0),
            (100.0, 58.0, 0.0),
            (112.0, 150.0, 0.0),
            (112.0, 118.0, 0.0),
            (112.0, 94.0, 0.0),
            (112.0, 70.0, 0.0),
            (124.0, 156.0, 0.0),
            (124.0, 130.0, 0.0),
            (124.0, 110.0, 0.0),
            (124.0, 90.0, 0.0),
        ]
    }

    fn fist() -> [(f32, f32, f32); 21] {
        [
            (100.0, 200.0, 0.0),
            (86.0, 184.0, 0.0),
            (92.0, 168.0, 0.0),
            (104.0, 164.0, 0.0),
            (112.0, 170.0, 0.0),
            (88.0, 150.0, 0.0),
            (86.0, 132.0, 0.0),
            (96.0, 142.0, 0.0),
            (104.0, 154.0, 0.0),
            (100.0, 148.0, 0.0),
            (100.0, 128.0, 0.0),
            (108.0, 140.0, 0.0),
            (112.0, 154.0, 0.0),
            (112.0, 150.0, 0.0),
            (114.0, 132.0, 0.0),
            (118.0, 144.0, 0.0),
            (116.0, 156.0, 0.0),
            (124.0, 156.0, 0.0),
            (126.0, 140.0, 0.0),
            (124.0, 150.0, 0.0),
            (118.0, 160.0, 0.0),
        ]
    }

    fn two_fingers() -> [(f32, f32, f32); 21] {
        let mut pts = fist();
        pts[6] = (88.0, 118.0, 0.0);
        pts[7] = (88.0, 94.0, 0.0);
        pts[8] = (88.0, 70.0, 0.0);
        pts[10] = (100.0, 112.0, 0.0);
        pts[11] = (100.0, 86.0, 0.0);
        pts[12] = (100.0, 58.0, 0.0);
        pts
    }

    fn spider_hand() -> [(f32, f32, f32); 21] {
        let mut pts = fist();
        pts[1] = (78.0, 182.0, 0.0);
        pts[2] = (62.0, 164.0, 0.0);
        pts[3] = (50.0, 148.0, 0.0);
        pts[4] = (38.0, 132.0, 0.0);
        pts[6] = (88.0, 118.0, 0.0);
        pts[7] = (88.0, 94.0, 0.0);
        pts[8] = (88.0, 70.0, 0.0);
        pts[18] = (124.0, 130.0, 0.0);
        pts[19] = (124.0, 110.0, 0.0);
        pts[20] = (124.0, 90.0, 0.0);
        pts
    }

    #[test]
    fn counts_open_hand_as_five() {
        assert_eq!(count_fingers(&hand_from(open_hand())), 5);
    }

    #[test]
    fn counts_fist_as_zero() {
        assert_eq!(count_fingers(&hand_from(fist())), 0);
    }

    #[test]
    fn counts_two_raised_fingers() {
        assert_eq!(count_fingers(&hand_from(two_fingers())), 2);
    }

    #[test]
    fn sums_two_hands() {
        let hands = [hand_from(two_fingers()), hand_from(open_hand())];
        assert_eq!(count_all(&hands), 7);
    }

    #[test]
    fn detects_spider_gesture() {
        let hand = hand_from(spider_hand());
        assert!(is_spider(&hand));
        assert_eq!(classify(&hand), "spider");
    }

    #[test]
    fn open_hand_is_not_spider() {
        assert!(!is_spider(&hand_from(open_hand())));
        assert!(!is_spider(&hand_from(fist())));
        assert!(!is_spider(&hand_from(two_fingers())));
    }
}
