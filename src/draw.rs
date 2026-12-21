use crate::face::Face;
use crate::frame::Frame;
use crate::gesture::{classify, count_fingers};
use crate::hands::Hand;

pub struct Overlay {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
    pub left_eye: (f32, f32),
    pub right_eye: (f32, f32),
}

const MASK_SCALE: f32 = 1.28;

const CONNECTIONS: [(usize, usize); 21] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (5, 9),
];

const FINGER_COLORS: [[u8; 3]; 5] = [
    [255, 196, 72],
    [80, 220, 140],
    [80, 180, 255],
    [190, 130, 255],
    [255, 110, 140],
];

pub fn draw_hands(frame: &mut Frame, hands: &[Hand]) {
    for hand in hands {
        draw_hand(frame, hand);
    }
}

fn draw_hand(frame: &mut Frame, hand: &Hand) {
    let pts: Vec<(i32, i32)> = hand
        .landmarks
        .iter()
        .map(|p| (p.0.round() as i32, p.1.round() as i32))
        .collect();

    for (i, &(a, b)) in CONNECTIONS.iter().enumerate() {
        let color = if i < 20 {
            FINGER_COLORS[(i / 4).min(4)]
        } else {
            [230, 230, 230]
        };
        line(frame, pts[a], pts[b], color);
    }
    for (i, p) in pts.iter().enumerate() {
        let color = if i == 0 {
            [255, 255, 255]
        } else {
            FINGER_COLORS[((i - 1) / 4).min(4)]
        };
        let radius = if matches!(i, 4 | 8 | 12 | 16 | 20) {
            5
        } else {
            3
        };
        circle(frame, *p, radius, color);
    }

    let label = format!(
        "{}  {}  {}",
        if hand.is_right() { "droite" } else { "gauche" },
        count_fingers(hand),
        classify(hand)
    );
    let x = hand.bbox[0].max(4.0) as i32;
    let y = (hand.bbox[1] - 14.0).max(4.0) as i32;
    text(frame, x, y, &label, [255, 255, 255]);
}

pub fn draw_hud(
    frame: &mut Frame,
    fps: f32,
    hands: usize,
    dark: bool,
    count: Option<u8>,
    face: bool,
    spider: bool,
) {
    fill_rect(frame, 0, 0, frame.width as i32, 28, [12, 14, 18]);
    let status = match (hands, count) {
        (0, _) => "montre tes doigts a la camera".to_string(),
        (1, Some(n)) => format!("1 main   nombre {n}"),
        (n, Some(c)) => format!("{n} mains   nombre {c}"),
        (1, None) => "1 main suivie".to_string(),
        (n, None) => format!("{n} mains suivies"),
    };
    let extra = if spider && !face {
        "   montre ton visage"
    } else if spider {
        "   masque"
    } else {
        ""
    };
    text(
        frame,
        8,
        8,
        &format!("suivi des mains   {fps:4.1} fps   {status}{extra}"),
        [230, 236, 240],
    );
    if let Some(n) = count {
        draw_count(frame, n);
    }
    if dark {
        text(
            frame,
            8,
            frame.height as i32 - 18,
            "image trop sombre: ouvre le cache de la webcam",
            [255, 196, 72],
        );
    }
}

pub fn draw_count(frame: &mut Frame, count: u8) {
    let label = count.to_string();
    let scale = 12;
    let glyph_w = 5 * scale;
    let glyph_h = 7 * scale;
    let gap = scale;
    let text_w = label.len() as i32 * glyph_w + (label.len() as i32 - 1).max(0) * gap;
    let pad = 14;
    let box_w = text_w + pad * 2;
    let box_h = glyph_h + pad * 2;
    let x = ((frame.width as i32 - box_w) / 2).max(4);
    let y = (frame.height as i32 - box_h - 16).max(32);
    fill_rect(frame, x, y, box_w, box_h, [12, 14, 18]);
    let mut cx = x + pad;
    for ch in label.chars() {
        draw_char_scaled(frame, cx, y + pad, ch, scale, [255, 220, 80]);
        cx += glyph_w + gap;
    }
}

pub fn prepare_face_mask(overlay: &mut Overlay) {
    if overlay.width == 0 || overlay.height == 0 {
        return;
    }
    let (left, right) = find_eye_holes(overlay);
    overlay.left_eye = left.center;
    overlay.right_eye = right.center;
    punch_component(overlay, &left.pixels);
    punch_component(overlay, &right.pixels);
}

pub fn draw_mask_on_face(frame: &mut Frame, overlay: &Overlay, face: &Face) {
    if overlay.width < 2 || overlay.height < 2 {
        return;
    }
    let (face_left, face_right) = face.image_eyes();
    let overlay_dx = overlay.right_eye.0 - overlay.left_eye.0;
    let overlay_dy = overlay.right_eye.1 - overlay.left_eye.1;
    let face_dx = face_right.0 - face_left.0;
    let face_dy = face_right.1 - face_left.1;
    let overlay_span = overlay_dx.hypot(overlay_dy);
    let face_span = face_dx.hypot(face_dy);
    if overlay_span < 1.0 || face_span < 8.0 {
        return;
    }

    let scale = (face_span / overlay_span) * MASK_SCALE;
    let angle = face_dy.atan2(face_dx) - overlay_dy.atan2(overlay_dx);
    let cos = angle.cos();
    let sin = angle.sin();

    let map = |x: f32, y: f32| {
        let vx = (x - overlay.left_eye.0) * scale;
        let vy = (y - overlay.left_eye.1) * scale;
        (
            face_left.0 + cos * vx - sin * vy,
            face_left.1 + sin * vx + cos * vy,
        )
    };
    let corners = [
        map(0.0, 0.0),
        map(overlay.width as f32 - 1.0, 0.0),
        map(0.0, overlay.height as f32 - 1.0),
        map(overlay.width as f32 - 1.0, overlay.height as f32 - 1.0),
    ];
    let min_x = corners.iter().map(|p| p.0).fold(f32::MAX, f32::min).floor() as i32;
    let min_y = corners.iter().map(|p| p.1).fold(f32::MAX, f32::min).floor() as i32;
    let max_x = corners.iter().map(|p| p.0).fold(f32::MIN, f32::max).ceil() as i32;
    let max_y = corners.iter().map(|p| p.1).fold(f32::MIN, f32::max).ceil() as i32;

    for y in min_y..=max_y {
        for x in min_x..=max_x {
            if x < 0 || y < 0 || x >= frame.width as i32 || y >= frame.height as i32 {
                continue;
            }
            let dx = x as f32 + 0.5 - face_left.0;
            let dy = y as f32 + 0.5 - face_left.1;
            let src_x = (cos * dx + sin * dy) / scale + overlay.left_eye.0;
            let src_y = (-sin * dx + cos * dy) / scale + overlay.left_eye.1;
            let sample = sample_rgba(overlay, src_x, src_y);
            let alpha = sample[3];
            if alpha < 1.0 {
                continue;
            }
            if alpha >= 250.0 {
                frame.set_pixel(
                    x as usize,
                    y as usize,
                    [sample[0] as u8, sample[1] as u8, sample[2] as u8],
                );
                continue;
            }
            let dst = frame.pixel(x as usize, y as usize);
            let inv = 255.0 - alpha;
            frame.set_pixel(
                x as usize,
                y as usize,
                [
                    ((sample[0] * alpha + dst[0] as f32 * inv) / 255.0) as u8,
                    ((sample[1] * alpha + dst[1] as f32 * inv) / 255.0) as u8,
                    ((sample[2] * alpha + dst[2] as f32 * inv) / 255.0) as u8,
                ],
            );
        }
    }
}

struct EyeHole {
    center: (f32, f32),
    pixels: Vec<(usize, usize)>,
}

fn find_eye_holes(overlay: &Overlay) -> (EyeHole, EyeHole) {
    let w = overlay.width;
    let h = overlay.height;
    let mut visited = vec![false; w * h];
    let mut components: Vec<EyeHole> = Vec::new();

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if visited[idx] {
                continue;
            }
            visited[idx] = true;
            if !is_eye_white(overlay, x, y) {
                continue;
            }
            let mut stack = vec![(x, y)];
            let mut pixels = Vec::new();
            let mut sum_x = 0.0f32;
            let mut sum_y = 0.0f32;
            while let Some((cx, cy)) = stack.pop() {
                pixels.push((cx, cy));
                sum_x += cx as f32;
                sum_y += cy as f32;
                for (nx, ny) in [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ] {
                    if nx >= w || ny >= h {
                        continue;
                    }
                    let nidx = ny * w + nx;
                    if visited[nidx] {
                        continue;
                    }
                    visited[nidx] = true;
                    if is_eye_white(overlay, nx, ny) {
                        stack.push((nx, ny));
                    }
                }
            }
            if pixels.len() < 80 {
                continue;
            }
            let n = pixels.len() as f32;
            components.push(EyeHole {
                center: (sum_x / n, sum_y / n),
                pixels,
            });
        }
    }

    components.sort_by(|a, b| b.pixels.len().cmp(&a.pixels.len()));
    if components.len() >= 3 {
        // Le plus grand composant blanc est en général le contour du masque.
        components.remove(0);
    }
    if components.len() >= 2 {
        components.sort_by(|a, b| a.center.0.total_cmp(&b.center.0));
        let right = components.pop().unwrap();
        let left = components.pop().unwrap();
        return (left, right);
    }

    let left = EyeHole {
        center: (overlay.width as f32 * 0.257, overlay.height as f32 * 0.553),
        pixels: Vec::new(),
    };
    let right = EyeHole {
        center: (overlay.width as f32 * 0.744, overlay.height as f32 * 0.553),
        pixels: Vec::new(),
    };
    (left, right)
}

fn is_eye_white(overlay: &Overlay, x: usize, y: usize) -> bool {
    let i = (y * overlay.width + x) * 4;
    overlay.rgba[i + 3] > 200
        && overlay.rgba[i] > 220
        && overlay.rgba[i + 1] > 220
        && overlay.rgba[i + 2] > 220
}

fn punch_component(overlay: &mut Overlay, pixels: &[(usize, usize)]) {
    for &(x, y) in pixels {
        let i = (y * overlay.width + x) * 4;
        overlay.rgba[i + 3] = 0;
    }
    // Enlève le liseré clair autour des trous pour laisser voir les yeux.
    let w = overlay.width;
    let h = overlay.height;
    for &(x, y) in pixels {
        for ny in y.saturating_sub(2)..=(y + 2).min(h - 1) {
            for nx in x.saturating_sub(2)..=(x + 2).min(w - 1) {
                let i = (ny * w + nx) * 4;
                if overlay.rgba[i] > 180 && overlay.rgba[i + 1] > 180 && overlay.rgba[i + 2] > 180 {
                    overlay.rgba[i + 3] = 0;
                }
            }
        }
    }
}

fn sample_rgba(overlay: &Overlay, x: f32, y: f32) -> [f32; 4] {
    if x < 0.0 || y < 0.0 || x > (overlay.width - 1) as f32 || y > (overlay.height - 1) as f32 {
        return [0.0; 4];
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(overlay.width - 1);
    let y1 = (y0 + 1).min(overlay.height - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let p00 = overlay_pixel(overlay, x0, y0);
    let p10 = overlay_pixel(overlay, x1, y0);
    let p01 = overlay_pixel(overlay, x0, y1);
    let p11 = overlay_pixel(overlay, x1, y1);
    let mut out = [0.0; 4];
    for c in 0..4 {
        let top = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
        let bot = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
        out[c] = top * (1.0 - fy) + bot * fy;
    }
    out
}

fn overlay_pixel(overlay: &Overlay, x: usize, y: usize) -> [u8; 4] {
    let i = (y * overlay.width + x) * 4;
    [
        overlay.rgba[i],
        overlay.rgba[i + 1],
        overlay.rgba[i + 2],
        overlay.rgba[i + 3],
    ]
}

pub fn to_minifb(frame: &Frame) -> Vec<u32> {
    let mut buf = vec![0u32; frame.width * frame.height];
    for i in 0..buf.len() {
        let r = frame.rgb[i * 3] as u32;
        let g = frame.rgb[i * 3 + 1] as u32;
        let b = frame.rgb[i * 3 + 2] as u32;
        buf[i] = (r << 16) | (g << 8) | b;
    }
    buf
}

fn line(frame: &mut Frame, a: (i32, i32), b: (i32, i32), color: [u8; 3]) {
    let mut x0 = a.0;
    let mut y0 = a.1;
    let x1 = b.0;
    let y1 = b.1;
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        plot(frame, x0, y0, color);
        plot(frame, x0 + 1, y0, color);
        plot(frame, x0, y0 + 1, color);
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

fn circle(frame: &mut Frame, center: (i32, i32), radius: i32, color: [u8; 3]) {
    for y in -radius..=radius {
        for x in -radius..=radius {
            if x * x + y * y <= radius * radius {
                plot(frame, center.0 + x, center.1 + y, color);
            }
        }
    }
}

fn fill_rect(frame: &mut Frame, x: i32, y: i32, w: i32, h: i32, color: [u8; 3]) {
    for yy in y.max(0)..(y + h).min(frame.height as i32) {
        for xx in x.max(0)..(x + w).min(frame.width as i32) {
            frame.set_pixel(xx as usize, yy as usize, color);
        }
    }
}

fn plot(frame: &mut Frame, x: i32, y: i32, color: [u8; 3]) {
    if x >= 0 && y >= 0 {
        frame.set_pixel(x as usize, y as usize, color);
    }
}

fn text(frame: &mut Frame, x: i32, y: i32, text: &str, color: [u8; 3]) {
    let mut cx = x;
    for ch in text.chars() {
        draw_char(frame, cx, y, ch, color);
        cx += 6;
    }
}

fn draw_char(frame: &mut Frame, x: i32, y: i32, ch: char, color: [u8; 3]) {
    draw_char_scaled(frame, x, y, ch, 1, color);
}

fn draw_char_scaled(frame: &mut Frame, x: i32, y: i32, ch: char, scale: i32, color: [u8; 3]) {
    let glyph = glyph(ch);
    for (row, bits) in glyph.iter().enumerate() {
        for col in 0..5 {
            if bits & (1 << (4 - col)) != 0 {
                for dy in 0..scale {
                    for dx in 0..scale {
                        plot(
                            frame,
                            x + col * scale + dx,
                            y + row as i32 * scale + dy,
                            color,
                        );
                    }
                }
            }
        }
    }
}

fn glyph(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'a' | 'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'b' | 'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'c' | 'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'd' | 'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'e' | 'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'f' | 'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'g' | 'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0E],
        'h' | 'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'i' | 'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'j' | 'J' => [0x01, 0x01, 0x01, 0x01, 0x11, 0x11, 0x0E],
        'k' | 'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'l' | 'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'm' | 'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'n' | 'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'o' | 'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'p' | 'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'q' | 'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'r' | 'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        's' | 'S' => [0x0E, 0x11, 0x10, 0x0E, 0x01, 0x11, 0x0E],
        't' | 'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'u' | 'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'v' | 'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' | 'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'x' | 'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'y' | 'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'z' | 'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        ':' => [0x00, 0x04, 0x00, 0x00, 0x00, 0x04, 0x00],
        '%' => [0x19, 0x1A, 0x04, 0x08, 0x0B, 0x13, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ' ' => [0x00; 7],
        _ => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_sticks_to_face_eyes() {
        let overlay = Overlay {
            width: 4,
            height: 4,
            rgba: vec![255, 0, 0, 255].repeat(16),
            left_eye: (1.0, 2.0),
            right_eye: (3.0, 2.0),
        };
        let face = Face {
            x: 80.0,
            y: 60.0,
            w: 80.0,
            h: 90.0,
            right_eye: (100.0, 100.0),
            left_eye: (140.0, 100.0),
            nose: (120.0, 120.0),
            mouth_right: (108.0, 136.0),
            mouth_left: (132.0, 136.0),
            score: 1.0,
        };
        let mut frame = Frame::blank(320, 240);
        draw_mask_on_face(&mut frame, &overlay, &face);
        let reds = frame
            .rgb
            .chunks_exact(3)
            .filter(|px| px[0] > 200 && px[1] < 20 && px[2] < 20)
            .count();
        assert!(reds > 20);
        let px = frame.pixel(120, 100);
        assert!(px[0] > 200 && px[1] < 20 && px[2] < 20);
    }

    #[test]
    fn spider_mask_eyes_become_transparent() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/overlays/spider.png");
        let img = image::open(&path).expect("spider.png").to_rgba8();
        let mut overlay = Overlay {
            width: img.width() as usize,
            height: img.height() as usize,
            rgba: img.into_raw(),
            left_eye: (0.0, 0.0),
            right_eye: (0.0, 0.0),
        };
        prepare_face_mask(&mut overlay);
        assert!(overlay.left_eye.0 < overlay.right_eye.0);
        let left = overlay_pixel(
            &overlay,
            overlay.left_eye.0.round() as usize,
            overlay.left_eye.1.round() as usize,
        );
        let right = overlay_pixel(
            &overlay,
            overlay.right_eye.0.round() as usize,
            overlay.right_eye.1.round() as usize,
        );
        assert_eq!(left[3], 0);
        assert_eq!(right[3], 0);
    }
}
