use crate::frame::Frame;
use crate::gesture::{classify, count_fingers};
use crate::hands::Hand;

pub struct Overlay {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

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

pub fn draw_hud(frame: &mut Frame, fps: f32, hands: usize, dark: bool, count: Option<u8>) {
    fill_rect(frame, 0, 0, frame.width as i32, 28, [12, 14, 18]);
    let status = match (hands, count) {
        (0, _) => "montre tes doigts a la camera".to_string(),
        (1, Some(n)) => format!("1 main   nombre {n}"),
        (n, Some(c)) => format!("{n} mains   nombre {c}"),
        (1, None) => "1 main suivie".to_string(),
        (n, None) => format!("{n} mains suivies"),
    };
    text(
        frame,
        8,
        8,
        &format!("suivi des mains   {fps:4.1} fps   {status}"),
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

pub fn draw_overlay(frame: &mut Frame, overlay: &Overlay) {
    if overlay.width == 0 || overlay.height == 0 {
        return;
    }
    let dest_h = ((frame.height as i32) * 48 / 100).clamp(140, 260);
    let dest_w = (dest_h * overlay.width as i32 / overlay.height as i32).max(1);
    let x0 = (frame.width as i32 - dest_w - 14).max(4);
    let y0 = ((frame.height as i32 - dest_h) / 2).max(36);

    for y in 0..dest_h {
        let src_y = (y as usize * overlay.height / dest_h as usize).min(overlay.height - 1);
        for x in 0..dest_w {
            let src_x = (x as usize * overlay.width / dest_w as usize).min(overlay.width - 1);
            let i = (src_y * overlay.width + src_x) * 4;
            let alpha = overlay.rgba[i + 3] as u16;
            if alpha == 0 {
                continue;
            }
            let dx = x0 + x;
            let dy = y0 + y;
            if dx < 0 || dy < 0 || dx >= frame.width as i32 || dy >= frame.height as i32 {
                continue;
            }
            let src = [
                overlay.rgba[i] as u16,
                overlay.rgba[i + 1] as u16,
                overlay.rgba[i + 2] as u16,
            ];
            if alpha >= 250 {
                frame.set_pixel(dx as usize, dy as usize, [src[0] as u8, src[1] as u8, src[2] as u8]);
                continue;
            }
            let dst = frame.pixel(dx as usize, dy as usize);
            let inv = 255 - alpha;
            let blended = [
                ((src[0] * alpha + dst[0] as u16 * inv) / 255) as u8,
                ((src[1] * alpha + dst[1] as u16 * inv) / 255) as u8,
                ((src[2] * alpha + dst[2] as u16 * inv) / 255) as u8,
            ];
            frame.set_pixel(dx as usize, dy as usize, blended);
        }
    }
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
    fn overlay_draws_opaque_pixels() {
        let overlay = Overlay {
            width: 2,
            height: 2,
            rgba: vec![255, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 255, 255, 0, 0, 255],
        };
        let mut frame = Frame::blank(320, 240);
        draw_overlay(&mut frame, &overlay);
        let reds = frame
            .rgb
            .chunks_exact(3)
            .filter(|px| px[0] > 200 && px[1] < 20 && px[2] < 20)
            .count();
        assert!(reds > 20);
    }
}
