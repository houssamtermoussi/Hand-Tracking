use crate::frame::Frame;

#[derive(Clone, Copy, Debug)]
pub struct Affine {
    pub a: f32,
    pub b: f32,
    pub tx: f32,
    pub c: f32,
    pub d: f32,
    pub ty: f32,
}

impl Affine {
    /// Même convention qu'OpenCV `getRotationMatrix2D` : angle positif = antihoraire.
    pub fn rotation(center: (f32, f32), angle_deg: f32) -> Self {
        let rad = angle_deg.to_radians();
        let alpha = rad.cos();
        let beta = rad.sin();
        Self {
            a: alpha,
            b: beta,
            tx: (1.0 - alpha) * center.0 - beta * center.1,
            c: -beta,
            d: alpha,
            ty: beta * center.0 + (1.0 - alpha) * center.1,
        }
    }

    pub fn apply(&self, x: f32, y: f32) -> (f32, f32) {
        (
            self.a * x + self.b * y + self.tx,
            self.c * x + self.d * y + self.ty,
        )
    }

    pub fn invert(&self) -> Self {
        let det = self.a * self.d - self.b * self.c;
        let inv = 1.0 / det;
        let a = self.d * inv;
        let b = -self.b * inv;
        let c = -self.c * inv;
        let d = self.a * inv;
        Self {
            a,
            b,
            tx: -(a * self.tx + b * self.ty),
            c,
            d,
            ty: -(c * self.tx + d * self.ty),
        }
    }
}

pub fn sample_bilinear(frame: &Frame, x: f32, y: f32) -> [f32; 3] {
    if frame.width == 0 || frame.height == 0 {
        return [0.0; 3];
    }
    let x = x.clamp(0.0, (frame.width - 1) as f32);
    let y = y.clamp(0.0, (frame.height - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(frame.width - 1);
    let y1 = (y0 + 1).min(frame.height - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let p00 = frame.pixel(x0, y0);
    let p10 = frame.pixel(x1, y0);
    let p01 = frame.pixel(x0, y1);
    let p11 = frame.pixel(x1, y1);
    let mut out = [0.0; 3];
    for c in 0..3 {
        let top = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
        let bot = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
        out[c] = top * (1.0 - fy) + bot * fy;
    }
    out
}

pub fn resize_rgb(src: &Frame, width: usize, height: usize) -> Frame {
    let mut dst = Frame::blank(width, height);
    if src.width == 0 || src.height == 0 || width == 0 || height == 0 {
        return dst;
    }
    let sx = src.width as f32 / width as f32;
    let sy = src.height as f32 / height as f32;
    for y in 0..height {
        let fy = (y as f32 + 0.5) * sy - 0.5;
        for x in 0..width {
            let fx = (x as f32 + 0.5) * sx - 0.5;
            let px = sample_bilinear(src, fx, fy);
            dst.set_pixel(x, y, [px[0] as u8, px[1] as u8, px[2] as u8]);
        }
    }
    dst
}

pub fn crop(src: &Frame, x0: i32, y0: i32, x1: i32, y1: i32) -> Frame {
    let x0 = x0.clamp(0, src.width as i32);
    let y0 = y0.clamp(0, src.height as i32);
    let x1 = x1.clamp(0, src.width as i32);
    let y1 = y1.clamp(0, src.height as i32);
    let w = (x1 - x0).max(0) as usize;
    let h = (y1 - y0).max(0) as usize;
    let mut dst = Frame::blank(w.max(1), h.max(1));
    if w == 0 || h == 0 {
        return Frame::blank(1, 1);
    }
    dst = Frame::blank(w, h);
    for y in 0..h {
        for x in 0..w {
            dst.set_pixel(x, y, src.pixel(x0 as usize + x, y0 as usize + y));
        }
    }
    dst
}

pub fn pad_to_square(src: &Frame, side: usize) -> (Frame, i32, i32) {
    let pad_w = side.saturating_sub(src.width);
    let pad_h = side.saturating_sub(src.height);
    let left = (pad_w / 2) as i32;
    let top = (pad_h / 2) as i32;
    let mut dst = Frame::blank(side, side);
    for y in 0..src.height {
        for x in 0..src.width {
            dst.set_pixel(x + left as usize, y + top as usize, src.pixel(x, y));
        }
    }
    (dst, left, top)
}

pub fn warp_affine(src: &Frame, matrix: Affine, width: usize, height: usize) -> Frame {
    let inv = matrix.invert();
    let mut dst = Frame::blank(width, height);
    for y in 0..height {
        for x in 0..width {
            let (sx, sy) = inv.apply(x as f32, y as f32);
            if sx < -0.5 || sy < -0.5 || sx > src.width as f32 - 0.5 || sy > src.height as f32 - 0.5
            {
                continue;
            }
            let px = sample_bilinear(src, sx, sy);
            dst.set_pixel(x, y, [px[0] as u8, px[1] as u8, px[2] as u8]);
        }
    }
    dst
}

/// Letterbox carré en conservant le ratio. Retourne (image, scale, pad_x, pad_y)
/// où pad_* est déjà converti dans les pixels de l'image d'origine.
pub fn letterbox(src: &Frame, size: usize) -> (Frame, f32, f32, f32) {
    let scale = (size as f32 / src.width as f32).min(size as f32 / src.height as f32);
    let new_w = ((src.width as f32 * scale).round() as usize).clamp(1, size);
    let new_h = ((src.height as f32 * scale).round() as usize).clamp(1, size);
    let resized = resize_rgb(src, new_w, new_h);
    let pad_w = size - new_w;
    let pad_h = size - new_h;
    let left = pad_w / 2;
    let top = pad_h / 2;
    let mut canvas = Frame::blank(size, size);
    for y in 0..new_h {
        for x in 0..new_w {
            canvas.set_pixel(x + left, y + top, resized.pixel(x, y));
        }
    }
    (canvas, scale, left as f32 / scale, top as f32 / scale)
}

pub fn to_nchw_f32(frame: &Frame) -> Vec<f32> {
    let plane = frame.width * frame.height;
    let mut out = vec![0.0f32; plane * 3];
    for y in 0..frame.height {
        for x in 0..frame.width {
            let px = frame.pixel(x, y);
            let i = y * frame.width + x;
            out[i] = px[0] as f32 / 255.0;
            out[plane + i] = px[1] as f32 / 255.0;
            out[2 * plane + i] = px[2] as f32 / 255.0;
        }
    }
    out
}

pub fn to_nhwc_f32(frame: &Frame) -> Vec<f32> {
    frame.rgb.iter().map(|v| *v as f32 / 255.0).collect()
}
