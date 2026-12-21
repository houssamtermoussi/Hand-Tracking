use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use ort::session::Session;
use ort::value::Tensor;

use crate::frame::Frame;
use crate::geom::resize_rgb;

const DETECT_MAX_SIDE: usize = 640;
const DIVISOR: usize = 32;
const STRIDES: [usize; 3] = [8, 16, 32];

#[derive(Clone, Copy, Debug)]
pub struct Face {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub right_eye: (f32, f32),
    pub left_eye: (f32, f32),
    pub nose: (f32, f32),
    pub mouth_right: (f32, f32),
    pub mouth_left: (f32, f32),
    pub score: f32,
}

impl Face {
    pub fn image_eyes(&self) -> ((f32, f32), (f32, f32)) {
        if self.right_eye.0 <= self.left_eye.0 {
            (self.right_eye, self.left_eye)
        } else {
            (self.left_eye, self.right_eye)
        }
    }

    pub fn center(&self) -> (f32, f32) {
        (self.x + self.w * 0.5, self.y + self.h * 0.5)
    }

    fn lerp(self, other: Self, t: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        let mix_pt = |a: (f32, f32), b: (f32, f32)| (mix(a.0, b.0), mix(a.1, b.1));
        Self {
            x: mix(self.x, other.x),
            y: mix(self.y, other.y),
            w: mix(self.w, other.w),
            h: mix(self.h, other.h),
            right_eye: mix_pt(self.right_eye, other.right_eye),
            left_eye: mix_pt(self.left_eye, other.left_eye),
            nose: mix_pt(self.nose, other.nose),
            mouth_right: mix_pt(self.mouth_right, other.mouth_right),
            mouth_left: mix_pt(self.mouth_left, other.mouth_left),
            score: other.score,
        }
    }
}

pub struct FaceDetector {
    session: Session,
    score_threshold: f32,
    nms_threshold: f32,
}

impl FaceDetector {
    pub fn load(env: &ort::environment::Environment, path: &std::path::Path) -> Result<Self> {
        let session = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(2)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(path)
            .with_context(|| format!("chargement de {}", path.display()))?;
        Ok(Self {
            session,
            score_threshold: 0.6,
            nms_threshold: 0.3,
        })
    }

    pub fn detect(&mut self, frame: &Frame) -> Result<Vec<Face>> {
        let faces = self.detect_at(frame, DETECT_MAX_SIDE)?;
        if !faces.is_empty() || frame.width.max(frame.height) <= 320 {
            return Ok(faces);
        }
        // Un visage très proche peut dépasser la taille d'entraînement de YuNet.
        self.detect_at(frame, 320)
    }

    fn detect_at(&mut self, frame: &Frame, max_side_limit: usize) -> Result<Vec<Face>> {
        if frame.width == 0 || frame.height == 0 {
            return Ok(Vec::new());
        }

        let max_side = frame.width.max(frame.height);
        let scale = if max_side > max_side_limit {
            max_side_limit as f32 / max_side as f32
        } else {
            1.0
        };
        let det_w = ((frame.width as f32 * scale).round() as usize).max(1);
        let det_h = ((frame.height as f32 * scale).round() as usize).max(1);
        let resized = if det_w == frame.width && det_h == frame.height {
            frame.clone()
        } else {
            resize_rgb(frame, det_w, det_h)
        };

        let pad_w = det_w.div_ceil(DIVISOR) * DIVISOR;
        let pad_h = det_h.div_ceil(DIVISOR) * DIVISOR;
        let input = bgr_nchw(&resized, pad_w, pad_h);
        let tensor = Tensor::from_array(([1usize, 3, pad_h, pad_w], input))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let outputs = self
            .session
            .run(ort::inputs![tensor])
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        let mut tensors = HashMap::new();
        for (name, value) in outputs.iter() {
            let (_shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            tensors.insert(name.to_string(), data.to_vec());
        }

        let mut faces = Vec::new();
        for stride in STRIDES {
            let cls = tensor_named(&tensors, &format!("cls_{stride}"))?;
            let obj = tensor_named(&tensors, &format!("obj_{stride}"))?;
            let bbox = tensor_named(&tensors, &format!("bbox_{stride}"))?;
            let kps = tensor_named(&tensors, &format!("kps_{stride}"))?;
            let cols = pad_w / stride;
            let rows = pad_h / stride;
            let anchors = rows * cols;
            if cls.len() < anchors
                || obj.len() < anchors
                || bbox.len() < anchors * 4
                || kps.len() < anchors * 10
            {
                bail!("formes de sortie inattendues pour le détecteur de visage");
            }
            for r in 0..rows {
                for c in 0..cols {
                    let idx = r * cols + c;
                    let cls_score = cls[idx].clamp(0.0, 1.0);
                    let obj_score = obj[idx].clamp(0.0, 1.0);
                    let score = (cls_score * obj_score).sqrt();
                    if score < self.score_threshold {
                        continue;
                    }
                    let cx = (c as f32 + bbox[idx * 4]) * stride as f32;
                    let cy = (r as f32 + bbox[idx * 4 + 1]) * stride as f32;
                    let w = bbox[idx * 4 + 2].exp() * stride as f32;
                    let h = bbox[idx * 4 + 3].exp() * stride as f32;
                    let mut landmarks = [(0.0f32, 0.0f32); 5];
                    for n in 0..5 {
                        landmarks[n] = (
                            (kps[idx * 10 + n * 2] + c as f32) * stride as f32,
                            (kps[idx * 10 + n * 2 + 1] + r as f32) * stride as f32,
                        );
                    }
                    let sx = frame.width as f32 / det_w as f32;
                    let sy = frame.height as f32 / det_h as f32;
                    faces.push(Face {
                        x: (cx - w * 0.5) * sx,
                        y: (cy - h * 0.5) * sy,
                        w: w * sx,
                        h: h * sy,
                        right_eye: (landmarks[0].0 * sx, landmarks[0].1 * sy),
                        left_eye: (landmarks[1].0 * sx, landmarks[1].1 * sy),
                        nose: (landmarks[2].0 * sx, landmarks[2].1 * sy),
                        mouth_right: (landmarks[3].0 * sx, landmarks[3].1 * sy),
                        mouth_left: (landmarks[4].0 * sx, landmarks[4].1 * sy),
                        score,
                    });
                }
            }
        }

        Ok(nms(faces, self.nms_threshold))
    }
}

pub struct FaceTracker {
    detector: FaceDetector,
    current: Option<Face>,
    missed: u8,
}

impl FaceTracker {
    pub fn new(detector: FaceDetector) -> Self {
        Self {
            detector,
            current: None,
            missed: 0,
        }
    }

    pub fn update(&mut self, frame: &Frame) -> Result<Option<Face>> {
        let faces = self.detector.detect(frame)?;
        let detected = pick_face(&faces, self.current);
        match (self.current, detected) {
            (Some(prev), Some(next)) => {
                self.missed = 0;
                let jump = (prev.center().0 - next.center().0).hypot(prev.center().1 - next.center().1);
                let face = if jump > 90.0 {
                    next
                } else {
                    prev.lerp(next, 0.45)
                };
                self.current = Some(face);
            }
            (None, Some(next)) => {
                self.missed = 0;
                self.current = Some(next);
            }
            (Some(_), None) => {
                self.missed = self.missed.saturating_add(1);
                if self.missed > 8 {
                    self.current = None;
                }
            }
            (None, None) => {}
        }
        Ok(self.current)
    }
}

fn pick_face(faces: &[Face], previous: Option<Face>) -> Option<Face> {
    if faces.is_empty() {
        return None;
    }
    if let Some(prev) = previous {
        let (px, py) = prev.center();
        if let Some(face) = faces.iter().copied().min_by(|a, b| {
            let da = (a.center().0 - px).hypot(a.center().1 - py);
            let db = (b.center().0 - px).hypot(b.center().1 - py);
            da.total_cmp(&db)
        }) {
            let dist = (face.center().0 - px).hypot(face.center().1 - py);
            if dist < 140.0 {
                return Some(face);
            }
        }
    }
    faces
        .iter()
        .copied()
        .max_by(|a, b| (a.w * a.h).total_cmp(&(b.w * b.h)))
}

fn tensor_named<'a>(tensors: &'a HashMap<String, Vec<f32>>, name: &str) -> Result<&'a [f32]> {
    tensors
        .get(name)
        .map(Vec::as_slice)
        .ok_or_else(|| anyhow::anyhow!("sortie {name} du détecteur de visage introuvable"))
}

fn bgr_nchw(frame: &Frame, pad_w: usize, pad_h: usize) -> Vec<f32> {
    let hw = pad_w * pad_h;
    let mut data = vec![0.0f32; 3 * hw];
    for y in 0..frame.height.min(pad_h) {
        for x in 0..frame.width.min(pad_w) {
            let [r, g, b] = frame.pixel(x, y);
            let i = y * pad_w + x;
            data[i] = b as f32;
            data[hw + i] = g as f32;
            data[2 * hw + i] = r as f32;
        }
    }
    data
}

fn iou(a: &Face, b: &Face) -> f32 {
    let x1 = a.x.max(b.x);
    let y1 = a.y.max(b.y);
    let x2 = (a.x + a.w).min(b.x + b.w);
    let y2 = (a.y + a.h).min(b.y + b.h);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let union = a.w.max(0.0) * a.h.max(0.0) + b.w.max(0.0) * b.h.max(0.0) - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

fn nms(mut faces: Vec<Face>, threshold: f32) -> Vec<Face> {
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept = Vec::new();
    'outer: for face in faces {
        for prev in &kept {
            if iou(&face, prev) > threshold {
                continue 'outer;
            }
        }
        kept.push(face);
        if kept.len() >= 4 {
            break;
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn model_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/face_detection_yunet_2026may.onnx")
    }

    #[test]
    fn blank_frame_has_no_face() {
        let path = model_path();
        if !path.is_file() {
            return;
        }
        let env = ort::init()
            .with_name("face-test")
            .build()
            .expect("ort");
        let mut detector = FaceDetector::load(&env, &path).expect("modèle visage");
        let frame = Frame::blank(320, 240);
        let faces = detector.detect(&frame).expect("détection");
        assert!(faces.is_empty());
    }
}
