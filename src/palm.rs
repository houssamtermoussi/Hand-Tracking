use anyhow::{Context, Result, bail};
use image::RgbImage;
use ort::session::Session;
use ort::value::Tensor;

use crate::anchors::palm_anchors;
use crate::frame::Frame;
use crate::geom::{letterbox, to_nhwc_f32};

const INPUT: usize = 192;

#[derive(Clone, Debug)]
pub struct Palm {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub landmarks: [(f32, f32); 7],
    pub score: f32,
}

impl Palm {
    pub fn from_hand_landmarks(points: &[(f32, f32, f32); 21], score: f32) -> Self {
        const IDS: [usize; 7] = [0, 5, 9, 13, 17, 1, 2];
        let mut landmarks = [(0.0, 0.0); 7];
        let mut min_x = f32::MAX;
        let mut min_y = f32::MAX;
        let mut max_x = f32::MIN;
        let mut max_y = f32::MIN;
        for (i, &id) in IDS.iter().enumerate() {
            let (x, y, _) = points[id];
            landmarks[i] = (x, y);
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        Self {
            x1: min_x,
            y1: min_y,
            x2: max_x,
            y2: max_y,
            landmarks,
            score,
        }
    }
}

pub struct PalmDetector {
    session: Session,
    anchors: Vec<[f32; 2]>,
    score_threshold: f32,
    nms_threshold: f32,
}

impl PalmDetector {
    pub fn load(env: &ort::environment::Environment, path: &std::path::Path) -> Result<Self> {
        let session = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(2)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(path)
            .with_context(|| format!("chargement de {}", path.display()))?;
        eprintln!("palm inputs: {:?}", session.inputs().iter().map(|i| (i.name(), format!("{:?}", i.dtype()))).collect::<Vec<_>>());
        eprintln!("palm outputs: {:?}", session.outputs().iter().map(|o| (o.name(), format!("{:?}", o.dtype()))).collect::<Vec<_>>());
        Ok(Self {
            session,
            anchors: palm_anchors(),
            score_threshold: 0.55,
            nms_threshold: 0.3,
        })
    }

    pub fn detect(&mut self, frame: &Frame) -> Result<Vec<Palm>> {
        let (canvas, _scale, pad_x, pad_y) = letterbox(frame, INPUT);
        if let Some(img) = RgbImage::from_raw(canvas.width as u32, canvas.height as u32, canvas.rgb.clone()) {
            let _ = img.save("palm-input.png");
        }
        let input = to_nhwc_f32(&canvas);
        let tensor = Tensor::from_array(([1usize, INPUT, INPUT, 3], input))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let outputs = self
            .session
            .run(ort::inputs![tensor])
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        let mut boxes = None;
        let mut scores = None;
        for (name, value) in outputs.iter() {
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
            eprintln!("palm out {name} shape={dims:?} len={} min={:.4} max={:.4}", data.len(), data.iter().copied().fold(f32::INFINITY, f32::min), data.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            if data.len() == 2016 * 18 {
                boxes = Some(data.to_vec());
            } else if data.len() == 2016 {
                scores = Some(data.to_vec());
            } else if dims.iter().any(|d| *d == 18) {
                boxes = Some(data.to_vec());
            } else if dims.iter().any(|d| *d == 2016) {
                scores = Some(data.to_vec());
            }
        }
        let boxes = boxes.ok_or_else(|| anyhow::anyhow!("sortie boîtes du détecteur de paume introuvable"))?;
        let scores = scores.ok_or_else(|| anyhow::anyhow!("sortie scores du détecteur de paume introuvable"))?;
        if boxes.len() < 2016 * 18 || scores.len() < 2016 {
            bail!("formes de sortie inattendues pour le détecteur de paume");
        }

        let max_logit = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let max_sig = sigmoid(max_logit);
        eprintln!("palm max logit={max_logit:.4} sigmoid={max_sig:.4} pad=({pad_x:.1},{pad_y:.1}) frame={}x{}", frame.width, frame.height);

        let scale = frame.width.max(frame.height) as f32;
        let mut palms = Vec::new();
        for i in 0..2016 {
            let score = sigmoid(scores[i]);
            if score < self.score_threshold {
                continue;
            }
            let delta = &boxes[i * 18..i * 18 + 18];
            let cx = delta[0] / INPUT as f32 + self.anchors[i][0];
            let cy = delta[1] / INPUT as f32 + self.anchors[i][1];
            let w = delta[2] / INPUT as f32;
            let h = delta[3] / INPUT as f32;
            let mut palm = Palm {
                x1: (cx - w / 2.0) * scale - pad_x,
                y1: (cy - h / 2.0) * scale - pad_y,
                x2: (cx + w / 2.0) * scale - pad_x,
                y2: (cy + h / 2.0) * scale - pad_y,
                landmarks: [(0.0, 0.0); 7],
                score,
            };
            for k in 0..7 {
                let lx = (delta[4 + k * 2] / INPUT as f32 + self.anchors[i][0]) * scale - pad_x;
                let ly = (delta[4 + k * 2 + 1] / INPUT as f32 + self.anchors[i][1]) * scale - pad_y;
                palm.landmarks[k] = (lx, ly);
            }
            palms.push(palm);
        }

        Ok(nms(palms, self.nms_threshold))
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn iou(a: &Palm, b: &Palm) -> f32 {
    let x1 = a.x1.max(b.x1);
    let y1 = a.y1.max(b.y1);
    let x2 = a.x2.min(b.x2);
    let y2 = a.y2.min(b.y2);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

fn nms(mut palms: Vec<Palm>, threshold: f32) -> Vec<Palm> {
    palms.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept = Vec::new();
    'outer: for palm in palms {
        for prev in &kept {
            if iou(&palm, prev) > threshold {
                continue 'outer;
            }
        }
        kept.push(palm);
        if kept.len() >= 4 {
            break;
        }
    }
    kept
}
