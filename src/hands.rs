use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::Tensor;

use crate::frame::Frame;
use crate::geom::{Affine, crop, pad_to_square, resize_rgb, to_nhwc_f32, warp_affine};
use crate::palm::Palm;

const INPUT: usize = 224;

#[derive(Clone, Debug)]
pub struct Hand {
    pub landmarks: [(f32, f32, f32); 21],
    #[allow(dead_code)]
    pub world: [(f32, f32, f32); 21],
    pub bbox: [f32; 4],
    pub handedness: f32,
    pub score: f32,
}

impl Hand {
    pub fn is_right(&self) -> bool {
        self.handedness > 0.5
    }
}

pub struct HandLandmarker {
    session: Session,
    conf_threshold: f32,
}

impl HandLandmarker {
    pub fn load(env: &ort::environment::Environment, path: &std::path::Path) -> Result<Self> {
        let session = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(2)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(path)
            .with_context(|| format!("chargement de {}", path.display()))?;
        Ok(Self {
            session,
            conf_threshold: 0.7,
        })
    }

    pub fn infer(&mut self, frame: &Frame, palm: &Palm) -> Result<Option<Hand>> {
        let Some(prep) = preprocess(frame, palm) else {
            return Ok(None);
        };
        let input = to_nhwc_f32(&prep.blob);
        let tensor = Tensor::from_array(([1usize, INPUT, INPUT, 3], input))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let outputs = self
            .session
            .run(ort::inputs![tensor])
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        let mut landmarks = None;
        let mut world = None;
        let mut conf = None;
        let mut handedness = None;
        for (_name, value) in outputs.iter() {
            let (_shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            match data.len() {
                63 if landmarks.is_none() => landmarks = Some(data.to_vec()),
                63 => world = Some(data.to_vec()),
                1 if conf.is_none() => conf = Some(data[0]),
                1 => handedness = Some(data[0]),
                _ => {}
            }
        }
        let landmarks = landmarks.ok_or_else(|| anyhow::anyhow!("landmarks manquants"))?;
        let world = world.unwrap_or_else(|| vec![0.0; 63]);
        let conf = conf.unwrap_or(0.0);
        let handedness = handedness.unwrap_or(0.5);
        if conf < self.conf_threshold {
            return Ok(None);
        }

        Ok(Some(postprocess(
            &landmarks, &world, conf, handedness, &prep,
        )))
    }
}

struct Prep {
    blob: Frame,
    rotated_bbox: [(f32, f32); 2],
    angle: f32,
    rotation: Affine,
    pad_bias: (f32, f32),
}

fn preprocess(frame: &Frame, palm: &Palm) -> Option<Prep> {
    let mut pad_bias = (0.0f32, 0.0f32);
    let bbox = [(palm.x1, palm.y1), (palm.x2, palm.y2)];
    let (mut image, mut palm_bbox, bias) = crop_and_pad(frame, bbox, true)?;
    pad_bias.0 += bias.0;
    pad_bias.1 += bias.1;

    palm_bbox[0].0 -= pad_bias.0;
    palm_bbox[0].1 -= pad_bias.1;
    palm_bbox[1].0 -= pad_bias.0;
    palm_bbox[1].1 -= pad_bias.1;
    let mut palm_landmarks = palm.landmarks;
    for p in &mut palm_landmarks {
        p.0 -= pad_bias.0;
        p.1 -= pad_bias.1;
    }

    let p1 = palm_landmarks[0];
    let p2 = palm_landmarks[2];
    let mut radians = std::f32::consts::FRAC_PI_2 - (-(p2.1 - p1.1)).atan2(p2.0 - p1.0);
    radians -= 2.0
        * std::f32::consts::PI
        * ((radians + std::f32::consts::PI) / (2.0 * std::f32::consts::PI)).floor();
    let angle = radians.to_degrees();
    let center = (
        (palm_bbox[0].0 + palm_bbox[1].0) * 0.5,
        (palm_bbox[0].1 + palm_bbox[1].1) * 0.5,
    );
    let rotation = Affine::rotation(center, angle);
    image = warp_affine(&image, rotation, image.width, image.height);

    let mut rotated = [(0.0f32, 0.0f32); 7];
    let mut min_x = f32::MAX;
    let mut min_y = f32::MAX;
    let mut max_x = f32::MIN;
    let mut max_y = f32::MIN;
    for (i, p) in palm_landmarks.iter().enumerate() {
        rotated[i] = rotation.apply(p.0, p.1);
        min_x = min_x.min(rotated[i].0);
        min_y = min_y.min(rotated[i].1);
        max_x = max_x.max(rotated[i].0);
        max_y = max_y.max(rotated[i].1);
    }
    let rotated_bbox_in = [(min_x, min_y), (max_x, max_y)];
    let (crop_img, rotated_bbox, _) = crop_and_pad(&image, rotated_bbox_in, false)?;
    let blob = resize_rgb(&crop_img, INPUT, INPUT);
    Some(Prep {
        blob,
        rotated_bbox,
        angle,
        rotation,
        pad_bias,
    })
}

fn crop_and_pad(
    image: &Frame,
    mut bbox: [(f32, f32); 2],
    for_rotation: bool,
) -> Option<(Frame, [(f32, f32); 2], (f32, f32))> {
    let mut wh = (bbox[1].0 - bbox[0].0, bbox[1].1 - bbox[0].1);
    let shift = if for_rotation {
        (0.0, 0.0)
    } else {
        (0.0, -0.4)
    };
    bbox[0].0 += shift.0 * wh.0;
    bbox[0].1 += shift.1 * wh.1;
    bbox[1].0 += shift.0 * wh.0;
    bbox[1].1 += shift.1 * wh.1;

    let center = ((bbox[0].0 + bbox[1].0) * 0.5, (bbox[0].1 + bbox[1].1) * 0.5);
    wh = (bbox[1].0 - bbox[0].0, bbox[1].1 - bbox[0].1);
    let enlarge = if for_rotation { 4.0 } else { 3.0 };
    let half = (wh.0 * enlarge * 0.5, wh.1 * enlarge * 0.5);
    bbox = [
        (center.0 - half.0, center.1 - half.1),
        (center.0 + half.0, center.1 + half.1),
    ];

    let x0 = bbox[0].0.floor() as i32;
    let y0 = bbox[0].1.floor() as i32;
    let x1 = bbox[1].0.ceil() as i32;
    let y1 = bbox[1].1.ceil() as i32;
    let cropped = crop(image, x0, y0, x1, y1);
    if cropped.width <= 1 || cropped.height <= 1 {
        return None;
    }
    let side = if for_rotation {
        ((cropped.width as f32).hypot(cropped.height as f32)).round() as usize
    } else {
        cropped.width.max(cropped.height)
    }
    .max(1);
    let (padded, left, top) = pad_to_square(&cropped, side);
    let clipped_x0 = x0.clamp(0, image.width as i32) as f32;
    let clipped_y0 = y0.clamp(0, image.height as i32) as f32;
    Some((
        padded,
        [
            (clipped_x0, clipped_y0),
            (
                x1.clamp(0, image.width as i32) as f32,
                y1.clamp(0, image.height as i32) as f32,
            ),
        ],
        (clipped_x0 - left as f32, clipped_y0 - top as f32),
    ))
}

fn postprocess(
    landmarks_raw: &[f32],
    world_raw: &[f32],
    conf: f32,
    handedness: f32,
    prep: &Prep,
) -> Hand {
    let mut landmarks = [(0.0f32, 0.0f32, 0.0f32); 21];
    let mut world = [(0.0f32, 0.0f32, 0.0f32); 21];
    let wh = (
        prep.rotated_bbox[1].0 - prep.rotated_bbox[0].0,
        prep.rotated_bbox[1].1 - prep.rotated_bbox[0].1,
    );
    let scale = (wh.0 / INPUT as f32).max(wh.1 / INPUT as f32);
    let inv = prep.rotation.invert();
    let center = (
        (prep.rotated_bbox[0].0 + prep.rotated_bbox[1].0) * 0.5,
        (prep.rotated_bbox[0].1 + prep.rotated_bbox[1].1) * 0.5,
    );
    let original_center = inv.apply(center.0, center.1);

    for i in 0..21 {
        let mut x = (landmarks_raw[i * 3] - INPUT as f32 / 2.0) * scale;
        let mut y = (landmarks_raw[i * 3 + 1] - INPUT as f32 / 2.0) * scale;
        let z = landmarks_raw[i * 3 + 2] * scale;
        // Même convention que NumPy : point @ getRotationMatrix2D(...)[:, :2]
        let rotated = rotate_row(x, y, prep.angle);
        x = rotated.0 + original_center.0 + prep.pad_bias.0;
        y = rotated.1 + original_center.1 + prep.pad_bias.1;
        landmarks[i] = (x, y, z);

        let wx = world_raw[i * 3];
        let wy = world_raw[i * 3 + 1];
        let wz = world_raw[i * 3 + 2];
        let wr = rotate_row(wx, wy, prep.angle);
        world[i] = (wr.0, wr.1, wz);
    }

    let mut min_x = f32::MAX;
    let mut min_y = f32::MAX;
    let mut max_x = f32::MIN;
    let mut max_y = f32::MIN;
    for p in &landmarks {
        min_x = min_x.min(p.0);
        min_y = min_y.min(p.1);
        max_x = max_x.max(p.0);
        max_y = max_y.max(p.1);
    }
    let mut bbox = [min_x, min_y, max_x, max_y];
    let bw = bbox[2] - bbox[0];
    let bh = bbox[3] - bbox[1];
    bbox[1] += -0.1 * bh;
    bbox[3] += -0.1 * bh;
    let cx = (bbox[0] + bbox[2]) * 0.5;
    let cy = (bbox[1] + bbox[3]) * 0.5;
    let hw = bw * 1.65 * 0.5;
    let hh = (bbox[3] - bbox[1]) * 1.65 * 0.5;
    bbox = [cx - hw, cy - hh, cx + hw, cy + hh];

    Hand {
        landmarks,
        world,
        bbox,
        handedness,
        score: conf,
    }
}

fn rotate_row(x: f32, y: f32, angle_deg: f32) -> (f32, f32) {
    let rad = angle_deg.to_radians();
    let alpha = rad.cos();
    let beta = rad.sin();
    (alpha * x - beta * y, beta * x + alpha * y)
}
