mod anchors;
mod camera;
mod draw;
mod face;
mod frame;
mod geom;
mod gesture;
mod hands;
mod palm;
mod tracker;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::camera::Camera;
use crate::draw::{Overlay, draw_hands, draw_hud, draw_mask_on_face, prepare_face_mask, to_minifb};
use crate::face::{Face, FaceDetector, FaceTracker};
use crate::frame::Frame;
use crate::hands::{Hand, HandLandmarker};
use crate::palm::PalmDetector;
use crate::tracker::Tracker;
use anyhow::{Context, Result, bail};
use clap::Parser;
use image::{ImageBuffer, Rgb};
use minifb::{Key, Window, WindowOptions};

const PALM_MODEL: &str = "palm_detection_mediapipe_2023feb.onnx";
const HAND_MODEL: &str = "handpose_estimation_mediapipe_2023feb.onnx";
const FACE_MODEL: &str = "face_detection_yunet_2026may.onnx";
const SPIDER_OVERLAY: &str = "spider.png";

#[derive(Parser, Debug)]
#[command(name = "hand", about = "Suit les mains devant la webcam et dessine le squelette")]
struct Args {
    /// Index de la webcam (/dev/videoN)
    #[arg(long, default_value_t = 0)]
    camera: usize,

    /// Image fixe à analyser, au lieu de la webcam
    #[arg(long)]
    image: Option<PathBuf>,

    /// Dossier contenant les modèles ONNX
    #[arg(long)]
    models: Option<PathBuf>,

    /// Nombre maximum de mains
    #[arg(long, default_value_t = 2)]
    max_hands: usize,

    /// Ne pas inverser l'image comme un miroir
    #[arg(long)]
    no_mirror: bool,

    /// Enregistrer le résultat (mode --image)
    #[arg(long)]
    output: Option<PathBuf>,

    /// Lire la caméra sans ouvrir de fenêtre
    #[arg(long)]
    headless: bool,

    /// Nombre d'images à traiter en mode --headless
    #[arg(long, default_value_t = 30)]
    frames: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let models = resolve_models(args.models.as_deref())?;
    ensure_models(&models)?;

    let env = ort::init()
        .with_name("hand-tracking")
        .build()
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    let palm = PalmDetector::load(&env, &models.join(PALM_MODEL))?;
    let hands = HandLandmarker::load(&env, &models.join(HAND_MODEL))?;
    let face = FaceDetector::load(&env, &models.join(FACE_MODEL))?;
    let mut tracker = Tracker::new(palm, hands, args.max_hands);
    let mut faces = FaceTracker::new(face);
    let overlay = load_spider_overlay();

    if let Some(path) = args.image.as_ref() {
        return run_image(
            &mut tracker,
            &mut faces,
            path,
            args.output.as_deref(),
            !args.no_mirror,
            overlay.as_ref(),
        );
    }
    if args.headless {
        return run_headless(
            &mut tracker,
            &mut faces,
            args.camera,
            !args.no_mirror,
            args.frames,
            args.output.as_deref(),
            overlay.as_ref(),
        );
    }
    run_camera(
        &mut tracker,
        &mut faces,
        args.camera,
        !args.no_mirror,
        overlay.as_ref(),
    )
}

fn models_present(dir: &Path) -> bool {
    dir.join(PALM_MODEL).is_file()
        && dir.join(HAND_MODEL).is_file()
        && dir.join(FACE_MODEL).is_file()
}

fn resolve_models(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = explicit {
        return Ok(dir.to_path_buf());
    }

    let mut candidates = vec![PathBuf::from("models")];

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models"));
            if let Some(prefix) = dir.parent() {
                candidates.push(prefix.join("share/hand-tracking/models"));
            }
        }
    }

    if let Some(home) = std::env::var_os("HOME") {
        candidates.push(PathBuf::from(home).join(".local/share/hand-tracking/models"));
    }

    candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models"));

    for dir in candidates {
        if models_present(&dir) {
            return Ok(dir);
        }
    }

    bail!("modèles introuvables.\nLance d'abord: ./scripts/install.sh");
}

fn ensure_models(dir: &Path) -> Result<()> {
    if models_present(dir) {
        return Ok(());
    }
    bail!(
        "modèles introuvables dans {}.\nLance d'abord: ./scripts/install.sh",
        dir.display()
    );
}

fn run_image(
    tracker: &mut Tracker,
    faces: &mut FaceTracker,
    path: &Path,
    output: Option<&Path>,
    mirror: bool,
    overlay: Option<&Overlay>,
) -> Result<()> {
    let mut frame = load_rgb(path)?;
    if mirror {
        frame.mirror_horizontal();
    }
    let t0 = Instant::now();
    let hands = tracker.process(&frame)?;
    let face = faces.update(&frame)?;
    let elapsed = t0.elapsed();
    let count = visible_count(&hands);
    maybe_draw_spider(&mut frame, &hands, face.as_ref(), overlay);
    draw_hands(&mut frame, &hands);
    draw_hud(
        &mut frame,
        1.0 / elapsed.as_secs_f32().max(1e-3),
        hands.len(),
        false,
        count,
        face.is_some(),
        crate::gesture::any_spider(&hands),
    );

    println!(
        "{} main(s) détectée(s) en {:.1} ms",
        hands.len(),
        elapsed.as_secs_f32() * 1000.0
    );
    if let Some(n) = count {
        println!("nombre: {n}");
    }
    for (i, hand) in hands.iter().enumerate() {
        println!(
            "  main {}: {}  score={:.2}  doigts={}  geste={}  index=({:.0},{:.0})",
            i + 1,
            if hand.is_right() { "droite" } else { "gauche" },
            hand.score,
            crate::gesture::count_fingers(hand),
            crate::gesture::classify(hand),
            hand.landmarks[8].0,
            hand.landmarks[8].1
        );
    }

    let out = output
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("output.png"));
    save_rgb(&frame, &out)?;
    println!("Résultat enregistré dans {}", out.display());
    Ok(())
}

fn run_headless(
    tracker: &mut Tracker,
    faces: &mut FaceTracker,
    index: usize,
    mirror: bool,
    frames: usize,
    output: Option<&Path>,
    overlay: Option<&Overlay>,
) -> Result<()> {
    let mut camera = Camera::open(index, 640, 480)?;
    let mut last = Instant::now();
    let mut detected = 0usize;
    let mut frame = camera.next_frame()?;
    for i in 0..frames.max(1) {
        frame = camera.next_frame()?;
        if mirror {
            frame.mirror_horizontal();
        }
        let hands = tracker.process(&frame)?;
        let face = faces.update(&frame)?;
        detected += hands.len();
        let count = visible_count(&hands);
        let dt = last.elapsed().as_secs_f32().max(1e-3);
        last = Instant::now();
        println!(
            "frame {:>3}  {:.1} fps  mains={}  visage={}  nombre={}  luma={:.1}",
            i + 1,
            1.0 / dt,
            hands.len(),
            if face.is_some() { "oui" } else { "non" },
            count.map(|n| n.to_string()).unwrap_or_else(|| "-".into()),
            frame.mean_luma()
        );
        if i + 1 == frames.max(1) {
            let dark = frame.mean_luma() < 20.0;
            maybe_draw_spider(&mut frame, &hands, face.as_ref(), overlay);
            draw_hands(&mut frame, &hands);
            draw_hud(
                &mut frame,
                1.0 / dt,
                hands.len(),
                dark,
                count,
                face.is_some(),
                crate::gesture::any_spider(&hands),
            );
        }
    }
    if let Some(path) = output {
        save_rgb(&frame, path)?;
        println!("Dernière image enregistrée dans {}", path.display());
    }
    println!("Total détections: {detected}");
    Ok(())
}

fn run_camera(
    tracker: &mut Tracker,
    faces: &mut FaceTracker,
    index: usize,
    mut mirror: bool,
    overlay: Option<&Overlay>,
) -> Result<()> {
    let mut camera = Camera::open(index, 640, 480)?;
    let mut frame = camera.next_frame()?;
    let mut window = Window::new(
        "hand-tracking",
        frame.width,
        frame.height,
        WindowOptions {
            resize: true,
            scale: minifb::Scale::X2,
            ..WindowOptions::default()
        },
    )
    .context("ouverture de la fenêtre")?;
    window.set_title(
        "Compte tes doigts  —  geste spider pour le masque  —  Q pour quitter, M pour le miroir",
    );
    window.set_target_fps(30);

    let mut last = Instant::now();
    let mut fps = 0.0f32;
    let mut recent = VecDeque::new();
    let mut spider_hold = 0u8;
    while window.is_open() && !window.is_key_down(Key::Q) && !window.is_key_down(Key::Escape) {
        if window.is_key_pressed(Key::M, minifb::KeyRepeat::No) {
            mirror = !mirror;
        }
        frame = camera.next_frame()?;
        if mirror {
            frame.mirror_horizontal();
        }
        let hands = tracker.process(&frame)?;
        let face = faces.update(&frame)?;
        let now = Instant::now();
        let dt = now.duration_since(last).as_secs_f32().max(1e-3);
        last = now;
        fps = fps * 0.85 + (1.0 / dt) * 0.15;

        let dark = frame.mean_luma() < 20.0;
        let count = smooth_count(&mut recent, visible_count(&hands));
        if crate::gesture::any_spider(&hands) {
            spider_hold = 8;
        } else {
            spider_hold = spider_hold.saturating_sub(1);
        }
        if spider_hold > 0 {
            if let (Some(overlay), Some(face)) = (overlay, face.as_ref()) {
                draw_mask_on_face(&mut frame, overlay, face);
            }
        }
        draw_hands(&mut frame, &hands);
        draw_hud(
            &mut frame,
            fps,
            hands.len(),
            dark,
            count,
            face.is_some(),
            spider_hold > 0,
        );
        let buf = to_minifb(&frame);
        window
            .update_with_buffer(&buf, frame.width, frame.height)
            .context("affichage de la fenêtre")?;
    }
    Ok(())
}

fn maybe_draw_spider(
    frame: &mut Frame,
    hands: &[Hand],
    face: Option<&Face>,
    overlay: Option<&Overlay>,
) {
    if crate::gesture::any_spider(hands) {
        if let (Some(overlay), Some(face)) = (overlay, face) {
            draw_mask_on_face(frame, overlay, face);
        }
    }
}

fn load_spider_overlay() -> Option<Overlay> {
    let path = resolve_spider_overlay()?;
    match load_overlay(&path) {
        Ok(overlay) => Some(overlay),
        Err(err) => {
            eprintln!("image spider introuvable ({}): {err}", path.display());
            None
        }
    }
}

fn resolve_spider_overlay() -> Option<PathBuf> {
    let mut candidates = vec![
        PathBuf::from("assets/overlays").join(SPIDER_OVERLAY),
        PathBuf::from(SPIDER_OVERLAY),
    ];

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(SPIDER_OVERLAY));
            candidates.push(dir.join("assets/overlays").join(SPIDER_OVERLAY));
            if let Some(prefix) = dir.parent() {
                candidates.push(prefix.join("share/hand-tracking").join(SPIDER_OVERLAY));
            }
        }
    }

    if let Some(home) = std::env::var_os("HOME") {
        candidates.push(
            PathBuf::from(home)
                .join(".local/share/hand-tracking")
                .join(SPIDER_OVERLAY),
        );
    }

    candidates.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("assets/overlays")
            .join(SPIDER_OVERLAY),
    );

    candidates.into_iter().find(|path| path.is_file())
}

fn load_overlay(path: &Path) -> Result<Overlay> {
    let img = image::open(path)
        .with_context(|| format!("lecture de {}", path.display()))?
        .to_rgba8();
    let mut overlay = Overlay {
        width: img.width() as usize,
        height: img.height() as usize,
        rgba: img.into_raw(),
        left_eye: (0.0, 0.0),
        right_eye: (0.0, 0.0),
    };
    prepare_face_mask(&mut overlay);
    Ok(overlay)
}

fn visible_count(hands: &[Hand]) -> Option<u8> {
    if hands.is_empty() {
        None
    } else {
        Some(crate::gesture::count_all(hands))
    }
}

fn smooth_count(recent: &mut VecDeque<u8>, count: Option<u8>) -> Option<u8> {
    let Some(count) = count else {
        recent.clear();
        return None;
    };
    recent.push_back(count);
    if recent.len() > 5 {
        recent.pop_front();
    }
    let mut votes = [0u8; 11];
    for value in recent.iter() {
        votes[*value as usize] += 1;
    }
    let mut best = count;
    let mut best_votes = 0u8;
    for (value, n) in votes.iter().enumerate() {
        if *n > best_votes {
            best_votes = *n;
            best = value as u8;
        }
    }
    Some(best)
}

fn load_rgb(path: &Path) -> Result<Frame> {
    let img = image::open(path)
        .with_context(|| format!("lecture de {}", path.display()))?
        .to_rgb8();
    Ok(Frame::new(
        img.width() as usize,
        img.height() as usize,
        img.into_raw(),
    ))
}

fn save_rgb(frame: &Frame, path: &Path) -> Result<()> {
    let img: ImageBuffer<Rgb<u8>, _> =
        ImageBuffer::from_raw(frame.width as u32, frame.height as u32, frame.rgb.clone())
            .context("conversion de l'image de sortie")?;
    img.save(path)
        .with_context(|| format!("écriture de {}", path.display()))?;
    Ok(())
}
