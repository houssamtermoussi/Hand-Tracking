mod anchors;
mod camera;
mod draw;
mod frame;
mod geom;
mod gesture;
mod hands;
mod palm;
mod tracker;

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::camera::Camera;
use crate::draw::{draw_hands, draw_hud, to_minifb};
use crate::frame::Frame;
use crate::hands::HandLandmarker;
use crate::palm::PalmDetector;
use crate::tracker::Tracker;
use anyhow::{Context, Result, bail};
use clap::Parser;
use image::{ImageBuffer, Rgb};
use minifb::{Key, Window, WindowOptions};

#[derive(Parser, Debug)]
#[command(about = "Suit les mains devant la webcam et dessine le squelette")]
struct Args {
    /// Index de la webcam (/dev/videoN)
    #[arg(long, default_value_t = 0)]
    camera: usize,

    /// Image fixe à analyser, au lieu de la webcam
    #[arg(long)]
    image: Option<PathBuf>,

    /// Dossier contenant les modèles ONNX
    #[arg(long, default_value = "models")]
    models: PathBuf,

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
    ensure_models(&args.models)?;

    let env = ort::init()
        .with_name("hand-tracking")
        .build()
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    let palm = PalmDetector::load(
        &env,
        &args.models.join("palm_detection_mediapipe_2023feb.onnx"),
    )?;
    let hands = HandLandmarker::load(
        &env,
        &args
            .models
            .join("handpose_estimation_mediapipe_2023feb.onnx"),
    )?;
    let mut tracker = Tracker::new(palm, hands, args.max_hands);

    if let Some(path) = args.image.as_ref() {
        return run_image(&mut tracker, path, args.output.as_deref(), !args.no_mirror);
    }
    if args.headless {
        return run_headless(
            &mut tracker,
            args.camera,
            !args.no_mirror,
            args.frames,
            args.output.as_deref(),
        );
    }
    run_camera(&mut tracker, args.camera, !args.no_mirror)
}

fn ensure_models(dir: &Path) -> Result<()> {
    let palm = dir.join("palm_detection_mediapipe_2023feb.onnx");
    let hand = dir.join("handpose_estimation_mediapipe_2023feb.onnx");
    if palm.exists() && hand.exists() {
        return Ok(());
    }
    bail!(
        "modèles introuvables dans {}.\nLance d'abord: ./scripts/download-models.sh",
        dir.display()
    );
}

fn run_image(
    tracker: &mut Tracker,
    path: &Path,
    output: Option<&Path>,
    mirror: bool,
) -> Result<()> {
    let mut frame = load_rgb(path)?;
    if mirror {
        frame.mirror_horizontal();
    }
    let t0 = Instant::now();
    let hands = tracker.process(&frame)?;
    let elapsed = t0.elapsed();
    draw_hands(&mut frame, &hands);
    draw_hud(
        &mut frame,
        1.0 / elapsed.as_secs_f32().max(1e-3),
        hands.len(),
        false,
    );

    println!(
        "{} main(s) détectée(s) en {:.1} ms",
        hands.len(),
        elapsed.as_secs_f32() * 1000.0
    );
    for (i, hand) in hands.iter().enumerate() {
        println!(
            "  main {}: {}  score={:.2}  geste={}  index=({:.0},{:.0})",
            i + 1,
            if hand.is_right() { "droite" } else { "gauche" },
            hand.score,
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
    index: usize,
    mirror: bool,
    frames: usize,
    output: Option<&Path>,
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
        detected += hands.len();
        let dt = last.elapsed().as_secs_f32().max(1e-3);
        last = Instant::now();
        println!(
            "frame {:>3}  {:.1} fps  mains={}  luma={:.1}",
            i + 1,
            1.0 / dt,
            hands.len(),
            frame.mean_luma()
        );
        if i + 1 == frames.max(1) {
            let dark = frame.mean_luma() < 20.0;
            draw_hands(&mut frame, &hands);
            draw_hud(&mut frame, 1.0 / dt, hands.len(), dark);
        }
    }
    if let Some(path) = output {
        save_rgb(&frame, path)?;
        println!("Dernière image enregistrée dans {}", path.display());
    }
    println!("Total détections: {detected}");
    Ok(())
}

fn run_camera(tracker: &mut Tracker, index: usize, mut mirror: bool) -> Result<()> {
    let mut camera = Camera::open(index, 640, 480)?;
    let mut frame = camera.next_frame()?;
    let mut window = Window::new(
        "Suivi des mains  —  Q pour quitter, M pour le miroir",
        frame.width,
        frame.height,
        WindowOptions {
            resize: true,
            scale: minifb::Scale::X2,
            ..WindowOptions::default()
        },
    )
    .context("ouverture de la fenêtre")?;
    window.set_target_fps(30);

    let mut last = Instant::now();
    let mut fps = 0.0f32;
    while window.is_open() && !window.is_key_down(Key::Q) && !window.is_key_down(Key::Escape) {
        if window.is_key_pressed(Key::M, minifb::KeyRepeat::No) {
            mirror = !mirror;
        }
        frame = camera.next_frame()?;
        if mirror {
            frame.mirror_horizontal();
        }
        let hands = tracker.process(&frame)?;
        let now = Instant::now();
        let dt = now.duration_since(last).as_secs_f32().max(1e-3);
        last = now;
        fps = fps * 0.85 + (1.0 / dt) * 0.15;

        let dark = frame.mean_luma() < 20.0;
        draw_hands(&mut frame, &hands);
        draw_hud(&mut frame, fps, hands.len(), dark);
        let buf = to_minifb(&frame);
        window
            .update_with_buffer(&buf, frame.width, frame.height)
            .context("affichage de la fenêtre")?;
    }
    Ok(())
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
