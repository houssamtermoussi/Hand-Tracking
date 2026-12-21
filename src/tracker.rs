use anyhow::Result;

use crate::frame::Frame;
use crate::hands::{Hand, HandLandmarker};
use crate::palm::{Palm, PalmDetector};

pub struct Tracker {
    palm: PalmDetector,
    hands: HandLandmarker,
    tracks: Vec<Hand>,
    max_hands: usize,
    frames_since_detect: u32,
}

impl Tracker {
    pub fn new(palm: PalmDetector, hands: HandLandmarker, max_hands: usize) -> Self {
        Self {
            palm,
            hands,
            tracks: Vec::new(),
            max_hands: max_hands.max(1),
            frames_since_detect: 0,
        }
    }

    pub fn process(&mut self, frame: &Frame) -> Result<Vec<Hand>> {
        self.frames_since_detect += 1;
        let need_detect = self.tracks.len() < self.max_hands
            && (self.tracks.is_empty() || self.frames_since_detect >= 8);

        if need_detect {
            self.frames_since_detect = 0;
            let palms = self.palm.detect(frame)?;
            for palm in palms {
                if self.tracks.len() >= self.max_hands {
                    break;
                }
                if self.overlaps_existing(&palm) {
                    continue;
                }
                if let Some(hand) = self.hands.infer(frame, &palm)? {
                    self.tracks.push(hand);
                }
            }
        }

        let mut kept = Vec::new();
        for track in self.tracks.drain(..) {
            let palm = Palm::from_hand_landmarks(&track.landmarks, track.score);
            if let Some(hand) = self.hands.infer(frame, &palm)? {
                kept.push(hand);
            }
        }
        self.tracks = dedup(kept);
        Ok(self.tracks.clone())
    }

    fn overlaps_existing(&self, palm: &Palm) -> bool {
        let cx = (palm.x1 + palm.x2) * 0.5;
        let cy = (palm.y1 + palm.y2) * 0.5;
        self.tracks.iter().any(|hand| {
            let hx = (hand.bbox[0] + hand.bbox[2]) * 0.5;
            let hy = (hand.bbox[1] + hand.bbox[3]) * 0.5;
            (cx - hx).hypot(cy - hy) < 80.0
        })
    }
}

fn dedup(mut hands: Vec<Hand>) -> Vec<Hand> {
    hands.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept = Vec::new();
    for hand in hands {
        let wrist = hand.landmarks[0];
        let dup = kept.iter().any(|other: &Hand| {
            (wrist.0 - other.landmarks[0].0).hypot(wrist.1 - other.landmarks[0].1) < 40.0
        });
        if !dup {
            kept.push(hand);
        }
    }
    kept
}
