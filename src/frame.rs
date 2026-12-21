/// Image RGB 8 bits, origine en haut à gauche.
#[derive(Clone, Debug)]
pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl Frame {
    pub fn new(width: usize, height: usize, rgb: Vec<u8>) -> Self {
        assert_eq!(rgb.len(), width * height * 3);
        Self { width, height, rgb }
    }

    pub fn blank(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            rgb: vec![0; width * height * 3],
        }
    }

    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let i = (y * self.width + x) * 3;
        [self.rgb[i], self.rgb[i + 1], self.rgb[i + 2]]
    }

    #[inline]
    pub fn set_pixel(&mut self, x: usize, y: usize, color: [u8; 3]) {
        if x < self.width && y < self.height {
            let i = (y * self.width + x) * 3;
            self.rgb[i] = color[0];
            self.rgb[i + 1] = color[1];
            self.rgb[i + 2] = color[2];
        }
    }

    pub fn mirror_horizontal(&mut self) {
        for y in 0..self.height {
            for x in 0..self.width / 2 {
                let a = (y * self.width + x) * 3;
                let b = (y * self.width + (self.width - 1 - x)) * 3;
                for c in 0..3 {
                    self.rgb.swap(a + c, b + c);
                }
            }
        }
    }

    pub fn mean_luma(&self) -> f32 {
        if self.rgb.is_empty() {
            return 0.0;
        }
        let mut sum = 0.0f32;
        for px in self.rgb.chunks_exact(3) {
            sum += 0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32;
        }
        sum / (self.width * self.height) as f32
    }
}
