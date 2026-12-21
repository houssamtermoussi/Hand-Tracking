use anyhow::{Context, Result, bail};
use v4l::buffer::Type;
use v4l::io::traits::CaptureStream;
use v4l::prelude::*;
use v4l::video::Capture;
use v4l::{Device, FourCC};

use crate::frame::Frame;

pub struct Camera {
    stream: MmapStream<'static>,
    fourcc: FourCC,
    width: usize,
    height: usize,
    // Keep the device alive for the mmap stream.
    _device: Box<Device>,
}

impl Camera {
    pub fn open(index: usize, width: u32, height: u32) -> Result<Self> {
        let device = Device::new(index).with_context(|| {
            format!("impossible d'ouvrir /dev/video{index} — vérifie que la webcam est libre")
        })?;
        let mut fmt = device.format().context("lecture du format caméra")?;
        fmt.width = width;
        fmt.height = height;
        fmt.fourcc = FourCC::new(b"MJPG");
        let mut fmt = device.set_format(&fmt).context("réglage MJPEG 640x480")?;
        if fmt.fourcc != FourCC::new(b"MJPG") {
            fmt.fourcc = FourCC::new(b"YUYV");
            fmt = device
                .set_format(&fmt)
                .context("réglage YUYV de la caméra")?;
        }

        let device = Box::new(device);
        // SAFETY: the stream borrows the device, which we keep alive in the same struct
        // and never move out independently of the stream.
        let device_ref: &'static Device = unsafe { &*(&*device as *const Device) };
        let stream = MmapStream::with_buffers(device_ref, Type::VideoCapture, 4)
            .context("création du flux mmap V4L2")?;

        Ok(Self {
            stream,
            fourcc: fmt.fourcc,
            width: fmt.width as usize,
            height: fmt.height as usize,
            _device: device,
        })
    }

    pub fn next_frame(&mut self) -> Result<Frame> {
        let (buf, _) = self.stream.next().context("lecture d'une image caméra")?;
        if self.fourcc == FourCC::new(b"MJPG") {
            decode_mjpeg(buf)
        } else if self.fourcc == FourCC::new(b"YUYV") {
            decode_yuyv(buf, self.width, self.height)
        } else {
            bail!("format caméra non géré: {}", self.fourcc)
        }
    }
}

fn decode_mjpeg(buf: &[u8]) -> Result<Frame> {
    let mut decoder = zune_jpeg::JpegDecoder::new(buf);
    decoder
        .decode_headers()
        .map_err(|e| anyhow::anyhow!("en-tête JPEG: {e}"))?;
    let info = decoder
        .info()
        .ok_or_else(|| anyhow::anyhow!("JPEG sans dimensions"))?;
    let pixels = decoder
        .decode()
        .map_err(|e| anyhow::anyhow!("décodage JPEG: {e}"))?;
    let width = info.width as usize;
    let height = info.height as usize;
    match pixels.len() {
        n if n == width * height * 3 => Ok(Frame::new(width, height, pixels)),
        n if n == width * height => {
            let mut rgb = Vec::with_capacity(width * height * 3);
            for y in pixels {
                rgb.extend_from_slice(&[y, y, y]);
            }
            Ok(Frame::new(width, height, rgb))
        }
        n => bail!("JPEG inattendu: {n} octets pour {width}x{height}"),
    }
}

fn decode_yuyv(buf: &[u8], width: usize, height: usize) -> Result<Frame> {
    if buf.len() < width * height * 2 {
        bail!("trame YUYV trop courte");
    }
    let mut rgb = vec![0u8; width * height * 3];
    for i in 0..(width * height / 2) {
        let y0 = buf[i * 4] as f32;
        let u = buf[i * 4 + 1] as f32 - 128.0;
        let y1 = buf[i * 4 + 2] as f32;
        let v = buf[i * 4 + 3] as f32 - 128.0;
        write_yuv(&mut rgb, i * 2, y0, u, v);
        write_yuv(&mut rgb, i * 2 + 1, y1, u, v);
    }
    Ok(Frame::new(width, height, rgb))
}

fn write_yuv(rgb: &mut [u8], pixel: usize, y: f32, u: f32, v: f32) {
    let r = (y + 1.402 * v).clamp(0.0, 255.0) as u8;
    let g = (y - 0.344136 * u - 0.714136 * v).clamp(0.0, 255.0) as u8;
    let b = (y + 1.772 * u).clamp(0.0, 255.0) as u8;
    let i = pixel * 3;
    rgb[i] = r;
    rgb[i + 1] = g;
    rgb[i + 2] = b;
}
