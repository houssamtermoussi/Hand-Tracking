use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::ptr;

use anyhow::{Context, Result, bail};

use crate::frame::Frame;

const V4L2_BUF_TYPE_VIDEO_CAPTURE: u32 = 1;
const V4L2_MEMORY_MMAP: u32 = 1;
const V4L2_FIELD_ANY: u32 = 0;
const PIX_MJPG: u32 = u32::from_le_bytes(*b"MJPG");
const PIX_YUYV: u32 = u32::from_le_bytes(*b"YUYV");

const VIDIOC_S_FMT: libc::c_ulong = 0xc0d05605;
const VIDIOC_REQBUFS: libc::c_ulong = 0xc0145608;
const VIDIOC_QUERYBUF: libc::c_ulong = 0xc0585609;
const VIDIOC_QBUF: libc::c_ulong = 0xc058560f;
const VIDIOC_DQBUF: libc::c_ulong = 0xc0585611;
const VIDIOC_STREAMON: libc::c_ulong = 0x40045612;
const VIDIOC_STREAMOFF: libc::c_ulong = 0x40045613;

#[repr(C)]
struct V4l2PixFormat {
    width: u32,
    height: u32,
    pixelformat: u32,
    field: u32,
    bytesperline: u32,
    sizeimage: u32,
    colorspace: u32,
    priv_: u32,
    flags: u32,
    enc: u32,
    quantization: u32,
    xfer_func: u32,
}

#[repr(C)]
struct V4l2Format {
    type_: u32,
    _pad: u32,
    pix: V4l2PixFormat,
    _rest: [u8; 152],
}

#[repr(C)]
struct V4l2RequestBuffers {
    count: u32,
    type_: u32,
    memory: u32,
    capabilities: u32,
    flags: u32,
}

#[repr(C)]
struct V4l2Buffer {
    index: u32,
    type_: u32,
    bytesused: u32,
    flags: u32,
    field: u32,
    _pad: u32,
    timestamp: [u8; 16],
    timecode: [u8; 16],
    sequence: u32,
    memory: u32,
    offset: u32,
    _pad_m: u32,
    length: u32,
    reserved2: u32,
    request_fd: i32,
    _pad_end: u32,
}

struct MappedBuffer {
    ptr: *mut u8,
    len: usize,
}

pub struct Camera {
    file: File,
    buffers: Vec<MappedBuffer>,
    pixfmt: u32,
    width: usize,
    height: usize,
}

impl Camera {
    pub fn open(index: usize, width: u32, height: u32) -> Result<Self> {
        let path = format!("/dev/video{index}");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .with_context(|| {
                format!("impossible d'ouvrir {path} — vérifie que la webcam est libre")
            })?;

        let mut fmt = set_format(&file, width, height, PIX_MJPG)
            .or_else(|_| set_format(&file, width, height, PIX_YUYV))?;
        if fmt.pix.pixelformat != PIX_MJPG && fmt.pix.pixelformat != PIX_YUYV {
            fmt = set_format(&file, width, height, PIX_YUYV)?;
        }

        let mut req = V4l2RequestBuffers {
            count: 4,
            type_: V4L2_BUF_TYPE_VIDEO_CAPTURE,
            memory: V4L2_MEMORY_MMAP,
            capabilities: 0,
            flags: 0,
        };
        ioctl(&file, VIDIOC_REQBUFS, &mut req).context("VIDIOC_REQBUFS")?;
        if req.count < 2 {
            bail!("la caméra n'a pas assez de buffers mmap");
        }

        let mut buffers = Vec::new();
        for i in 0..req.count {
            let mut buf = empty_buffer(i);
            ioctl(&file, VIDIOC_QUERYBUF, &mut buf).context("VIDIOC_QUERYBUF")?;
            let ptr = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    buf.length as usize,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    buf.offset as libc::off_t,
                )
            };
            if ptr == libc::MAP_FAILED {
                bail!("mmap du buffer caméra a échoué");
            }
            buffers.push(MappedBuffer {
                ptr: ptr as *mut u8,
                len: buf.length as usize,
            });
            ioctl(&file, VIDIOC_QBUF, &mut buf).context("VIDIOC_QBUF")?;
        }

        let mut typ = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        ioctl(&file, VIDIOC_STREAMON, &mut typ).context("VIDIOC_STREAMON")?;

        Ok(Self {
            file,
            buffers,
            pixfmt: fmt.pix.pixelformat,
            width: fmt.pix.width as usize,
            height: fmt.pix.height as usize,
        })
    }

    pub fn next_frame(&mut self) -> Result<Frame> {
        let mut buf = empty_buffer(0);
        loop {
            match ioctl(&self.file, VIDIOC_DQBUF, &mut buf) {
                Ok(()) => break,
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err).context("VIDIOC_DQBUF"),
            }
        }
        let mapped = &self.buffers[buf.index as usize];
        let used = (buf.bytesused as usize).min(mapped.len);
        let bytes = unsafe { std::slice::from_raw_parts(mapped.ptr, used) };
        let frame = if self.pixfmt == PIX_MJPG {
            decode_mjpeg(bytes)
        } else {
            decode_yuyv(bytes, self.width, self.height)
        };
        ioctl(&self.file, VIDIOC_QBUF, &mut buf).context("VIDIOC_QBUF")?;
        frame
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        let mut typ = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        let _ = ioctl(&self.file, VIDIOC_STREAMOFF, &mut typ);
        for buf in &self.buffers {
            unsafe {
                libc::munmap(buf.ptr as *mut libc::c_void, buf.len);
            }
        }
    }
}

fn set_format(file: &File, width: u32, height: u32, pixfmt: u32) -> Result<V4l2Format> {
    let mut fmt = V4l2Format {
        type_: V4L2_BUF_TYPE_VIDEO_CAPTURE,
        _pad: 0,
        pix: V4l2PixFormat {
            width,
            height,
            pixelformat: pixfmt,
            field: V4L2_FIELD_ANY,
            bytesperline: 0,
            sizeimage: 0,
            colorspace: 0,
            priv_: 0,
            flags: 0,
            enc: 0,
            quantization: 0,
            xfer_func: 0,
        },
        _rest: [0; 152],
    };
    ioctl(file, VIDIOC_S_FMT, &mut fmt).context("VIDIOC_S_FMT")?;
    Ok(fmt)
}

fn empty_buffer(index: u32) -> V4l2Buffer {
    V4l2Buffer {
        index,
        type_: V4L2_BUF_TYPE_VIDEO_CAPTURE,
        bytesused: 0,
        flags: 0,
        field: 0,
        _pad: 0,
        timestamp: [0; 16],
        timecode: [0; 16],
        sequence: 0,
        memory: V4L2_MEMORY_MMAP,
        offset: 0,
        _pad_m: 0,
        length: 0,
        reserved2: 0,
        request_fd: 0,
        _pad_end: 0,
    }
}

fn ioctl<T>(file: &File, request: libc::c_ulong, arg: &mut T) -> std::io::Result<()> {
    let rc = unsafe { libc::ioctl(file.as_raw_fd(), request, arg as *mut T) };
    if rc < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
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

const _: () = {
    assert!(std::mem::size_of::<V4l2Format>() == 208);
    assert!(std::mem::size_of::<V4l2Buffer>() == 88);
    assert!(std::mem::size_of::<V4l2RequestBuffers>() == 20);
    assert!(std::mem::size_of::<V4l2PixFormat>() == 48);
};
