/// Ancres SSD du détecteur de paume MediaPipe (192x192, 2016 ancres).
pub fn palm_anchors() -> Vec<[f32; 2]> {
    generate_ssd_anchors(
        192,
        192,
        &[8, 16, 16, 16],
        0.1484375,
        0.75,
        0.5,
        0.5,
        &[1.0],
        1.0,
        true,
        false,
    )
}

fn generate_ssd_anchors(
    input_w: i32,
    input_h: i32,
    strides: &[i32],
    min_scale: f32,
    max_scale: f32,
    offset_x: f32,
    offset_y: f32,
    aspect_ratios: &[f32],
    interpolated_scale_aspect_ratio: f32,
    fixed_anchor_size: bool,
    reduce_boxes_in_lowest_layer: bool,
) -> Vec<[f32; 2]> {
    let mut anchors = Vec::new();
    let mut layer_id = 0usize;
    while layer_id < strides.len() {
        let mut anchor_height = Vec::new();
        let mut anchor_width = Vec::new();
        let mut layer_aspect = Vec::new();
        let mut scales = Vec::new();

        let mut last_same = layer_id;
        while last_same < strides.len() && strides[last_same] == strides[layer_id] {
            let scale = min_scale
                + (max_scale - min_scale) * last_same as f32 / (strides.len() as f32 - 1.0);
            if last_same == 0 && reduce_boxes_in_lowest_layer {
                layer_aspect.extend_from_slice(&[1.0, 2.0, 0.5]);
                scales.extend_from_slice(&[0.1, scale, scale]);
            } else {
                for &ratio in aspect_ratios {
                    layer_aspect.push(ratio);
                    scales.push(scale);
                }
                if interpolated_scale_aspect_ratio > 0.0 {
                    let scale_next = if last_same == strides.len() - 1 {
                        1.0
                    } else {
                        min_scale
                            + (max_scale - min_scale) * (last_same + 1) as f32
                                / (strides.len() as f32 - 1.0)
                    };
                    scales.push((scale * scale_next).sqrt());
                    layer_aspect.push(interpolated_scale_aspect_ratio);
                }
            }
            last_same += 1;
        }

        for i in 0..layer_aspect.len() {
            let ratio_sqrt = layer_aspect[i].sqrt();
            anchor_height.push(scales[i] / ratio_sqrt);
            anchor_width.push(scales[i] * ratio_sqrt);
        }

        let stride = strides[layer_id];
        let feat_h = ((input_h as f32) / stride as f32).ceil() as i32;
        let feat_w = ((input_w as f32) / stride as f32).ceil() as i32;
        for y in 0..feat_h {
            for x in 0..feat_w {
                for _anchor_id in 0..anchor_height.len() {
                    let x_center = (x as f32 + offset_x) / feat_w as f32;
                    let y_center = (y as f32 + offset_y) / feat_h as f32;
                    let _ = fixed_anchor_size;
                    anchors.push([x_center, y_center]);
                }
            }
        }
        layer_id = last_same;
    }
    anchors
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palm_anchor_count_and_corners() {
        let anchors = palm_anchors();
        assert_eq!(anchors.len(), 2016);
        assert!((anchors[0][0] - 0.02083333).abs() < 1e-6);
        assert!((anchors[0][1] - 0.02083333).abs() < 1e-6);
        assert!((anchors[2][0] - 0.0625).abs() < 1e-6);
        assert!((anchors[2015][0] - 0.9583333).abs() < 1e-5);
        assert!((anchors[2015][1] - 0.9583333).abs() < 1e-5);
        // 24x24 * 2 = 1152 ancres pour le stride 8, puis 12x12 * 6 = 864.
        assert!((anchors[1152][0] - 0.04166667).abs() < 1e-5);
    }
}
